"""Bind authored tile contracts and compile the chain selected by Merlin."""

from functools import partial
from math import prod

import numpy as np
from xdsl.dialects.builtin import StringAttr
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface.tiles import ROW, reduction_op, reference_recipe, tile_op
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts.numerics.tile_functions import readout_domain
from merlin.oot.repository.forms import supports_region
from merlin.runtime.view_map import dense_strides

from atlas_mlir.toolchain import data_root

from .device_image import load_policy
from .families import source_family
from .mixed_authored import _site, vpu_match, vpu_operand_maps
from .source_ops import QLinearOp, QuantizeActOp
from .tile_abi import MAPPING
from .virtual_quantizer import BF16, FP8, SLOT, STATE, Builder

PACK, LINEAR, RELU = "vpu_quantize_static", "mxu1_scaled_bias", "vpu_relu"
GELU = "vpu_gelu_tanh"
PRODUCTS = {32: LINEAR, 64: "mxu1_scaled_bias_wide"}
SHAPE = (32, 32)
FEATURE = "feature_mul"
MUL = "vpu_mul"
BROADCAST = {"mul": ("broadcast_mul", "VMUL_BF16", "bf16_broadcast_last_mul_rne"),
             "add": ("broadcast_add", "VADD_BF16", "bf16_broadcast_last_add_truncate")}
BROADCAST_OPS = tuple(item[0] for item in BROADCAST.values())


def _contract(adapter, op):
    from .authored_application import _linear_contract, _quantizer_contract

    if op in adapter.reductions:
        return adapter.reductions[op][0], None
    if isinstance(op, QuantizeActOp):
        exponent, _ = _quantizer_contract(op)
        if (op.input.type.get_shape() == SHAPE and str(op.input.type.element_type) == "bf16"
                and exponent is not None):
            return PACK, exponent
    elif isinstance(op, QLinearOp) and op.bias is not None:
        q = op.lhs_codes.owner
        columns = op.rhs_codes.type.get_shape()[0]
        if (columns not in PRODUCTS or not isinstance(q, QuantizeActOp) or op.rhs_exp.type.get_shape() != (columns, 1)
                or op.result.type.get_shape() != (32, columns) or op.lhs_codes.type.get_shape() != SHAPE
                or _linear_contract(adapter, q, op) != (32, columns, 32, None)):
            return None
        exponent, _ = _quantizer_contract(q)
        if exponent is None:
            return None
        constants = {adapter.slots[k]: v for k, v in adapter.constants.items()}
        sums = constants[op.rhs_exp].astype(np.int64) + exponent
        mapping = PRODUCTS[columns]
        minimum, maximum, limit = readout_domain(adapter.image_selection.design, mapping)
        if (np.all((minimum <= sums) & (sums <= maximum))
                and np.all((constants[op.bias].view(np.uint16) & 0x7fff) < limit)):
            return mapping, None
    elif (match := vpu_match(op)) and match[0].name in ("relu", "mul", "add", "gelu_tanh"):
        result = op.results[0].type
        if match[0].name in BROADCAST:
            from .vpu_image import TILE

            mapping, instruction, engine = BROADCAST[match[0].name]
            design = adapter.image_selection.design
            shape = result.get_shape()
            if (len(shape) >= 2 and shape[-1] == TILE // 2 and prod(shape) % TILE == 0
                    and any(v.type.get_shape() == (1,) * (len(shape) - 1) + shape[-1:] for v in op.inputs)
                    and op.outputs[0].has_one_use() and op.outputs[0].owner.name == "tensor.empty"
                    and design.software["tile_operations"].get(mapping) == {
                        "function": mapping, "instructions": [instruction]}
                    and design.numerics["tile_functions"].get(mapping) == engine):
                return mapping, None
            if match[0].name == "add":
                return None
        if match[0].name == "mul":
            shape = result.get_shape()
            if (len(shape) >= 2 and any(v.owner in adapter.reductions and v.type == result for v in op.inputs)
                    and any(v.type.get_shape() == shape[-1:] for v in op.inputs)
                    and op.outputs[0].has_one_use() and op.outputs[0].owner.name == "tensor.empty"):
                return FEATURE, None
            design = adapter.image_selection.design
            binding = design.software["tile_operations"].get(MUL)
            if (shape == SHAPE and str(result.element_type) == "bf16" and len(op.inputs) == 2
                    and all(v.type == result for v in op.inputs)
                    and binding == {"function": "multiply", "tile": list(SHAPE), "instructions": ["VMUL_BF16"]}
                    and design.numerics["tile_functions"]["multiply"] == "bf16_mul_rne"):
                return MUL, None
            return None
        if (result.get_shape() == SHAPE and str(result.element_type) == "bf16"
                and op.outputs[0].has_one_use() and op.outputs[0].owner.name == "tensor.empty"):
            if match[0].name == "gelu_tanh":
                design = adapter.image_selection.design
                binding = design.software["tile_operations"].get(GELU)
                if binding is None:
                    return None
                engine = design.numerics["tile_functions"][binding["function"]]
                if (engine != {"algorithm": "bf16_lookup", "sha256": match[0].arithmetic_sha256}
                        or binding["tile"] != list(SHAPE)
                        or binding["instructions"] != ["VMUL_BF16", "VADD_BF16", "VTANH"]):
                    return None
                return GELU, None
            return RELU, None


def authored_support(manifest, design):
    rows = {name for name in manifest.tile_mappings
            if design.software["mappings"].get(name, {}).get("operation") == "row_reduction"}
    return partial(supports_region, manifest, tile_operations=design.software["tile_operations"].keys() | rows)


def withdraw(search, keys, refused):
    row, = (r for r in search["alternatives"] if r["id"] in search["selected"] and tuple(r["sites"]) == keys)
    ops = tuple(row["ops"])
    if ops in refused:
        raise ValueError("selected a refused tile chain")
    refused.add(ops)


def schedule(adapter, commands, aliases, *, refused=None):
    selection = adapter.image_selection
    adapter.chains = {}
    if selection.mapping != MAPPING or selection.onchip:
        return commands, {}
    design = selection.design
    if not design.software.get("tile_chains"):
        return commands, {}
    contracts = {}
    for cmd in commands:
        key = cmd["key"]
        if cmd["target"] != "device":
            continue
        views = aliases.keys() & cmd["reads"]
        op = adapter.nodes[key]
        if views and op.name != "linalg.generic":
            continue
        if any("shape" in aliases[slot] or
               tuple(aliases[slot]["strides"]) != dense_strides(adapter.slots[slot].type.get_shape())
               for slot in views):
            continue
        binding = _contract(adapter, op)
        if binding and (not views or binding[0] in BROADCAST_OPS):
            contracts[key] = binding
    if not any(mapping in (FEATURE, BROADCAST_OPS[0]) or mapping in PRODUCTS.values()
               for mapping, _ in contracts.values()):
        return commands, {}
    policy = load_policy(data_root())
    values = {}
    module = adapter.block.parent_op().parent_op().clone(values)
    function = ir.entry_function(module)
    ops = dict(zip(adapter.block.ops, function.body.block.ops, strict=True))
    for key, (mapping, exponent) in contracts.items():
        original = adapter.nodes[key]
        op = ops[original]
        erase = []
        if original in adapter.reductions:
            _, members, (x,), _, _ = adapter.staged[original]
            bound = reduction_op(design, mapping, values[x])
            erase = [ops[m] for m in members[:-1]]
        else:
            operands = op.operands
            if mapping in (RELU, GELU, FEATURE, MUL, *BROADCAST_OPS):
                _, chain = vpu_match(original)
                operands = ops[chain[0]].inputs
                erase = [ops[m.outputs[0].owner] for m in chain] + [ops[m] for m in chain[:-1]]
            bound = tile_op(design, mapping, operands, exponent=exponent, source=True)
        bound.attributes["prov.region_id"] = StringAttr(key)
        bound.attributes["prov.original_sites"] = op.attributes["prov.original_sites"]
        values.update(zip(original.results, bound.results, strict=True))
        Rewriter.replace_op(op, bound)
        for dead in reversed(erase):
            Rewriter.erase_op(dead)
    recipes = [reference_recipe(design, name) for name in dict.fromkeys(m for m, _ in contracts.values())]
    prepared = FrontendProgram.from_prepared_ir(adapter.prepared.name, ir.print_generic(module),
                                                captured=adapter.prepared)
    supports = authored_support(policy.manifest, design)
    if refused is None:
        refused = set()

    def available(region):
        return supports(region) and ("chain" not in region["parameters"] or tuple(region["ops"]) not in refused)

    while True:
        lowered = lower_prepared(prepared, [design], policy.plan, tile_recipe=recipes, supports_region=available)
        function = ir.entry_function(ir.parse(lowered.text, dialects=adapter.dialects))
        dispatches = [op for op in function.body.block.ops if ir.op_name(op) == "merlin_iface.dispatch"]
        if not dispatches:
            return commands, {}
        selected, chains = prove_dispatches(adapter, contracts, dispatches)
        order = [cmd["key"] for cmd in commands]
        for keys, dispatch in chains.items():
            start = order.index(keys[0])
            if (tuple(order[start:start + len(keys)]) != keys
                    or phase(selection.candidates, adapter, dispatch, "proof", optional=True) is None):
                withdraw(lowered.dispatch_search, keys, refused)
                break
        else:
            adapter.chains = chains
            break
    commands = [dict(cmd, dispatch=selected[cmd["key"]]) if cmd["key"] in selected else cmd for cmd in commands]
    return commands, {"dispatch_search": lowered.dispatch_search, "interface": lowered.text}


def prove_dispatches(adapter, contracts, dispatches):
    selected, chains = {}, {}
    for dispatch in dispatches:
        keys = tuple(s.data for s in dispatch.attributes["sites"])
        if (getattr(dispatch.attributes.get("schedule"), "data", None) != "chain"
                or any(key not in contracts or key in selected for key in keys)):
            raise ValueError("chain contains an unbound source operation")
        for key, member in zip(keys, list(dispatch.regions[0].block.ops)[:-1], strict=True):
            mapping, exponent = contracts[key]
            if (member.attributes["mapping"].data != mapping
                    or member.attributes["prov.original_sites"] != adapter.nodes[key].attributes["prov.original_sites"]
                    or mapping == PACK and member.attributes["exponent"].value.data != exponent):
                raise ValueError("selected tile differs from its authenticated binding")
        chains[keys] = dispatch
        selected.update(dict.fromkeys(keys, keys[0]))
    return selected, chains


def _word(b, state, slot, index, offset=0):
    return b.op("virtual_slot_load", [state, slot, index], [STATE, SLOT, "i32"], [STATE, "i32"],
                f'kind = "lw", byte_offset = {offset} : i32')


def _store(b, state, slot, index, word, offset=0):
    return b.op("virtual_slot_store", [state, slot, word, index], [STATE, SLOT, "i32", "i32"], [STATE],
                f'kind = "sw", byte_offset = {offset} : i32')


def _broadcast(b, state, label, slots, address, exponent=None):
    raw, expanded = slots
    size = 128 if exponent is not None else 64
    state, data = b.op("virtual_dma_load_fp8", [state, address, b.constant(size)],
                       [STATE, "i32", "i32"], [STATE, FP8])
    state = b.save(state, raw, data, FP8)
    state = b.save(state, expanded, b.splat(0), BF16)

    for half in range(2):
        words = []
        for col in range(half * 8, half * 8 + 8):
            if exponent is None:
                state, word = _word(b, state, raw, b.constant(col))
            else:
                channel = b.constant(col * 2)
                state, low = _word(b, state, raw, channel)
                state, high = _word(b, state, raw, channel, 4)
                bias = b.binary("add", exponent, b.constant(127))
                low = b.binary("shl", b.binary("add", bias, low), b.constant(7))
                high = b.binary("shl", b.binary("add", bias, high), b.constant(23))
                word = b.binary("or", low, high)
            words.append(word)

        def repeat(state, index):
            row = b.binary("shl", index, b.constant(5))
            for i in range(32):
                state = _store(b, state, expanded, row, words[i % 8], half * 1024 + i * 4)
            return state, []

        state, _ = b.loop(f"{label}_{half}", state, 8, [], repeat)
    return b.op("virtual_restore", [state, expanded], [STATE, SLOT], [STATE, BF16])


def _rows(b, state, label, slots, value):
    source, dest = slots
    state = b.save(state, source, value, BF16)
    state = b.save(state, dest, b.splat(0), BF16)

    def copy_row(state, index):
        read = b.binary("shl", index, b.constant(3))
        write = b.binary("shl", index, b.constant(4))
        for i in range(16):
            state, word = _word(b, state, source, read, i // 8 * 1024 + i % 8 * 4)
            state = _store(b, state, dest, write, word, i * 4)
        return state, []

    state, _ = b.loop(label, state, 32, [], copy_row)
    return b.op("virtual_restore", [state, dest], [STATE, SLOT], [STATE, BF16])


def virtual_program(dispatch, base):
    block = dispatch.regions[0].block
    *members, end = block.ops
    b = Builder()
    state = b.op("virtual_start", [], [], [STATE])
    raw, scratch, rows = b.slot("fp8", 256), b.slot("bf16", 512), b.slot("bf16", 512)
    ports = []
    cursor = base
    for arg in block.args:
        size = {"i8": 1, "i32": 4, "bf16": 2}[str(arg.type.element_type)] * int(np.prod(arg.type.get_shape()))
        ports.append(dict(address=cursor, bytes=size))
        cursor += size
    addresses = {v: b.constant(port["address"]) for v, port in zip(block.args, ports, strict=True)}
    values = {}
    for k, op in enumerate(members):
        mapping = op.attributes["mapping"].data
        if mapping == PACK:
            operand, = op.operands
            if operand in addresses:
                if operand not in values:
                    state, values[operand] = b.load_bf16(state, addresses[operand], 1024)
                tile = values[operand]
            else:
                state, tile = _rows(b, state, f"rows{k}", (scratch, rows), values[operand])
            exponent = b.constant(op.attributes["exponent"].value.data)
            scale = b.binary("add", exponent, b.constant(127))
            codes = b.op("virtual_raw_pack_fp8", [tile, scale], [BF16, "i32"], [FP8])
            values[op.results[0]], values[op.results[1]] = codes, exponent
        elif mapping in PRODUCTS.values():
            x, sx, weight, sw, bias = op.operands
            if tuple(op.operands[:2]) != tuple(members[k - 1].results):
                raise ValueError("a scaled tile must consume both results of its quantizer")
            outputs = []
            for panel in range(op.results[0].type.get_shape()[1] // 32):
                def address(value, stride):
                    return b.binary("add", addresses[value], b.constant(panel * stride)) if panel else addresses[value]

                state, w = b.op("virtual_dma_load_fp8", [state, address(weight, 1024), b.constant(1024)],
                                [STATE, "i32", "i32"], [STATE, FP8])
                wt, acc = "!atlas.virtual_mxu_weight<1>", "!atlas.virtual_mxu_acc<1>"
                state, handle = b.op("virtual_mxu_load_weight", [state, w], [STATE, FP8], [STATE, wt], "unit = 1 : i32")
                state, partial = b.op("virtual_mxu_reset", [state, values[x], handle], [STATE, FP8, wt], [STATE, acc])
                state, result = b.op("virtual_mxu_readout_bf16", [state, partial], [STATE, acc], [STATE, BF16])
                state, scale = _broadcast(b, state, f"scale{k}_{panel}", (raw, scratch), address(sw, 128), values[sx])
                scaled = b.combine("mul", result, scale)
                state, offset = _broadcast(b, state, f"bias{k}_{panel}", (raw, scratch), address(bias, 64))
                outputs.append(b.combine("add", scaled, offset))
            values[op.results[0]] = outputs
        elif mapping == MUL:
            left, right = op.operands
            if left == right or any(v not in values or v.owner.attributes["mapping"].data != LINEAR
                                    for v in (left, right)):
                raise ValueError("a product join requires two distinct scaled projections")
            values[op.results[0]] = b.combine("mul", values[left][0], values[right][0])
        elif mapping == GELU:
            from .vpu_image import _pointwise

            value, = values[op.operands[0]]
            row = source_family("aten.gelu.default", "gelu_tanh")
            env = {"x": value}
            for result, kind, operands in row.sequence:
                args = [b.splat(v) if isinstance(v, int) else env[v] for v in operands]
                env[result] = b.value(_pointwise(kind, args), BF16)
            values[op.results[0]] = env[row.sequence[-1][0]]
        elif mapping == RELU:
            value, = values[op.operands[0]]
            values[op.results[0]] = b.op("virtual_vpu_unary", [value], [BF16], [BF16], 'kind = "relu"')
        else:
            raise ValueError("unsupported chain member")
    start = cursor
    outputs = []
    for operand in end.operands:
        result = values[operand]
        panels = result if isinstance(result, list) else [result]
        outputs.append(dict(address=cursor, bytes=2048 * len(panels)))
        for value in panels:
            state = b.op("virtual_dma_store_bf16", [state, value, b.constant(cursor), b.constant(2048)],
                         [STATE, BF16, "i32", "i32"], [STATE])
            cursor += 2048
    b.emit(f"return {state} : {STATE}")
    attrs = (f"atlas.input_dram_base = {base} : i64, atlas.output_dram_base = {start} : i64, "
             f"atlas.output_dram_bytes = {cursor - start} : i64")
    source = f"module {{\n  func.func @forward() -> {STATE} attributes {{{attrs}}} {{\n" + "\n".join(b.lines) + "\n  }\n}\n"
    return source, (ports, outputs)


def phase(tiles, adapter, dispatch, entry, *, optional=False):
    from .vpu_image import compile_virtual

    selection = tiles.selection
    keys = [s.data for s in dispatch.attributes["sites"]]
    records = []
    for key, tile in zip(keys, list(dispatch.regions[0].block.ops)[:-1], strict=True):
        site = _site(adapter.nodes[key])
        mapping = tile.attributes["mapping"].data
        if ir.op_name(tile) == ROW:
            row = adapter.staged[adapter.nodes[key]][0]
            record = dict(family=row.name, source_sites=[site], reduction_interface=adapter.reductions[adapter.nodes[key]][1])
        elif mapping in (FEATURE, MUL, *BROADCAST_OPS):
            row, _ = vpu_match(adapter.nodes[key])
            record = dict(family=row.name, source_sites=[site], source_operand_maps=vpu_operand_maps(row, adapter.nodes[key]))
        else:
            name = "qlinear" if mapping in PRODUCTS.values() else {PACK: "quantize_act", RELU: "relu", GELU: "gelu_tanh"}[mapping]
            record = dict(family=name, source_sites=[site])
        if mapping == PACK:
            record["reference_sites"] = [adapter.quantizer_reference_sites[site]]
        records.append(record)

    if dispatch.attributes["mapping"].data in BROADCAST_OPS:
        result = _broadcast_phase(tiles, adapter, dispatch, entry, optional)
        if result is None:
            return None
        source, launches, dma = result
        return source, launches, dict(members=records, unit=selection.unit, dma_bytes_per_invocation=dma)

    if records[0]["family"] in ("rms_norm", "softmax"):
        from .reduction_mapping import row_chain

        reduction, product, end = dispatch.regions[0].block.ops
        result = row_chain(tiles, reduction, product, len(end.operands) == 2, entry, optional=optional)
        if result is None:
            return None
        source, launches, dma = result
        return source, launches, dict(members=records, unit=selection.unit, dma_bytes_per_invocation=dma)

    source, ports = virtual_program(dispatch, selection.geometry.input_base)

    def build(work):
        count = sum(adapter.nodes[key].results[0].type.get_shape()[1] // 32 for key, row in zip(keys, records, strict=True)
                    if row["family"] == "qlinear")
        products = {op: count for op in ("VMATPUSH_W_MXU1", "VMATMUL_MXU1", "VMATPOP_BF16_MXU1",
                                         "VMUL_BF16", "VADD_BF16")}
        products["VFP8PACK"] = sum(row["family"] == "quantize_act" for row in records)
        products["VRELU"] = sum(row["family"] == "relu" for row in records)
        products["VMUL_BF16"] += sum(row["family"] == "mul" for row in records)
        activations = sum(row["family"] == "gelu_tanh" for row in records)
        if activations:
            products["VTANH"] = activations
            products["VMUL_BF16"] += 6 * activations
            products["VADD_BF16"] += 2 * activations
        image, _, _ = compile_virtual(source, selection.design, selection.geometry, selection.binaries, work,
                                      mapping=selection.mapping, products=products)
        return image, ports, True, None, work

    key = ("chain", source)
    if optional and not tiles.admits(key, build):
        return None
    index, _, (inputs, outputs), _, _ = tiles.image(key, build)
    reads = []
    for i, result in enumerate(outputs):
        columns = result["bytes"] // 64
        reads.append(f"""  for (size_t c = 0; c < {columns}; c += 32) {{
    if (ctx->io.read(ctx->io.context, {result['address']}u + c * 64, (uint8_t *)ctx->result, 2048u)) return -2;
    uint16_t *out = outputs[{i}];
    for (size_t i = 0; i < 32; ++i)
      for (size_t j = 0; j < 32; ++j)
        out[i * {columns} + c + j] = ctx->result[j / 16 * 512 + i * 16 + j % 16];
  }}""")
    host = _chain_host(entry, index, inputs, outputs, reads)
    return host, [index], dict(members=records, unit=selection.unit,
                               dma_bytes_per_invocation=sum(p["bytes"] for p in inputs + outputs))


def _chain_host(entry, index, inputs, outputs, reads):
    writes = [f"  if (ctx->io.write(ctx->io.context, {p['address']}u, inputs[{i}], {p['bytes']}u)) return -2;"
              for i, p in enumerate(inputs)]
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
{chr(10).join(writes)}
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs) + len(outputs)}u);
  if (!status) status = atlas_host_wait_for_completion(ctx->host, ctx->polls);
  if (status) return status;
{chr(10).join(reads)}
  return 0;
}}
"""


def _broadcast_phase(tiles, adapter, dispatch, entry, optional):
    from .native_support import TILE_BYTES
    from .vpu_image import stream_program

    selection = tiles.selection
    block = dispatch.regions[0].block
    *body, end = block.ops
    if tuple(op.attributes["mapping"].data for op in body) != BROADCAST_OPS:
        return None
    base = cursor = selection.geometry.input_base
    results = [op.results[0] for op in body]
    spans = {}
    for value in (*block.args, *results):
        size = 2 * prod(value.type.get_shape())
        spans[value] = (cursor, cursor + size)
        cursor += max(TILE_BYTES, size)
    inputs = {v: spans[v] for v in block.args}
    records, ports = [], []
    for i, (op, site) in enumerate(zip(body, dispatch.attributes["sites"], strict=True)):
        original = adapter.nodes[site.data]
        if _contract(adapter, original) != (op.attributes["mapping"].data, None):
            raise ValueError("broadcast dispatch differs from its source contract")
        row, _ = vpu_match(original)
        feature, = (j for j, v in enumerate(op.operands) if v.type != results[i].type)
        first, stop = spans[results[i]]
        source = stream_program(row, (stop - first) // TILE_BYTES, [spans[v][0] for v in op.operands],
                                TILE_BYTES, first, feature=feature)
        ports.append([(v, spans[v], None if v in inputs else results.index(v)) for v in op.operands])
        records.append(dict(source=source, results={results[i]: spans[results[i]]}, last=i == len(body) - 1))

    def port(value):
        first, stop = spans[value]
        return dict(address=first, bytes=stop - first)

    frame = list(map(port, block.args)), list(map(port, results))
    key = ("broadcast", *(r["source"] for r in records))
    if optional and not selection.admit_region(key, frame, records, ports, inputs, cursor - base):
        return None
    index, _, (args, buffers), _, _ = tiles.image(key, None)
    reads = [f"  if (ctx->io.read(ctx->io.context, {p['address']}u, outputs[{i}], {p['bytes']}u)) return -2;"
             for i, p in enumerate(map(port, end.operands))]
    dma = sum(port(v)["bytes"] for op in body for v in (*op.operands, *op.results))
    return _chain_host(entry, index, args, buffers, reads), [index], dma
