"""Bind authored tile contracts and compile the chain selected by Merlin."""

from dataclasses import replace
from functools import partial

import numpy as np
from xdsl.dialects.builtin import StringAttr
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface.tiles import reduction_op, reference_recipe, tile_op
from merlin.compiler.pipeline import lower_prepared
from merlin.oot.repository.forms import supports_region

from atlas_mlir.toolchain import data_root

from .device_image import load_policy
from .mixed_authored import _site, vpu_match, vpu_operand_maps
from .source_ops import QLinearOp, QuantizeActOp
from .tile_abi import MAPPING
from .virtual_quantizer import BF16, FP8, SLOT, STATE, Builder

PACK, LINEAR, RELU = "vpu_quantize_static", "mxu1_scaled_bias", "vpu_relu"
SHAPE = (32, 32)
ROWS = ("rms_norm", "softmax", "softmax_rne")
FEATURE = "feature_mul"


def _contract(adapter, op):
    from .authored_application import _linear_contract, _quantizer_contract

    if op in adapter.reductions:
        return adapter.norm_literals[_site(op)]["binding"]["recipe"]["mapping"], None
    if isinstance(op, QuantizeActOp):
        exponent, _ = _quantizer_contract(op)
        if (op.input.type.get_shape() == SHAPE and str(op.input.type.element_type) == "bf16"
                and exponent is not None):
            return PACK, exponent
    elif isinstance(op, QLinearOp) and op.bias is not None:
        q = op.lhs_codes.owner
        if (not isinstance(q, QuantizeActOp) or op.rhs_exp.type.get_shape() != (32, 1)
                or op.result.type.get_shape() != SHAPE or op.lhs_codes.type.get_shape() != SHAPE
                or _linear_contract(adapter, q, op) != (32, 32, 32, None)):
            return None
        exponent, _ = _quantizer_contract(q)
        if exponent is None:
            return None
        constants = {adapter.slots[k]: v for k, v in adapter.constants.items()}
        sums = constants[op.rhs_exp].astype(np.int64) + exponent
        if (np.all((-100 <= sums) & (sums <= 95))
                and np.all((constants[op.bias].view(np.uint16) & 0x7fff) < 0x7b00)):
            return LINEAR, None
    elif (match := vpu_match(op)) and match[0].name in ("relu", "mul"):
        result = op.results[0].type
        if match[0].name == "mul":
            shape = result.get_shape()
            if (len(shape) >= 2 and any(v.owner in adapter.reductions and v.type == result for v in op.inputs)
                    and any(v.type.get_shape() == shape[-1:] for v in op.inputs)
                    and op.outputs[0].has_one_use() and op.outputs[0].owner.name == "tensor.empty"):
                return FEATURE, None
            return None
        if (result.get_shape() == SHAPE and str(result.element_type) == "bf16"
                and op.outputs[0].has_one_use() and op.outputs[0].owner.name == "tensor.empty"):
            return RELU, None


def authored_support(manifest):
    scoped = replace(manifest, chain_scope="region", chain_mappings=(PACK, LINEAR, RELU, FEATURE, *ROWS))
    return partial(supports_region, scoped)


def schedule(adapter, commands, aliases):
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
        if (cmd["target"] == "device" and not any(slot in aliases for slot in cmd["reads"])
                and (binding := _contract(adapter, adapter.nodes[key]))):
            contracts[key] = binding
    if not {LINEAR, FEATURE}.intersection(mapping for mapping, _ in contracts.values()):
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
        if mapping in ROWS:
            _, members, (x,), _, _ = adapter.staged[original]
            bound = reduction_op(design, mapping, values[x])
            erase = [ops[m] for m in members[:-1]]
        else:
            operands = op.operands
            if mapping in (RELU, FEATURE):
                operands = op.inputs
                erase = [op.outputs[0].owner]
            bound = tile_op(design, mapping, operands, exponent=exponent, source=True)
        bound.attributes["prov.region_id"] = StringAttr(key)
        bound.attributes["prov.original_sites"] = op.attributes["prov.original_sites"]
        values.update(zip(original.results, bound.results, strict=True))
        Rewriter.replace_op(op, bound)
        for dead in reversed(erase):
            Rewriter.erase_op(dead)
    recipes = [reference_recipe(design, name) for name in sorted({m for m, _ in contracts.values()})]
    prepared = FrontendProgram.from_prepared_ir(adapter.prepared.name, ir.print_generic(module),
                                                captured=adapter.prepared)
    lowered = lower_prepared(prepared, [design], policy.plan, tile_recipe=recipes,
                             supports_region=authored_support(policy.manifest))
    function = ir.entry_function(ir.parse(lowered.text, dialects=adapter.dialects))
    dispatches = [op for op in function.body.block.ops if ir.op_name(op) == "merlin_iface.dispatch"]
    if not dispatches:
        return commands, {}
    selected = prove_dispatches(adapter, contracts, dispatches)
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
        phase(adapter.image_selection.candidates, adapter, dispatch, "proof")
    adapter.chains = chains
    return selected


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
            if k == 0:
                state, tile = b.load_bf16(state, addresses[op.operands[0]], 1024)
            else:
                state, tile = _rows(b, state, f"rows{k}", (scratch, rows), values[op.operands[0]])
            exponent = b.constant(op.attributes["exponent"].value.data)
            scale = b.binary("add", exponent, b.constant(127))
            codes = b.op("virtual_raw_pack_fp8", [tile, scale], [BF16, "i32"], [FP8])
            values[op.results[0]], values[op.results[1]] = codes, exponent
        elif mapping == LINEAR:
            x, sx, weight, sw, bias = op.operands
            if tuple(op.operands[:2]) != tuple(members[k - 1].results):
                raise ValueError("a scaled tile must consume both results of its quantizer")
            state, w = b.op("virtual_dma_load_fp8", [state, addresses[weight], b.constant(1024)],
                            [STATE, "i32", "i32"], [STATE, FP8])
            wt, acc = "!atlas.virtual_mxu_weight<1>", "!atlas.virtual_mxu_acc<1>"
            state, handle = b.op("virtual_mxu_load_weight", [state, w], [STATE, FP8], [STATE, wt], "unit = 1 : i32")
            state, partial = b.op("virtual_mxu_reset", [state, values[x], handle], [STATE, FP8, wt], [STATE, acc])
            state, result = b.op("virtual_mxu_readout_bf16", [state, partial], [STATE, acc], [STATE, BF16])
            state, scale = _broadcast(b, state, f"scale{k}", (raw, scratch), addresses[sw], values[sx])
            scaled = b.combine("mul", result, scale)
            state, offset = _broadcast(b, state, f"bias{k}", (raw, scratch), addresses[bias])
            values[op.results[0]] = b.combine("add", scaled, offset)
        elif mapping == RELU:
            values[op.results[0]] = b.op("virtual_vpu_unary", [values[op.operands[0]]], [BF16], [BF16], 'kind = "relu"')
        else:
            raise ValueError("unsupported chain member")
    output = dict(address=cursor, bytes=2048)
    state = b.op("virtual_dma_store_bf16", [state, values[end.operands[0]], b.constant(cursor), b.constant(2048)],
                 [STATE, BF16, "i32", "i32"], [STATE])
    b.emit(f"return {state} : {STATE}")
    attrs = (f"atlas.input_dram_base = {base} : i64, atlas.output_dram_base = {cursor} : i64, "
             "atlas.output_dram_bytes = 2048 : i64")
    source = f"module {{\n  func.func @forward() -> {STATE} attributes {{{attrs}}} {{\n" + "\n".join(b.lines) + "\n  }\n}\n"
    return source, (ports, [output])


def phase(tiles, adapter, dispatch, entry):
    from .vpu_image import compile_virtual

    selection = tiles.selection
    keys = [s.data for s in dispatch.attributes["sites"]]
    records = []
    for key, tile in zip(keys, list(dispatch.regions[0].block.ops)[:-1], strict=True):
        site = _site(adapter.nodes[key])
        mapping = tile.attributes["mapping"].data
        if mapping in ROWS:
            row = adapter.staged[adapter.nodes[key]][0]
            record = dict(family=row.name, source_sites=[site], reduction_interface=adapter.reductions[adapter.nodes[key]])
        elif mapping == FEATURE:
            row, _ = vpu_match(adapter.nodes[key])
            record = dict(family=row.name, source_sites=[site], source_operand_maps=vpu_operand_maps(row, adapter.nodes[key]))
        else:
            name = {PACK: "quantize_act", RELU: "relu", LINEAR: "qlinear"}[mapping]
            record = dict(family=name, source_sites=[site])
        if mapping == PACK:
            record["reference_sites"] = [adapter.quantizer_reference_sites[site]]
        records.append(record)

    if records[0]["family"] in ("rms_norm", "softmax"):
        from .reduction_mapping import row_chain

        reduction, product, end = dispatch.regions[0].block.ops
        source, launches, dma = row_chain(tiles, reduction, product, len(end.operands) == 2, entry)
        return source, launches, dict(members=records, unit=selection.unit, dma_bytes_per_invocation=dma)

    source, ports = virtual_program(dispatch, selection.geometry.input_base)

    def build(work):
        count = sum(row["family"] == "qlinear" for row in records)
        products = {op: count for op in ("VFP8PACK", "VMATPUSH_W_MXU1", "VMATMUL_MXU1", "VMATPOP_BF16_MXU1",
                                         "VMUL_BF16", "VADD_BF16", "VRELU")}
        image, _, _ = compile_virtual(source, selection.design, selection.geometry, selection.binaries, work,
                                      mapping=selection.mapping, products=products)
        return image, ports, True, None, work

    index, _, (inputs, outputs), _, _ = tiles.image(("chain", source), build)
    writes = [f"  if (ctx->io.write(ctx->io.context, {p['address']}u, inputs[{i}], {p['bytes']}u)) return -2;"
              for i, p in enumerate(inputs)]
    result, = outputs
    host = f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
{chr(10).join(writes)}
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs) + 1}u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  if (ctx->io.read(ctx->io.context, {result['address']}u, (uint8_t *)ctx->result, {result['bytes']}u)) return -2;
  uint16_t *out = outputs[0];
  for (size_t i = 0; i < 32; ++i)
    for (size_t j = 0; j < 32; ++j)
      out[i * 32 + j] = ctx->result[j / 16 * 512 + i * 16 + j % 16];
  return 0;
}}
"""
    return host, [index], dict(members=records, unit=selection.unit,
                               dma_bytes_per_invocation=sum(p["bytes"] for p in inputs + outputs))
