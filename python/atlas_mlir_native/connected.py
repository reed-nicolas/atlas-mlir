"""One Atlas image for a connected dispatch: its members run in program order and hand values on in VMEM.

Each member is a program entry that takes the previous entry's values and returns the values it hands on;
`--compose-atlas-program` joins them, so the spill pass keeps every handed tile in VMEM. DMA carries only
the dispatch's operands in and its result out.
"""
import json

from .float_virtual import Builder, S, T
from .native_support import TILE_BYTES

F = "!atlas.virtual_fp8"
FLAGS = "atlas.contraction_side_frame, atlas.retain_bf16_accumulators, "
READOUT = "bf16_column_halves"
KINDS = {"vpu_quantize_static": "quantize", "vpu_relu": "relu"}


def _align(value, alignment=TILE_BYTES):
    return -(-value // alignment) * alignment


def members(dispatch):
    """Each member's kind and operand origins, ("arg", i) or ("member", k, r); refuses what one chain cannot hand on."""
    from merlin.compiler.frontend.ir import op_name
    from merlin.compiler.interface.tiles import SCALED

    block = dispatch.regions[0].blocks[0]
    *body, yielded = block.ops
    origin = {arg: ("arg", i) for i, arg in enumerate(block.args)}
    rows = []
    for k, op in enumerate(body):
        kind = "scaled" if op_name(op) == SCALED else KINDS.get(op.attributes["mapping"].data)
        operands = [origin[value] for value in op.operands]
        previous = rows[-1]["kind"] if rows else None
        handed = [o for o in operands if o[0] == "member"]
        if kind == "scaled":
            # The host checks a bias-free product's restored domain only when it is the result.
            valid = previous == "quantize" and operands[:2] == [("member", k - 1, 0), ("member", k - 1, 1)] \
                and all(o[0] == "arg" for o in operands[2:]) and (len(operands) == 5 or k == len(body) - 1)
        else:
            valid = kind is not None and handed in ([], [("member", k - 1, 0)]) and previous != "quantize"
        if not valid or any(sum(1 for _ in r.uses) != 1 for r in op.results):
            raise ValueError("a connected member reads dispatch operands and hands one tile to the next member")
        rows.append(dict(kind=kind, op=op, operands=operands))
        origin.update({value: ("member", k, r) for r, value in enumerate(op.results)})
    results = [origin[value] for value in yielded.operands]
    if rows[-1]["kind"] == "quantize" or results != [("member", len(rows) - 1, 0)]:
        raise ValueError("a connected dispatch yields the one tile of its last member")
    return rows


def _function(name, args, results, attributes, body):
    signature = ", ".join(f"%in{i}: {t}" for i, t in enumerate(args))
    returns = f"({', '.join([S, *results])})" if results else S
    return [f"  func.func @{name}({signature}) -> {returns} attributes {{{FLAGS}{attributes}}} {{",
            f'    %start = "atlas.virtual_start"() : () -> {S}', *body, "  }"]


def _source(builder, handed, address):
    if handed:
        return "%in0"
    return builder.dma_load(builder.constant(address), TILE_BYTES)


def _quantize(name, code, handed, address, base):
    lines = []
    b = Builder(lines)
    tile = _source(b, handed, address)
    codes = b.value(f'"atlas.virtual_raw_pack_fp8"({tile}, {b.constant(code)}) : ({T}, i32) -> {F}', F)
    lines.append(f"    return {b.state}, {codes} : {S}, {F}")
    return _function(name, [T] if handed else [], [F], f"atlas.input_dram_base = {base} : i64", lines)


def _relu(name, handed, address, base):
    lines = []
    b = Builder(lines)
    tile = _source(b, handed, address)
    result = b.value(f'"atlas.virtual_vpu_unary"({tile}) {{kind = "relu"}} : ({T}) -> {T}', T)
    lines.append(f"    return {b.state}, {result} : {S}, {T}")
    return _function(name, [T] if handed else [], [T], f"atlas.input_dram_base = {base} : i64", lines)


def _rows(name, base):
    """Move a readout tile from column halves to row-major order with word copies, 32 rows of 16 words."""
    lines = []
    b = Builder(lines)
    b.slot("halves")
    b.slot("rows")
    b.save("halves", "%in0")
    b.save("rows", b.splat(0))

    def row(index, values):
        source, target = b.binary("shl", index, b.constant(3)), b.binary("shl", index, b.constant(4))
        for word in range(16):
            b.store("rows", (target, word), b.load("halves", (source, word // 8 * 256 + word % 8), 4), 4)
        return []

    b.loop("row", 32, [], row)
    result = b.restore("rows")
    lines.append(f"    return {b.state}, {result} : {S}, {T}")
    return _function(name, [T], [T], f"atlas.input_dram_base = {base} : i64", lines)


def _publish(name, port, base):
    lines = []
    b = Builder(lines)
    b.dma_store(b.constant(port["address"]), "%in0", port["bytes"])
    lines.append(f"    return {b.state} : {S}")
    return _function(name, [T], [], f"atlas.input_dram_base = {base} : i64, atlas.output_dram_base = "
                     f"{port['address']} : i64, atlas.output_dram_bytes = {port['bytes']} : i64", lines)


def compile_chain(rows, geometry, work, lower, contraction):
    """Write `work/virtual.mlir` for the connected members and return its ABI.

    `contraction(op)` is the tile program of a scaled member and `lower(src, dest, passes)` runs atlas-opt in
    `work`. Each input names the member and operand it carries. The output is the result tile.
    """
    base = cursor = geometry.input_base
    inputs, functions, resident, layout = [], [], None, None

    def port(k, operand, size, dtype, layout_name):
        nonlocal cursor
        inputs.append(dict(index=len(inputs), address=cursor, bytes=size, dtype=dtype, layout=layout_name,
                           member=k, operand=operand))
        cursor += size
        return inputs[-1]["address"]

    for k, row in enumerate(rows):
        op, kind, handed = row["op"], row["kind"], row["operands"][0][0] == "member"
        name = f"member{k}"
        if kind == "quantize":
            if handed and layout == READOUT:
                functions.append(_rows(f"{name}_rows", base))
            address = None if handed else port(k, 0, TILE_BYTES, "bf16", "flat")
            code = op.attributes["configuration"].data["scale_code"].value.data
            functions.append(_quantize(name, code, handed, address, base))
            layout = "row_major"
        elif kind == "relu":
            address = None if handed else port(k, 0, TILE_BYTES, "bf16", "flat")
            functions.append(_relu(name, handed, address, base))
            layout = layout if handed else "flat"
        else:
            cursor = _align(cursor)
            (work / f"{name}.mlir").write_text(contraction(op))
            readout = "bias load-sides=3" if len(op.operands) == 5 else "scale load-sides=1"
            options = (f"abi-report={name}.json window-base={cursor} authored-readout={readout} "
                       "handed-inputs=1 hand-results=1")
            lower(f"{name}.mlir", f"{name}.virtual.mlir", [f"lower-atlas-tile-to-virtual={options}"])
            abi = json.loads((work / f"{name}.json").read_text())
            sides = iter((3, 4))
            for entry in abi["inputs"]:
                inputs.append(dict(entry, index=len(inputs), member=k,
                                   operand=next(sides) if entry["layout"] == "channels" else 2))
                cursor = max(cursor, entry["address"] + entry["bytes"])
            resident = abi["resident_vmem"]
            text = (work / f"{name}.virtual.mlir").read_text()
            text = text[text.index("func.func @"):text.rindex("}")]
            functions.append(["  func.func @" + name + text[text.index("("):].rstrip()])
            layout = READOUT
    cursor = _align(cursor, 64)
    outputs = [dict(index=0, address=cursor, bytes=TILE_BYTES, dtype="bf16", layout=layout)]
    names, text = [], []
    for function in functions:
        names.append(function[0].split("@", 1)[1].split("(", 1)[0])
        text.extend(function)
    names.append("publish")
    text.extend(_publish("publish", outputs[0], base))
    entries = ", ".join(f'"{name}"' for name in names)
    (work / "linked.mlir").write_text(f"module attributes {{atlas.program_entries = [{entries}]}} {{\n"
                                      + "\n".join(text) + "\n}\n")
    lower("linked.mlir", "virtual.mlir", ["compose-atlas-program"])
    abi = {"schema": "atlas.oot.tile-abi.v1", "entry": "forward", "inputs": inputs, "outputs": outputs}
    if resident is not None:
        abi["resident_vmem"] = dict(resident, loads=[load for load in resident["loads"]
                                                    if any(p["address"] == load["address"] for p in inputs)])
    return abi
