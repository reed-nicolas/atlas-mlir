"""Pack an image before its windows are gathered, so that Atlas packs each element once and gathers codes."""

import math

from merlin.compiler.discovery import elementwise
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.moves import SETUP, is_move, trace
from merlin.compiler.interface.unary import emit
from merlin.compiler.placement.outlined import insert_boundary, stamp
from xdsl.dialects import arith, func, tensor
from xdsl.dialects.builtin import ArrayAttr, Float8E4M3FNType, FloatAttr, IntegerAttr, TensorType, bf16, i64
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir import Block, Region
from xdsl.rewriter import InsertPoint, Rewriter

from . import virtual_gather

FP8, TILE = Float8E4M3FNType(), 1024


def _scale(op, positions):
    """The fixed exponent byte of a PACK of one tile, or None for any other call."""
    if not isinstance(op, GenericOp) or [value.type for value in op.results] != [TensorType(FP8, (32, 32))]:
        return None
    try:
        lane = elementwise.recognize(elementwise.computation(op, positions)[2].block)
    except InterfaceError:
        return None
    return lane.scale_code if lane.operation == "scaled_e4m3_rne" else None


def _groups(ops):
    """Connected BF16 moves, each group in operation order with the constants that it fills with."""
    parent = {op: op for op in ops if is_move(op) and op.results[0].type.element_type == bf16}

    def find(op):
        while parent[op] is not op:
            parent[op] = op = parent[parent[op]]
        return op

    found = {}
    for op in parent:
        for value in op.operands:
            if value.owner in parent:
                parent[find(op)] = find(value.owner)
    for op in parent:
        found.setdefault(find(op), []).append(op)
    for members in found.values():
        setup, pending = {}, [value for op in members for value in op.operands]
        for value in pending:  # The operands of the setup join the list while it is read.
            if isinstance(value.owner, SETUP):
                setup[value.owner] = None
                pending.extend(value.owner.operands)
        yield members, list(setup)


def _on_codes(op, values):
    """Clone a move, or the zero that it fills with, for E4M3 codes. It keeps the names of its captured calls."""
    if isinstance(op, arith.ConstantOp):
        copy = arith.ConstantOp(FloatAttr(0.0, FP8))
    else:
        copy = op.clone(values)
        for value in (*copy.results, *(value for region in copy.regions for value in region.block.args)):
            Rewriter.replace_value_with_new_type(value, TensorType(FP8, value.type.get_shape())
                                                 if isinstance(value.type, TensorType) else FP8)
    copy.attributes = {key: value for key, value in op.attributes.items() if key == "prov.original_sites"}
    return copy


def _grouped(kind, value, wanted, insert):
    """The same elements in another shape, by one reshape that groups all axes of the longer one."""
    rank = max(len(wanted), len(value.type.get_shape()))
    if len(wanted) == len(value.type.get_shape()) == 1:
        return value
    axes = ArrayAttr([ArrayAttr(IntegerAttr(axis, i64) for axis in range(rank))])
    result = TensorType(value.type.element_type, wanted)
    if kind is tensor.ExpandShapeOp:
        return insert(kind(value, [], axes, wanted, result))
    return insert(kind.create(operands=[value], result_types=[result], properties={"reassociation": axes}))


def _cut(value, insert):
    """The elements of a BF16 value in memory order, as whole tiles."""
    shape = value.type.get_shape()
    if shape == (32, 32):
        return [value]

    def part(source, offsets, sizes):
        return insert(tensor.ExtractSliceOp.from_static_parameters(source, offsets, sizes))

    # Only the last tile takes zeros, so the host copies every other tile straight from the value.
    whole, rest = divmod(math.prod(shape), TILE)
    flat = _grouped(tensor.CollapseShapeOp, value, [math.prod(shape)], insert)
    tiles = []
    if whole:
        most = part(flat, [0], [whole * TILE]) if rest else flat
        rows = _grouped(tensor.ExpandShapeOp, most, [whole * 32, 32], insert)
        tiles = [part(rows, [32 * tile, 0], [32, 32]) for tile in range(whole)]
    if rest:
        zero = insert(arith.ConstantOp(FloatAttr(0.0, bf16)))
        room = insert(tensor.SplatOp(zero, [], TensorType(bf16, [TILE])))
        last = part(flat, [whole * TILE], [rest]) if whole else flat
        tiles.append(_grouped(tensor.ExpandShapeOp, insert(
            tensor.InsertSliceOp.from_static_parameters(last, room, [0], [rest])), [32, 32], insert))
    return tiles


def _joined(codes, shape, insert):
    """The codes of the tiles of _cut in the shape of the value that they came from."""
    if shape == (32, 32):
        return codes[0]
    flat, size = codes[0], math.prod(shape)
    if len(codes) > 1:
        flat = insert(tensor.ConcatOp(codes, 0, TensorType(FP8, [len(codes) * 32, 32])))
    flat = _grouped(tensor.CollapseShapeOp, flat, [len(codes) * TILE], insert)
    if size % TILE:
        flat = insert(tensor.ExtractSliceOp.from_static_parameters(flat, [0], [size]))
    return _grouped(tensor.ExpandShapeOp, flat, shape, insert)


def pack_before_windows(module, design):
    """Let the PACKs of gathered tiles trade places with the moves that gather them, and return how many were saved.

    A fixed PACK works on each element alone and packs zero to zero, so it gives the same codes before a move and after
    it. All the tiles need one exponent, there have to be fewer tiles before the moves, and the moves have to be windows
    that one Atlas image gathers. The exponent of a live PACK is a peak over the tiles that it reads, so such a PACK
    stays where it is. The moves of the codes become one placed computation of the design's gather mapping.
    """
    ops = list(ir.entry_function(module).body.block.ops)
    positions, saved = {op: index for index, op in enumerate(ops)}, 0
    for members, setup in _groups(ops):
        inside, moves = {*members, *setup}, sorted((*members, *setup), key=positions.__getitem__)
        sources = list(dict.fromkeys(value for op in moves for value in op.operands if value.owner not in inside))
        packs = sorted({use.operation for op in members for value in op.results for use in value.uses} - inside,
                       key=lambda op: positions.get(op, -1))
        tiles = [-(-math.prod(value.type.get_shape()) // TILE) for value in sources]
        scales = {_scale(op, positions) for op in packs} if 0 < sum(tiles) < len(packs) else set()
        if len(scales) != 1 or None in scales or any(positions.get(value.owner, -1) > positions[packs[0]] for value in sources):
            continue
        body = Block(arg_types=[TensorType(FP8, (32, 32))] * sum(tiles))

        def inner(op):
            body.add_op(op)
            return op.results[0]

        values, codes = {}, iter(body.args)
        for value, count in zip(sources, tiles, strict=True):
            values[value] = _joined([next(codes) for _ in range(count)], value.type.get_shape(), inner)
        for op in moves:
            values[op.results[0]] = inner(_on_codes(op, values))
        body.add_op(func.ReturnOp(*(values[op.inputs[0]] for op in packs)))
        try:
            if virtual_gather.window(body, trace(body)) is None:
                continue
        except InterfaceError:
            continue
        scale, = scales
        attributes = {key: value for key, value in packs[0].attributes.items() if key.startswith("prov.")}
        attributes["prov.original_sites"] = ArrayAttr(
            dict.fromkeys(site for op in packs for site in op.attributes.get("prov.original_sites", ())))
        point = InsertPoint.before(packs[0])

        def insert(op):
            Rewriter.insert_op(op, point)
            return op.results[0]

        def pack(tile):
            empty, lane = emit(tile, "scaled_e4m3_rne", scale_code=scale)
            lane.attributes.update(attributes)
            insert(empty)
            return insert(lane)

        packed = [pack(tile) for value in sources for tile in _cut(value, insert)]
        names = dict.fromkeys(name.data for op in members if (name := op.attributes.get("prov.region_id")) is not None)
        call = insert_boundary(module, packed, Region(body), design.name, "gather", "move", names)
        insert(call)
        for op, result in zip(packs, call.results, strict=True):
            op.results[0].replace_all_uses_with(result)
            Rewriter.erase_op(op)
        for op in reversed(moves):
            if not any(value.uses for value in op.results):
                Rewriter.erase_op(op)
        saved += len(packs) - len(packed)
    if saved:
        stamp(module, {design.name: design.sha256})
        module.verify()
    return saved
