"""Pack an image before its windows are gathered, so that Atlas packs each element once and gathers codes."""

import math

from merlin.compiler.discovery import elementwise, moves
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.moves import trace
from merlin.compiler.interface.unary import emit
from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import ArrayAttr, Float8E4M3FNType, FloatAttr, IntegerAttr, TensorType, bf16, i64
from xdsl.dialects.linalg.ops import GenericOp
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


def _on_codes(op, values):
    """Clone a move, or the zero that it fills with, for E4M3 codes."""
    if isinstance(op, arith.ConstantOp):
        return arith.ConstantOp(FloatAttr(0.0, FP8))
    copy = op.clone(values)
    for value in (*copy.results, *(copy.body.block.args if isinstance(copy, GenericOp) else ())):
        Rewriter.replace_value_with_new_type(value, TensorType(FP8, value.type.get_shape())
                                             if isinstance(value.type, TensorType) else FP8)
    return copy


def _pack(value, scale, attributes, insert):
    """Pack the elements of a value in memory order, as whole tiles, and give their codes its shape."""
    shape = value.type.get_shape()
    size = math.prod(shape)
    count = -(-size // TILE)

    def grouped(kind, value, wanted):
        rank = max(len(wanted), len(value.type.get_shape()))
        if len(wanted) == len(value.type.get_shape()) == 1:
            return value
        axes = ArrayAttr([ArrayAttr(IntegerAttr(axis, i64) for axis in range(rank))])
        result = TensorType(value.type.element_type, wanted)
        if kind is tensor.ExpandShapeOp:
            return insert(kind(value, [], axes, wanted, result))
        return insert(kind.create(operands=[value], result_types=[result], properties={"reassociation": axes}))

    def pack(tile):
        empty, body = emit(tile, "scaled_e4m3_rne", scale_code=scale)
        body.attributes.update(attributes)
        insert(empty)
        return insert(body)

    def cut(source, offsets, sizes):
        return insert(tensor.ExtractSliceOp.from_static_parameters(source, offsets, sizes))

    if shape == (32, 32):
        return pack(value)
    # Only the last tile takes zeros, so the host copies every other tile straight from the value.
    flat, (whole, rest) = grouped(tensor.CollapseShapeOp, value, [size]), divmod(size, TILE)
    tiles = []
    if whole:
        rows = grouped(tensor.ExpandShapeOp, cut(flat, [0], [whole * TILE]) if rest else flat, [whole * 32, 32])
        tiles = [cut(rows, [32 * tile, 0], [32, 32]) for tile in range(whole)]
    if rest:
        zero = insert(arith.ConstantOp(FloatAttr(0.0, bf16)))
        room = insert(tensor.SplatOp(zero, [], TensorType(bf16, [TILE])))
        last = cut(flat, [whole * TILE], [rest]) if whole else flat
        tiles.append(grouped(tensor.ExpandShapeOp, insert(
            tensor.InsertSliceOp.from_static_parameters(last, room, [0], [rest])), [32, 32]))
    codes = [pack(tile) for tile in tiles]
    flat = grouped(tensor.CollapseShapeOp, insert(tensor.ConcatOp(codes, 0, TensorType(FP8, [count * 32, 32]))),
                   [count * TILE])
    if rest:
        flat = cut(flat, [0], [size])
    return grouped(tensor.ExpandShapeOp, flat, shape)


def pack_before_windows(module):
    """Let the PACKs of gathered tiles trade places with the moves that gather them, and return how many were saved.

    A fixed PACK works on each element alone and packs zero to zero, so it gives the same codes before a move and after
    it. All the tiles need one exponent, there have to be fewer tiles before the moves, and the moves have to be windows
    that one Atlas image gathers. The exponent of a live PACK is a peak over the tiles that it reads, so such a PACK
    stays where it is.
    """
    ops = list(ir.entry_function(module).body.block.ops)
    positions, saved = {op: index for index, op in enumerate(ops)}, 0
    for members in moves.groups(ops, {"bf16"}):
        sources, results, setup = moves.boundary(members)
        packs = sorted({use.operation for value in results for use in value.uses}, key=lambda op: positions.get(op, -1))
        tiles = sum(-(-math.prod(value.type.get_shape()) // TILE) for value in sources)
        scales = {_scale(op, positions) for op in packs} if 0 < tiles < len(packs) else set()
        if len(scales) != 1 or None in scales or any(positions.get(value.owner, -1) > positions[packs[0]] for value in sources):
            continue
        try:
            body = moves.computation(members, positions)[2].block
            if virtual_gather.window(body, trace(body)) is None:
                continue
        except InterfaceError:
            continue
        scale, = scales
        sites = dict.fromkeys(site for op in packs for site in op.attributes.get("prov.original_sites", ()))
        attributes = {key: value for key, value in packs[0].attributes.items() if key.startswith("prov.")}
        attributes["prov.original_sites"] = ArrayAttr(sites)
        point = InsertPoint.before(packs[0])

        def insert(op):
            Rewriter.insert_op(op, point)
            return op.results[0]

        values = {value: _pack(value, scale, attributes, insert) for value in sources}
        for op in sorted((*setup, *members), key=positions.__getitem__):
            values[op.results[0]] = insert(_on_codes(op, values))
        for op in packs:
            op.results[0].replace_all_uses_with(values[op.inputs[0]])
            Rewriter.erase_op(op)
        for op in sorted((*setup, *members), key=positions.__getitem__, reverse=True):
            if not any(value.uses for value in op.results):
                Rewriter.erase_op(op)
        saved += len(packs) - tiles
    if saved:
        module.verify()
    return saved
