"""Lower the host regions of an Atlas application."""

from dataclasses import replace
from math import prod
from pathlib import Path

import numpy as np
from m2m.ir.text import module_to_text, parse_module
from merlin.compiler.frontend import ir
from merlin.compiler.global_opt.host_slices import simplify_host_slices
from merlin.compiler.schedule.transform import apply_sequence
from merlin.infra.mlir import tensor_to_llvm
from merlin.infra.processes import run
from merlin.runtime.abi import POINTER_LIST_ABI, signature
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_phase import compile_host, list_pointers, outline_host, place_host_temporaries
from xdsl.dialects.arith import ConstantOp, ExtFOp, FastMathFlag, FastMathFlagsAttr, TruncFOp
from xdsl.dialects.builtin import TensorType, UnregisteredOp, bf16, f32
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.dialects.linalg.ops import CopyOp as LinalgCopyOp, GenericOp, TransposeOp
from xdsl.dialects.memref import CopyOp, MemRef
from xdsl.dialects.tensor import CollapseShapeOp, ConcatOp, EmptyOp, ExpandShapeOp, ExtractSliceOp, InsertSliceOp, SplatOp
from xdsl.ir.affine import AffineMap
from xdsl.rewriter import InsertPoint, Rewriter


def split_slices(text):
    """Return a host region TEXT that reads each slice of a reshaped tensor from the tensor before the reshape.

    A slice then reads the parts of a joined tensor, and the region need not write the whole of it. MLIR sees only the
    operations that move elements. Its folds of the others could change the word of a NaN or the sign of a zero, so each
    of those is an unknown operation there and comes back as it was. simplify_host_slices then rewrites only joins, slices,
    inserts, and reshapes. The comparison at the end covers which elements each operation reads, not the operations.
    """
    module, steps = ir.parse(text), []
    block = ir.entry_function(module).body.block
    before = _elements_read(block)
    for op in list(block.ops):
        if _moves(op):
            continue
        reads = _reads(op)
        step = _STEP.create(operands=reads, result_types=op.result_types)
        steps.append((op, reads))
        Rewriter.insert_op(step, InsertPoint.before(op))
        for value, new in zip(op.results, step.results, strict=True):
            value.replace_all_uses_with(new)
        op.detach()
    module = ir.parse(apply_sequence(module_to_text(module), Path(__file__).with_name("split_slices.mlir")))
    block = ir.entry_function(module).body.block
    kept = [op for op in block.ops if not _moves(op)]
    if len(kept) != len(steps) or any(ir.op_name(op) != "host.step" for op in kept):
        raise ValueError("the slices of a host region changed the operations that compute")
    for step, (op, reads) in zip(kept, steps, strict=True):
        Rewriter.replace_op(step, op.clone(dict(zip(reads, step.operands, strict=True))))
    simplify_host_slices(block)
    after = _elements_read(block)
    if len(after) != len(before) or not all(map(np.array_equal, after, before)):
        raise ValueError("the slices of a host region changed the elements that an operation reads")
    return module_to_text(module)


_STEP = UnregisteredOp.with_name("host.step")


def _moves(op):
    """Return whether OP only moves elements, or returns them. A slice at a place that only the run knows counts as computing."""
    if isinstance(op, ExtractSliceOp | InsertSliceOp):
        return not (op.offsets or op.sizes or op.strides)
    return isinstance(op, CollapseShapeOp | EmptyOp | ExpandShapeOp | ReturnOp | TransposeOp)


def _reads(op):
    """Return the values that OP reads, and its body from outside of it."""
    return [value for part in op.walk() for value in part.operands if not op.is_ancestor(value.owner)]


def _elements_read(block):
    """Return the numbers of the elements that each computing operation of BLOCK reads, and those that BLOCK returns.

    Each argument and each result of a computing operation numbers its own elements, and an element of an empty tensor is
    -1. The other operations only move the numbers. So two blocks whose computing operations are the same, in the same
    order, and read equal numbers give equal words for every input. A slice at a place that only the run knows is one of
    the computing operations, and it reads that place too.
    """
    numbers, total, read = {}, 0, []

    def number(values):
        nonlocal total
        for value in values:
            shape = value.type.get_shape() if isinstance(value.type, TensorType) else ()
            numbers[value] = np.arange(total, total + prod(shape)).reshape(shape)
            total += prod(shape)

    def place(op):
        return tuple(slice(at, at + (size - 1) * step + 1 if size else at, step) for at, size, step in zip(
            *(sizes.get_values() for sizes in (op.static_offsets, op.static_sizes, op.static_strides)), strict=True))

    number(block.args)
    for op in block.ops:
        if isinstance(op, ConcatOp):
            moved = np.concatenate([numbers[value] for value in op.inputs], op.dim.value.data)
        elif ir.op_name(op) == "bufferization.materialize_in_destination" and op.results:
            moved = numbers[op.operands[0]]
        elif not _moves(op) or isinstance(op, ReturnOp):
            read += [numbers[value] for value in _reads(op)]
            number(op.results)
            continue
        elif isinstance(op, EmptyOp):
            moved = np.broadcast_to(-1, op.results[0].type.get_shape())
        elif isinstance(op, TransposeOp):
            moved = numbers[op.inputs[0]].transpose(op.permutation.get_values())
        elif isinstance(op, ExtractSliceOp):
            moved = numbers[op.source][place(op)]
        elif isinstance(op, InsertSliceOp):
            moved = numbers[op.dest].copy()
            moved[place(op)] = numbers[op.source].reshape(op.static_sizes.get_values())
        else:
            moved = numbers[op.src]
        numbers[op.results[0]] = moved.reshape(op.results[0].type.get_shape())
    return read


def without_zero_rows(text, launched, dropped=()):
    """Return a host region TEXT whose LAUNCHED results end with their last live row, and the live rows of each result.

    The text has no result whose number is in DROPPED.
    A tile of a padded tensor is an insert of its live rows into zeros. Only a launch reads a LAUNCHED result, and it can
    clear the other rows in the port itself.
    """
    module = ir.parse(text)
    function = ir.entry_function(module)
    returned, rows, places = function.body.block.last_op, [], _places(function.body.block)
    for index, value in enumerate(returned.arguments):
        shape, op = value.type.get_shape(), value.owner
        rows.append(shape[0] if shape else 1)
        if index not in launched or len(shape) != 2 or not isinstance(op, InsertSliceOp):
            continue
        zeros, live = places.get(op.dest), op.source.type.get_shape()
        if (zeros is not None and (zeros == -1).all() and not (op.offsets or op.sizes or op.strides)
                and len(live) == 2 and live[1] == shape[1] and live == op.static_sizes.get_values()
                and set(op.static_offsets.get_values()) == {0} and set(op.static_strides.get_values()) == {1}):
            returned.operands[index] = op.source
            rows[-1] = live[0]
    returned.operands = [value for index, value in enumerate(returned.arguments) if index not in dropped]
    function.update_function_type()
    return module_to_text(module), rows


def source_rows(text, launched, rows):
    """Return (argument, first byte, bytes from row to row, live rows) for each LAUNCHED tile of ROWS rows cut from an argument.

    The rows of such a tile stand in the argument whole, and the rows after the live ones are zero. A tile that repeats one
    row has 0 bytes from row to row. Any other result is None.
    """
    block = ir.entry_function(ir.parse(text)).body.block
    found, places = [], _places(block)
    for index, value in enumerate(block.last_op.arguments):
        shape = value.type.get_shape()
        tile = places.get(value) if index in launched and len(shape) == 2 and shape[0] == rows else None
        found.append(None if tile is None else _row_steps(tile, value.type.element_type.size))
    return found


def joined_rows(text):
    """Return (first byte, bytes from row to row, rows, bytes of a row) in the result of a host region for each argument.

    This is None if the region does more than join the first rows and columns of tiles into its only result.
    """
    block = ir.entry_function(ir.parse(text)).body.block
    result = block.last_op.arguments[0]
    places = _places(block).get(result)
    if len(block.last_op.arguments) > 1 or places is None or places.min() < 0:
        return None
    # The places in the result, in the order of the elements that stand there, are a tile again.
    order, size, found = np.argsort(places, axis=None), result.type.element_type.size, []
    ends = np.searchsorted(places.ravel()[order], [i << _ARGUMENT for i in range(len(block.args) + 1)])
    for tile, start, end in zip(block.args, ends, ends[1:]):
        shape, given = tile.type.get_shape(), places.ravel()[order[start:end]] - (tile.index << _ARGUMENT)
        if len(shape) != 2 or start == end:
            return None
        rows, columns = (int(last) + 1 for last in divmod(given[-1], shape[1]))
        if not np.array_equal(given, (shape[1] * np.arange(rows)[:, None] + np.arange(columns)).ravel()):
            return None
        steps = _row_steps(order[start:end].reshape(rows, columns), size)
        if steps is None:
            return None
        found.append((*steps[1:], columns * size))
    return found


def turned_rows(text):
    """Return how the columns of its arguments stand in the only result of a host region that joins, permutes, and crops.

    The result is a stack of planes, and each column of a tile goes to one of them. This gives the elements of a plane, and
    for each run of rows (argument, first row, rows, first plane, columns, first place in the plane, step from row to row),
    in the order of the places. It is None if the region does anything else, or if its planes are not whole tiles side by
    side, from the first column of each. A crop can cut a tile before the next one, and such a region stays as it is.
    """
    block = ir.entry_function(ir.parse(text)).body.block
    result = block.last_op.arguments[0]
    places, shape = _places(block).get(result), result.type.get_shape()
    if (len(block.last_op.arguments) > 1 or places is None or places.min() < 0 or result.type.element_type.size != 2
            or any(len(arg.type.get_shape()) != 2 for arg in block.args)):
        return None
    widths = np.array([arg.type.get_shape()[1] for arg in block.args])
    for split in range(1, len(shape)):
        planes = places.reshape(np.prod(shape[:split], dtype=int), -1)
        if runs := _turned_runs(widths, planes):
            return planes.shape[1], runs
    return None


def _turned_runs(widths, planes):
    """The runs of `turned_rows` for PLANES, or None if they are not the columns of tiles with WIDTHS columns in their order.

    Each step takes as many planes as the narrowest tile that stands in them has columns, or the planes that are left.
    """
    runs, plane = [], 0
    while plane < len(planes):
        first = planes[plane]
        tiles, elements = first >> _ARGUMENT, first & (1 << _ARGUMENT) - 1
        columns = min(int(widths[tiles].min()), len(planes) - plane)
        if ((elements % widths[tiles]).any()
                or (planes[plane:plane + columns] != first + np.arange(columns)[:, None]).any()):
            return None
        ends, found = {}, []  # the run that each next row of a tile can join
        for place, (tile, row) in enumerate(zip(tiles.tolist(), (elements // widths[tiles]).tolist(), strict=True)):
            run = ends.pop((tile, row), None)
            if run and run[2] == 1:
                run[6] = place - run[5]
            elif run is None or place != run[5] + run[2] * run[6]:
                found.append(run := [tile, row, 0, plane, columns, place, 1])
            run[2] += 1
            ends[tile, row + 1] = run
        runs += found
        plane += columns
    return runs


_ARGUMENT = 40  # The bits of a place above the number of the element have the number of the argument.


def _places(block):
    """Return for each value that only cuts, joins, reshapes, permutes, and repeats arguments which of their elements stand in it.

    A zero is -1, and so is an element that nothing wrote.
    """
    places = {arg: (arg.index << _ARGUMENT) + np.arange(np.prod(arg.type.get_shape(), dtype=np.int64)).reshape(arg.type.get_shape())
              for arg in block.args}
    for op in block.ops:
        if isinstance(op, EmptyOp) or isinstance(op, SplatOp) and isinstance(op.input.owner, ConstantOp) and _is_zero(op.input.owner.value):
            places[op.results[0]] = np.full(op.results[0].type.get_shape(), -1)
        elif isinstance(op, CollapseShapeOp | ExpandShapeOp) and op.src in places:
            places[op.result] = places[op.src].reshape(op.result.type.get_shape())
        elif ir.op_name(op) == "bufferization.materialize_in_destination" and op.results and op.operands[0] in places:
            places[op.results[0]] = places[op.operands[0]]  # Merlin returns a reshaped join in the memory of the result.
        elif isinstance(op, TransposeOp) and op.inputs[0] in places:
            places[op.results[0]] = places[op.inputs[0]].transpose(op.permutation.get_values())
        elif isinstance(op, GenericOp) and _repeats(op) and op.operands[0] in places:
            shape = op.results[0].type.get_shape()
            at = op.indexing_maps.data[0].data.eval(np.ogrid[tuple(map(slice, shape))], ())
            places[op.results[0]] = np.broadcast_to(places[op.operands[0]][at], shape)
        elif isinstance(op, ConcatOp) and all(part in places for part in op.inputs):
            places[op.result] = np.concatenate([places[part] for part in op.inputs], op.dim.value.data)
        elif (isinstance(op, ExtractSliceOp | InsertSliceOp) and not (op.offsets or op.sizes or op.strides)
              and all(tensor in places for tensor in op.operands)):
            cut = tuple(slice(at, at + (n - 1) * step + 1, step) for at, n, step in zip(
                *(p.get_values() for p in (op.static_offsets, op.static_sizes, op.static_strides)), strict=True))
            if isinstance(op, ExtractSliceOp):
                places[op.result] = places[op.source][cut].reshape(op.result.type.get_shape())
            else:
                # A chain of inserts goes on in one array, since nothing else reads the joins between them.
                alone = isinstance(op.dest.owner, InsertSliceOp) and op.dest.has_one_use()
                places[op.result] = whole = places.pop(op.dest) if alone else places[op.dest].copy()
                whole[cut] = places[op.source].reshape(whole[cut].shape)
    return places


def _repeats(op):
    """Say whether each element of the result of OP is an element of its first operand."""
    whole, body = AffineMap.identity(len(op.iterator_types)), op.body.block
    return op.indexing_maps.data[-1].data == whole and list(body.last_op.operands) == [body.args[0]]


def _row_steps(places, size):
    live = int(np.count_nonzero(places[:, 0] >= 0))
    if not live or (places[live:] != -1).any():
        return None
    (argument, first), columns = divmod(int(places[0, 0]), 1 << _ARGUMENT), places.shape[1]
    step = int(places[1, 0] - places[0, 0]) if live > 1 else columns
    if (step and step < columns or int(places[live - 1, -1]) >> _ARGUMENT != argument
            or (places[:live] != places[0, 0] + step * np.arange(live)[:, None] + np.arange(columns)).any()):
        return None
    return argument, first * size, step * size, live


def _is_zero(value):
    # A negative zero is another word.
    return value.value.data == 0 and not str(value.value.data).startswith("-")


def static_host_ir(ir):
    """Bufferize a synchronous host phase for the allocator-free RV64 leaf ABI."""
    pipeline = tensor_to_llvm(bare_pointers=True).split(",buffer-deallocation-pipeline,", 1)[0]
    # The common LLVM lowering expands the resulting BF16 casts.
    pipeline += ",func.func(arith-emulate-unsupported-floats{source-types=bf16 target-type=f32}))"
    path = ir.with_name("host.buffers.mlir")
    run([llvm_tool("mlir-opt"), ir, f"--pass-pipeline={pipeline}", "--mlir-print-op-generic", "-o", path],
        timeout=120, log=ir.with_name("bufferize.log"))
    # Keep upstream dense initializers byte-for-byte. xDSL's dense BF16 parser
    # reads a hex infinity splat as an integer magnitude.
    lines = path.read_text().splitlines()
    globals_ = [line for line in lines if line.startswith('  "memref.global"()')]
    mod = parse_module("\n".join(line for line in lines if line not in globals_), dialects=(MemRef,))
    function, = (op for op in mod.body.block.ops if isinstance(op, FuncOp) and op.body.blocks)
    list_pointers(function)
    temporary_bytes = place_host_temporaries(function)
    for op in list(mod.walk()):
        if isinstance(op, CopyOp):
            Rewriter.replace_op(op, LinalgCopyOp([op.source], [op.destination], res=[]))
        elif isinstance(op, (ExtFOp, TruncFOp)) and {op.input.type, op.result.type} == {bf16, f32}:
            # The emulation marks its casts contract, so a later fold would skip the BF16 rounding between two operations.
            if flags := op.properties.get("fastmath"):
                op.properties["fastmath"] = FastMathFlagsAttr([f for f in flags.data if f != FastMathFlag.ALLOW_CONTRACT])
    header, body = module_to_text(mod).split("\n", 1)
    path.write_text("\n".join([header, *globals_, body]))
    return path, temporary_bytes


def compile_region(directory, entry, reads, writes, operations, profile):
    """Use Merlin to outline, lower, and assemble one Atlas host region."""
    directory.mkdir(parents=True)
    source = directory / "source.mlir"
    text = outline_host(reads, writes, operations)
    source.write_text(text)
    return compile_static_host(source, directory, profile)


def compile_static_host(source, directory, profile, timeout=120):
    params = signature(source.read_text())
    profile = replace(profile, object_flags=(*profile.object_flags, "-stack-size-section"))
    buffered, temporary_bytes = static_host_ir(source)
    artifact = compile_host(buffered, directory, 2 + bool(temporary_bytes), timeout, profile=profile, abi=POINTER_LIST_ABI)
    return artifact, params, temporary_bytes
