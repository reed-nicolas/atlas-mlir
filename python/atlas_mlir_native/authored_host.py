"""Lower the host regions of an Atlas application."""

from dataclasses import replace

import numpy as np
from m2m.ir.text import module_to_text, parse_module
from merlin.compiler.frontend import ir
from merlin.infra.mlir import tensor_to_llvm
from merlin.infra.processes import run
from merlin.runtime.abi import POINTER_LIST_ABI, signature
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_phase import compile_host, list_pointers, outline_host, place_host_temporaries
from xdsl.dialects.arith import ConstantOp, ExtFOp, FastMathFlag, FastMathFlagsAttr, TruncFOp
from xdsl.dialects.builtin import bf16, f32
from xdsl.dialects.func import FuncOp
from xdsl.dialects.linalg.ops import CopyOp as LinalgCopyOp
from xdsl.dialects.memref import CopyOp, MemRef
from xdsl.dialects.tensor import CollapseShapeOp, ExpandShapeOp, ExtractSliceOp, InsertSliceOp, SplatOp
from xdsl.ir import Block
from xdsl.rewriter import Rewriter


def without_zero_rows(text, launched, dropped=()):
    """Return a host region TEXT whose LAUNCHED results end with their last live row, and the live rows of each result.

    The text has no result whose number is in DROPPED.
    A tile of a padded tensor is an insert of its live rows into zeros. Only a launch reads a LAUNCHED result, and it can
    clear the other rows in the port itself.
    """
    module = ir.parse(text)
    function = ir.entry_function(module)
    returned, rows = function.body.block.last_op, []
    for index, value in enumerate(returned.arguments):
        shape, op = value.type.get_shape(), value.owner
        rows.append(shape[0] if shape else 1)
        if index not in launched or len(shape) != 2 or not isinstance(op, InsertSliceOp):
            continue
        zeros = op.dest.owner
        while isinstance(zeros, ExtractSliceOp):
            zeros = zeros.source.owner
        live = op.source.type.get_shape()
        if (isinstance(zeros, SplatOp) and isinstance(zeros.input.owner, ConstantOp) and _is_zero(zeros.input.owner.value)
                and not (op.offsets or op.sizes or op.strides) and len(live) == 2 and live[1] == shape[1]
                and live == op.static_sizes.get_values() and set(op.static_offsets.get_values()) == {0}):
            returned.operands[index] = op.source
            rows[-1] = live[0]
    returned.operands = [value for index, value in enumerate(returned.arguments) if index not in dropped]
    function.update_function_type()
    return module_to_text(module), rows


def source_rows(text, launched):
    """Return (argument, first byte, bytes from row to row, live rows) for each LAUNCHED result that is a cut of an argument.

    The rows of such a tile stand in the argument whole, and the rows after the live ones are zero. Any other result is None.
    """
    block = ir.entry_function(ir.parse(text)).body.block
    found = []
    for index, value in enumerate(block.last_op.arguments):
        places = _places(value) if index in launched and len(value.type.get_shape()) == 2 else None
        found.append(None if places is None else _row_steps(*places, value.type.element_type.size))
    return found


def _places(value):
    """Return the argument and the element of it that each element of VALUE is, or -1 for a zero, if a cut makes VALUE."""
    op, shape = value.owner, value.type.get_shape()
    if isinstance(op, Block):
        return value.index, np.arange(np.prod(shape, dtype=np.int64)).reshape(shape)
    if isinstance(op, SplatOp) and isinstance(op.input.owner, ConstantOp) and _is_zero(op.input.owner.value):
        return None, np.full(shape, -1)
    if isinstance(op, CollapseShapeOp | ExpandShapeOp):
        found = _places(op.src)
        return found and (found[0], found[1].reshape(shape))
    if not isinstance(op, ExtractSliceOp | InsertSliceOp) or op.offsets or op.sizes or op.strides:
        return None
    cut = tuple(slice(at, at + (n - 1) * step + 1, step) for at, n, step in zip(
        *(p.get_values() for p in (op.static_offsets, op.static_sizes, op.static_strides)), strict=True))
    found = _places(op.source)
    if isinstance(op, ExtractSliceOp):
        return found and (found[0], found[1][cut].reshape(shape))
    into = found and _places(op.dest)
    if not into or into[0] is not None:  # Only zeros can stand beside the cut.
        return None
    whole = into[1].copy()
    whole[cut] = found[1].reshape(whole[cut].shape)
    return found[0], whole


def _row_steps(argument, places, size):
    live = int(np.count_nonzero(places[:, 0] >= 0))
    if argument is None or not live or (places[live:] != -1).any():
        return None
    first, columns = int(places[0, 0]), places.shape[1]
    step = int(places[1, 0]) - first if live > 1 else columns
    if step < columns or (places[:live] != first + step * np.arange(live)[:, None] + np.arange(columns)).any():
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
