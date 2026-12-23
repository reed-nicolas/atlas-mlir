"""Lower the host regions of an Atlas application."""

from dataclasses import replace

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
from xdsl.dialects.tensor import ExtractSliceOp, InsertSliceOp, SplatOp
from xdsl.rewriter import Rewriter


def without_zero_rows(text, launched):
    """Return a host region TEXT whose LAUNCHED results end with their last live row, and the live rows of each result.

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
                and live == op.static_sizes.get_values() and set(op.static_offsets.get_values()) == {0}
                and set(op.static_strides.get_values()) == {1}):
            returned.operands[index] = op.source
            rows[-1] = live[0]
    function.update_function_type()
    return module_to_text(module), rows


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
    # A temporary takes the place of one that no later operation of the region reads.
    temporary_bytes = place_host_temporaries(function, reuse=True)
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
