"""Lower the host regions of an Atlas application."""

from dataclasses import replace

from m2m.ir.text import module_to_text, parse_module
from merlin.infra.mlir import tensor_to_llvm
from merlin.infra.processes import run
from merlin.runtime.abi import signature
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_phase import compile_host, outline_host, place_host_temporaries
from xdsl.dialects.func import FuncOp
from xdsl.dialects.arith import ConstantOp
from xdsl.dialects.builtin import FloatAttr, f32
from xdsl.dialects.math import Exp2Op, PowFOp
from xdsl.dialects.linalg.ops import CopyOp as LinalgCopyOp
from xdsl.dialects.memref import CopyOp, MemRef
from xdsl.dialects.tensor import EmptyOp
from xdsl.rewriter import Rewriter

from .source_ops import Atlas, MeanOp


def static_host_ir(ir):
    """Bufferize a synchronous host phase for the allocator-free RV64 leaf ABI."""
    pipeline = tensor_to_llvm(bare_pointers=True).split(",buffer-deallocation-pipeline,", 1)[0]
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
    temporary_bytes = place_host_temporaries(function)
    for op in list(mod.walk()):
        if isinstance(op, Exp2Op) and op.result.type == f32:
            # The qualified supplier has correctly rounded powf: 2**x has
            # exactly the exp2 result, including underflow and special values.
            two = ConstantOp(FloatAttr(2.0, f32))
            Rewriter.replace_op(op, [two, PowFOp(two, op.operands[0])])
        if isinstance(op, CopyOp):
            Rewriter.replace_op(op, LinalgCopyOp([op.source], [op.destination], res=[]))
    header, body = module_to_text(mod).split("\n", 1)
    path.write_text("\n".join([header, *globals_, body]))
    return path, temporary_bytes


def _outline_host(reads, writes, operations):
    text = outline_host(reads, writes, operations)
    if not any(isinstance(op, MeanOp) for op in operations):
        return text
    from .authored_capture import _mean_body

    module = parse_module(text, dialects=(Atlas,))
    for mean in [op for op in module.walk() if isinstance(op, MeanOp)]:
        mean.verify()
        dest = mean.dest.owner
        width = mean.input.type.get_shape()[-1]
        body, result = _mean_body(mean.input, (mean.axis.value.data,), width, mean.result.type, mean.order.data)
        for op in body:
            for key in ("prov.aten", "prov.original_sites"):
                op.attributes[key] = mean.attributes[key]
        Rewriter.replace_op(mean, body, [result])
        if isinstance(dest, EmptyOp) and not dest.results[0].uses:
            Rewriter.erase_op(dest)
    module.verify()
    return module_to_text(module)


def compile_region(directory, entry, reads, writes, operations, profile):
    """Use Merlin to outline, lower, and assemble one Atlas host region."""
    directory.mkdir(parents=True)
    source = directory / "source.mlir"
    text = _outline_host(reads, writes, operations)
    params = signature(text)
    source.write_text(text)
    profile = replace(profile, object_flags=(*profile.object_flags, "-stack-size-section"))
    buffered, temporary_bytes = static_host_ir(source)
    artifact = compile_host(buffered, directory, len(params) + bool(temporary_bytes), 120, profile=profile)
    return artifact, params, temporary_bytes
