"""The family table is plain data and agrees with the typed ops and builders."""

from dataclasses import fields

from atlas_mlir_native import authored_application
import pytest
from m2m.ir.text import parse_module

from atlas_mlir_native.families import DEVICE_OPS, FAMILIES, VPU_SOURCES, family
from atlas_mlir_native.mixed_authored import TypedSource, vpu_row
from atlas_mlir_native.source_ops import PVMatmulOp, QConv2DOp, QKMatmulOp, QLinearOp, QuantizeActOp


def test_rows_hold_plain_data():
    for row in FAMILIES:
        for field in fields(row):
            assert isinstance(getattr(row, field.name), (str, int, tuple)), (row.name, field.name)


def test_rows_name_the_typed_ops():
    assert {row.op for row in FAMILIES if row.op} == {
        cls.name for cls in (QLinearOp, QConv2DOp, QKMatmulOp, PVMatmulOp, QuantizeActOp)}
    assert set(DEVICE_OPS) == {QLinearOp.name, QConv2DOp.name, QKMatmulOp.name, PVMatmulOp.name}
    assert TypedSource.device_operations == (*DEVICE_OPS, *VPU_SOURCES)
    assert family(QuantizeActOp.name).placement == "host"
    assert family("atlas.unknown") is None


def test_every_row_has_one_builder():
    host = {row.name for row in FAMILIES if row.op and row.placement == "host"}
    device = {row.name for row in FAMILIES if row.op and row.placement == "device"}
    assert set(authored_application._HOST_BUILDERS) == host
    assert set(authored_application._DEVICE_BUILDERS) == device


T = "tensor<2x3xbf16>"
MAP = "affine_map<(d0, d1) -> (d0, d1)>"
RELU = """      %c = "arith.constant"() <{value = 0.000000e+00 : bf16}> : () -> bf16
      %p = "arith.cmpf"(%a0, %c) <{predicate = 4 : i64, fastmath = #arith.fastmath<none>}> : (bf16, bf16) -> i1
      %r = "arith.select"(%p, %c, %a0) : (i1, bf16, bf16) -> bf16"""
ADD = """      %r = "arith.addf"(%a0, %a1) <{fastmath = #arith.fastmath<none>}> : (bf16, bf16) -> bf16"""


def module(body, aten, operands):
    """One function whose result is one tagged linalg.generic over OPERANDS (indices of its two arguments)."""
    ins = ", ".join(f"%{i}" for i in operands)
    types = ", ".join([T] * (len(operands) + 1))
    blocks = ", ".join([f"%a{i}: bf16" for i in range(len(operands))] + ["%out: bf16"])
    return f"""
"builtin.module"() ({{
  "func.func"() <{{function_type = ({T}, {T}) -> {T}, sym_name = "forward"}}> ({{
  ^bb0(%0: {T}, %1: {T}):
    %k = "arith.constant"() <{{value = 1.000000e+00 : bf16}}> : () -> bf16
    %2 = "tensor.splat"(%k) {{prov.original_sites = ["site"]}} : (bf16) -> {T}
    %e = "tensor.empty"() : () -> {T}
    %g = "linalg.generic"({ins}, %e) <{{indexing_maps = [{", ".join([MAP] * (len(operands) + 1))}], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: {len(operands)}, 1>}}> ({{
    ^bb0({blocks}):
{body}
      "linalg.yield"(%r) : (bf16) -> ()
    }}) {{prov.original_sites = ["site"], prov.aten = "{aten}"}} : ({types}) -> {T}
    "func.return"(%g) : ({T}) -> ()
  }}) : () -> ()
}}) : () -> ()
"""


@pytest.mark.parametrize("body, aten, operands, expected", [
    (RELU, "aten.relu.default", (0,), "relu"), (RELU, "aten.relu_.default", (0,), None),
    (RELU, "aten.add.Tensor", (0,), None), (ADD, "aten.add.Tensor", (0, 1), "add"),
    (ADD, "aten.add.Tensor", (0, 0), None), (ADD, "aten.add.Tensor", (0, 2), None),
    (ADD, "aten.mul.Tensor", (0, 1), None), (ADD.replace("addf", "mulf"), "aten.mul.Tensor", (0, 1), "mul")])
def test_vpu_row_matches_a_standalone_tagged_generic(body, aten, operands, expected):
    generic, = [op for op in parse_module(module(body, aten, operands)).walk() if op.name == "linalg.generic"]
    assert getattr(vpu_row(generic), "name", None) == expected
