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


RELU = """
"builtin.module"() ({
  "func.func"() <{function_type = (tensor<2x3xbf16>) -> tensor<2x3xbf16>, sym_name = "forward"}> ({
  ^bb0(%0: tensor<2x3xbf16>):
    %1 = "tensor.empty"() {prov.aten = "aten.relu.default"} : () -> tensor<2x3xbf16>
    %2 = "linalg.generic"(%0, %1) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%3: bf16, %4: bf16):
      %5 = "arith.constant"() <{value = 0.000000e+00 : bf16}> : () -> bf16
      %6 = "arith.cmpf"(%3, %5) <{predicate = 4 : i64, fastmath = #arith.fastmath<none>}> : (bf16, bf16) -> i1
      %7 = "arith.select"(%6, %5, %3) : (i1, bf16, bf16) -> bf16
      "linalg.yield"(%7) : (bf16) -> ()
    }) {prov.original_sites = ["relu"], prov.aten = "ATEN"} : (tensor<2x3xbf16>, tensor<2x3xbf16>) -> tensor<2x3xbf16>
    "func.return"(%2) : (tensor<2x3xbf16>) -> ()
  }) : () -> ()
}) : () -> ()
"""


@pytest.mark.parametrize("aten, expected", [("aten.relu.default", "relu"), ("aten.relu_.default", None),
                                            ("aten.add.Tensor", None)])
def test_vpu_row_matches_a_standalone_tagged_generic(aten, expected):
    module = parse_module(RELU.replace("ATEN", aten))
    generic, = [op for op in module.walk() if op.name == "linalg.generic"]
    assert getattr(vpu_row(generic), "name", None) == expected
