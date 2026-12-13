import copy
import dataclasses
import os
from pathlib import Path

import pytest
import torch

from atlas_mlir_native import contracts
from atlas_mlir_native.contracts import PRODUCT, QUANTIZE, RELU, configuration, contract_tables, declare_contracts


@pytest.fixture
def design(monkeypatch):
    from m2m import contract_tile
    from merlin.contracts import load_design
    from merlin.oot import designs

    monkeypatch.setattr(contract_tile, "_bindings", {})
    monkeypatch.setattr(contracts, "_DECLARATIONS", {})
    return load_design(designs.root() / "atlas/spec")


@pytest.fixture
def declared(design):
    from m2m import contract_tile

    declare_contracts(design)
    return design, contract_tile.binding("atlas.quantize_act.default"), contract_tile.binding("atlas.qlinear.default")


def _empty(dtype, *shape):
    return torch.empty(shape, dtype=dtype, device="meta")


LINEAR = (_empty(torch.uint8, 32, 32), _empty(torch.int32), _empty(torch.uint8, 32, 32), _empty(torch.int32, 32, 1),
          _empty(torch.bfloat16, 32), "bfloat16", "atlas_e4m3")


def test_static_quantizer_binds_with_its_scale_code(declared):
    design, (kind, declare), _ = declared
    x = _empty(torch.bfloat16, 32, 32)
    bound = declare((x, "static", "tensor", "ref", -7, "uint8"), {})
    assert kind == "quantize" and bound.mapping == QUANTIZE and bound.design_sha256 == design.sha256
    assert bound.operands == (0,) and bound.configuration == {"scale_code": 120}
    assert bound.operand_types == ("tensor<32x32xbf16>",)
    assert bound.result_types == ("tensor<32x32xf8E4M3FN>", "tensor<1x1xui8>")


@pytest.mark.parametrize("args", [
    (_empty(torch.bfloat16, 32, 32), "dynamic", "tensor", "ref", None, "uint8"),
    (_empty(torch.bfloat16, 32, 32), "static", "token", "ref", -7, "uint8"),
    (_empty(torch.bfloat16, 32, 32), "static", "tensor", "ref", 128, "uint8"),
    (_empty(torch.bfloat16, 16, 32), "static", "tensor", "ref", -7, "uint8"),
    (_empty(torch.float32, 32, 32), "static", "tensor", "ref", -7, "uint8"),
    (_empty(torch.bfloat16, 32, 32), "static", "tensor", "floor", -7, "uint8"),
], ids=["dynamic", "per-token", "exponent-range", "partial-tile", "float32-source", "floor-rule"])
def test_a_quantizer_call_outside_the_declared_domain_stays_unbound(declared, args):
    _, (_, declare), _ = declared
    assert declare(args, {}) is None


def test_linear_binds_the_stored_row_exponents(declared):
    design, _, (kind, declare) = declared
    bound = declare(LINEAR, {})
    assert kind == "scaled_tile" and bound.mapping == PRODUCT and bound.operands == (0, 1, 2, 3, 4)
    assert bound.operand_types == ("tensor<32x32xf8E4M3FN>", "tensor<1x1xui8>", "tensor<32x32xf8E4M3FN>",
                                   "tensor<32x1xi32>", "tensor<32xbf16>")
    assert bound.result_types == ("tensor<32x32xbf16>",) and not bound.configuration
    assert declare((*LINEAR[:4], None, *LINEAR[5:]), {}).operands == (0, 1, 2, 3)


@pytest.mark.parametrize("index,value", [
    (5, "float32"),
    (6, "other_format"),
    (0, _empty(torch.uint8, 64, 32)),
    (2, _empty(torch.uint8, 64, 32)),
    (3, _empty(torch.int32)),
    (4, _empty(torch.float32, 32)),
    (4, _empty(torch.bfloat16, 64)),
], ids=["output-dtype", "weight-format", "multi-tile-activation", "multi-tile-weight", "per-tensor-weight-exponent",
        "bias-dtype", "bias-shape"])
def test_a_linear_call_outside_the_declared_domain_stays_unbound(declared, index, value):
    _, _, (_, declare) = declared
    assert declare((*LINEAR[:index], value, *LINEAR[index + 1:]), {}) is None


def test_relu_on_one_bf16_tile_binds_to_vrelu_and_other_calls_stay_unbound(declared):
    from m2m import contract_tile
    from merlin.verification.tile import evaluator

    design = declared[0]
    kind, declare = contract_tile.binding("aten.relu.default")
    bound = declare((_empty(torch.bfloat16, 32, 32),), {})
    assert kind == "map" and bound.mapping == RELU and bound.operands == (0,) and not bound.configuration
    assert bound.operand_types == bound.result_types == ("tensor<32x32xbf16>",)
    assert declare((_empty(torch.float32, 32, 32),), {}) is None
    assert declare((_empty(torch.bfloat16, 64, 32),), {}) is None
    tables = contract_tables(design)
    evaluator([design], tables)  # refuses words whose digest is not the declared table_sha256
    words = memoryview(tables[(design.name, RELU)]).cast("H")
    assert (words[0x3F80], words[0x8000], words[0xBF80], words[0x7FC0], words[0xFFC0]) == (0x3F80, 0, 0, 0x7FC0, 0)


def test_declaring_a_design_again_is_idempotent_and_another_design_is_refused(design):
    from m2m import contract_tile

    declare_contracts(design)
    first = contract_tile.binding("atlas.quantize_act.default")
    declare_contracts(copy.deepcopy(design))
    assert contract_tile.binding("atlas.quantize_act.default") == first
    numerics = copy.deepcopy(design.numerics)
    numerics["maps"]["fp8_quantize_static"]["policy"]["operand_scale"]["encode"] = "another rule"
    other = dataclasses.replace(design, numerics=numerics)
    assert other.sha256 != design.sha256
    with pytest.raises(ValueError, match="a different contract is already bound"):
        declare_contracts(other)


def test_two_declarations_and_two_captures_in_one_process(design, monkeypatch):
    root = Path(os.environ.get("ATLAS_TORCHAO_ROOT", "/nonexistent"))
    if not (root / "src/exporter/atlas_fx_ops.py").is_file():
        pytest.skip("atlas-torchao exporter sources are not available")
    monkeypatch.syspath_prepend(str(root / "src/exporter"))
    monkeypatch.syspath_prepend(str(root / "src"))
    import atlas_fx_ops  # noqa: F401
    from m2m.api import convert

    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("w", torch.diag(torch.full((32,), 0x38, dtype=torch.uint8)))
            self.register_buffer("w_exp", torch.zeros(32, 1, dtype=torch.int32))
            self.bias = torch.nn.Parameter(torch.zeros(32, dtype=torch.bfloat16))

        def forward(self, x):
            codes, exponent = torch.ops.atlas.quantize_act(x, "static", "tensor", "ref", -7, "uint8")
            return torch.ops.atlas.qlinear(codes, exponent, self.w, self.w_exp, self.bias, "bfloat16", "atlas_e4m3")

    x = torch.full((32, 32), 2.0 ** -7, dtype=torch.bfloat16)
    for _ in range(2):
        declare_contracts(design)
        graph = convert(torch.export.export(Linear(), (x,)), (x,))
        assert not graph.opaque_calls
        assert graph.mlir_text.count('"m2m_contract.quantize"') == graph.mlir_text.count('"m2m_contract.scaled_tile"') == 1


def test_authenticated_calls_configure_as_declared():
    literals = {"mode": "static", "reduce": "tensor", "rule": "ref", "code_dtype": "uint8", "static_exp": -7}
    assert configuration("atlas.quantize_act.default", literals) == {"scale_code": 120}
    assert configuration("atlas.quantize_act.default", {**literals, "mode": "dynamic"}) is None
    assert configuration("atlas.qlinear.default", {"out_dtype": "bfloat16", "weight_format": "atlas_e4m3"}) == {}
    assert configuration("atlas.qlinear.default", {"out_dtype": "bfloat16", "weight_format": "atlas_e4m3",
                                                   "bias": None}) == {}
    assert configuration("atlas.qlinear.default", {"out_dtype": "float32", "weight_format": "atlas_e4m3"}) is None


@pytest.mark.parametrize("width,exponent,contracts", [(32, (32, 1), 2), (32, (), 0), (64, (64, 1), 0)],
                         ids=["full-edge", "scalar-weight-exponent", "output-width-64"])
def test_a_partially_bound_edge_keeps_the_legacy_capture(design, monkeypatch, width, exponent, contracts):
    root = Path(os.environ.get("ATLAS_TORCHAO_ROOT", "/nonexistent"))
    if not (root / "src/exporter/atlas_fx_ops.py").is_file():
        pytest.skip("atlas-torchao exporter sources are not available")
    monkeypatch.syspath_prepend(str(root / "src/exporter"))
    monkeypatch.syspath_prepend(str(root / "src"))
    import atlas_fx_ops  # noqa: F401
    from m2m.api import convert
    from atlas_mlir_native.model_import import decompositions

    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("w", torch.diag(torch.full((32,), 0x38, dtype=torch.uint8)).repeat(width // 32, 1))
            self.register_buffer("w_exp", torch.zeros(exponent, dtype=torch.int32))
            self.bias = torch.nn.Parameter(torch.zeros(width, dtype=torch.bfloat16))

        def forward(self, x):
            codes, x_exp = torch.ops.atlas.quantize_act(x, "static", "tensor", "ref", -7, "uint8")
            return torch.ops.atlas.qlinear(codes, x_exp, self.w, self.w_exp, self.bias, "bfloat16", "atlas_e4m3")

    x = torch.full((32, 32), 2.0 ** -7, dtype=torch.bfloat16)
    program = torch.export.export(Linear(), (x,))
    declare_contracts(design, program.graph)
    graph = convert(program, (x,), decompositions=decompositions(None))
    assert not graph.opaque_calls and graph.mlir_text.count('"m2m_contract.') == contracts
