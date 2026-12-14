"""Exercise the Merlin module quantizer and the native FP8 deployment boundary."""

import json
import os
from pathlib import Path

import pytest
import torch

from atlas_mlir.deploy_authored import AuthoredStages
from atlas_mlir_native.torchao_linear import export_linear, linear_config
from merlin.contracts import load_design
from merlin.oot.repository.torchao_adapter import build_quantizer, quantization_profile


SPEC = Path(os.environ.get("MERLIN_OOT_DESIGN", Path(__file__).resolve().parents[2] / "merlin/examples/designs/atlas/spec"))
MAPPING = "mxu1_matmul"


def inputs():
    torch.manual_seed(17)
    model = torch.nn.Sequential(torch.nn.Linear(32, 64)).bfloat16().eval()
    with torch.no_grad():
        model[0].weight[32:].mul_(4)
    return model, [(torch.randn(32, 32, dtype=torch.bfloat16),) for _ in range(2)]


def test_frozen_linear(tmp_path):
    model, samples = inputs()
    weight = model[0].weight.detach().clone()
    out = tmp_path / "input"
    export_linear(model, samples, SPEC, out)
    from algos.granularity import panel_scale_exp
    from reference.ref_numerics import e4m3_vpack

    saved = torch.export.load(out / "fx/model.pt2")
    assert list(dict(saved.named_parameters())) == ["0.bias"]
    buffers = dict(saved.named_buffers())
    ws = panel_scale_exp(weight, 32, "ref")
    assert ws.unique().numel() == 2
    assert torch.equal(buffers["0.weight_scale_exp"], ws)
    assert torch.equal(buffers["0.weight_codes"], e4m3_vpack(weight, ws))
    stages = AuthoredStages()
    args = stages.admit(out, tmp_path)
    stages.build(args)
    program = json.loads((tmp_path / "compiled/mixed/program.json").read_text())
    quantize, linear = program["instructions"]
    assert [quantize["op"], linear["op"]] == ["atlas.quantize_act", "atlas.qlinear"]
    assert quantize["target"] == linear["target"] == "device"
    assert len(quantize["writes"]) == 2 and quantize["writes"] == linear["reads"][:2]


def test_policy_and_scale_guards():
    model, samples = inputs()
    design = load_design(SPEC)
    profile = quantization_profile(SPEC, MAPPING, design_sha256=design.sha256)
    assert profile["policy"] == design.reduction_policy(MAPPING)
    with pytest.raises(ValueError, match="calibration"):
        build_quantizer(SPEC, MAPPING, design_sha256=design.sha256, model=model,
                        calibration_inputs=samples, exponents=(-2.5, [1] * 64))
    with torch.no_grad():
        model[0].weight.fill_(2. ** -65)
    with pytest.raises(ValueError, match="exponent"):
        linear_config(design, MAPPING, model, [(torch.full_like(samples[0][0], 2. ** -65),)])
    with pytest.raises(ValueError, match="finite"):
        linear_config(design, MAPPING, model, [(torch.full_like(samples[0][0], float("nan")),)])
    design.software["mappings"][MAPPING]["transpose_weights"] = False
    with pytest.raises(ValueError, match="incompatible"):
        linear_config(design, MAPPING, model, samples)
