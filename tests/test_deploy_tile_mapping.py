import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas_mlir.deploy import Refusal
from atlas_mlir.deploy_authored import AuthoredStages, _check_contraction_units, tile_mapping


def export(policy):
    return SimpleNamespace(metadata={"policy": policy})


@pytest.mark.parametrize("mxu, mapping", [("sa", "mxu0_matmul"), ("ipt", "mxu1_matmul")])
def test_the_exported_arithmetic_selects_its_mxu(mxu, mapping):
    assert tile_mapping(export({"accumulate": {"mxu": mxu}})) == mapping


@pytest.mark.parametrize("policy", [None, {}, {"accumulate": None}, {"accumulate": []}, {"accumulate": {}},
                                    {"accumulate": {"mxu": []}}, {"accumulate": {"mxu": "fp32"}}])
def test_an_arithmetic_no_mxu_implements_is_refused(policy):
    with pytest.raises(Refusal, match="accumulate.mxu"):
        tile_mapping(export(policy))


@pytest.mark.skipif(not os.environ.get("MERLIN_OOT_DESIGN"), reason="selected Atlas design required")
def test_an_mxu0_image_registers_its_tile_once_per_design():
    from atlas_mlir_native.mxu1_capture import register_tile
    from merlin.contracts import load_design

    path = Path(os.environ["MERLIN_OOT_DESIGN"])
    assert register_tile(load_design(path), "mxu0_matmul") == register_tile(load_design(path), "mxu0_matmul")


@pytest.mark.parametrize("mxu, wrong", [("sa", "mxu1"), ("ipt", "mxu0")])
@pytest.mark.parametrize("family", [None, "qk_scale", "qlinear"])
@pytest.mark.parametrize("missing", [False, True])
def test_deploy_refuses_missing_or_mismatched_contraction_unit(tmp_path, mxu, wrong, missing, family):
    path = tmp_path / "compiled/application/deployment.json"
    path.parent.mkdir(parents=True)
    call = {"placement": "accelerator"}
    if family:
        call["family"] = family
    if not missing:
        call["unit"] = wrong
    path.write_text(json.dumps({"calls": [call]}))
    context = {"out": tmp_path, "authored_export": export({"accumulate": {"mxu": mxu}})}
    with pytest.raises(Refusal, match="published contraction"):
        AuthoredStages.reference(None, context)


def test_deploy_distinguishes_zero_launch_views_from_contractions():
    view = dict(placement="accelerator", launches_per_invocation=0, source_buffer="arg9", elided_sites=["unsqueeze"])
    fused = dict(placement="accelerator", family="qk_scale", unit="mxu1", launches_per_invocation=2)
    _check_contraction_units([view, fused], "mxu1")
    for call in (dict(view, launches_per_invocation=1), dict(fused, unit=None)):
        with pytest.raises(Refusal, match="published contraction"):
            _check_contraction_units([call], "mxu1")
