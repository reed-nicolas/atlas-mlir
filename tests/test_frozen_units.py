"""Check export authority through authored placement and compiled, restored hardware words."""
from functools import partial
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file

from atlas_mlir.exactness import goldens
from atlas_mlir.torchao import activate
from atlas_mlir_native.export_capture import capture
from atlas_mlir_native.export_loader import load_export
from merlin.contracts import load_design
from merlin.oot.grading.probe import compile as compile_oot
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository import hooks
from merlin.verification.numerical import load_program
from test_mixed_matrix_image import ROOT, check_pair


def _export(path, *, width=32, allowed=None, sites=None):
    activate()
    from exporter import quant_export
    from scripts.tile_flow.export_module import export_module

    def build():
        if width == 64:
            return torch.nn.Sequential(torch.nn.Linear(64, 32, bias=False)).bfloat16()
        return torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.ReLU(),
                                   torch.nn.Linear(32, 32), torch.nn.ReLU()).bfloat16()

    cases = [(torch.randn(32, width, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)),)
             for seed in (41, 42)]
    # Use the exporter's actual permission arguments, which export_module does not expose.
    export = partial(quant_export.export, allowed_mxu=allowed, site_allowed_mxu=sites)
    with torch.random.fork_rng(devices=[]), patch.object(quant_export, "export", export):
        torch.manual_seed(17)
        assert export_module(build, cases, cases, algo="atlas_v1_awq_tile_static", out_dir=path)["ok"]
    return load_export(path)


def _place(source, out, expected, *, selected=None, fixture=0):
    design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
    bundle = capture(ROOT, design, source.root, out, selected=selected, fixture=fixture)
    seal = json.loads((out / "goldens/seal.json").read_text())
    assert seal["units"] == expected
    record = json.loads((out / "source.json").read_text())
    assert {b["site"]: b["unit"] for b in record["bindings"].values()} == expected
    lowered = out / "lowered"
    report = hooks.lower(ROOT, bundle, [design], lowered, check_level="final", elements=frozenset({"bf16", "f8E4M3FN"}))
    assert report["ok"] and report["quantization"]["admitted"] and report["programs"]["forward"]["check"]
    interface = lowered / "forward/interface.mlir"
    placed = PlacedProgram(interface.read_text(), design)
    mappings = [d.mapping for d in placed.dispatches if d.is_tile]
    assert mappings == [unit + "_matmul" for site, unit in expected.items()
                        for _ in range(source.metadata["policy"]["sites"][site]["weight"]["codes_shape"][1] // 32)]
    compiled = out / "compiled"
    compile_oot(ROOT, interface, compiled, context=interface.with_name("context.json"))
    data = load_program(bundle, "forward", io_only=True)
    arguments = tuple(v.tobytes() for v in data.arguments)
    live = [a["index"] for a in json.loads((bundle / "bundle.json").read_text())["programs"][0]["arguments"]
            if a["kind"] == "input"]
    case = source.fixtures[fixture]
    x = torch.frombuffer(bytearray(case.inputs[0].read_bytes()), dtype=torch.bfloat16).reshape(case.inputs[0].shape)
    assert [arguments[i] for i in live] == [p.contiguous().view(torch.uint8).numpy().tobytes() for p in x.split(32, 1)]
    tensor = load_file(out / "goldens/goldens.safetensors")[case.outputs[0].name]
    golden = tensor.view(torch.uint8).numpy().tobytes()
    graph = torch.export.load(source.graph_path).module()
    hw = goldens.hardware()
    units = goldens.select_units(hw, graph, source.metadata["fx_policy"], expected)

    def replay(changed):
        value = x.clone()
        value[:, :32] = torch.frombuffer(bytearray(changed), dtype=torch.bfloat16).reshape(32, 32)
        result = goldens.replay(hw, graph, units).run(value)
        return (result.contiguous().view(torch.uint8).numpy().tobytes(),)

    runner = Path(os.environ["MERLIN_PENGUIN_PERFMODEL"]).resolve()
    image, _, _, grade = check_pair(out, interface, compiled, design, runner, arguments, (golden,), replay, 0, live=live[0])
    if len(live) > 1 and set(expected.values()) == {"mxu0"}:
        wrong = goldens.replay(hw, graph).run(x).contiguous().view(torch.uint8).numpy().tobytes()
        assert wrong != golden
        assert not grade("wrong-unit", arguments, (wrong,))["passed"]
    return golden, image.record["device_image"]["instruction_counts"]


def test_site_permissions_reach_placed_tiles(tmp_path):
    both = ["mxu0", "mxu1"]
    mixed = {"0": "mxu0", "2": "mxu1"}
    source = _export(tmp_path / "mixed", allowed=both, sites={k: [v] for k, v in mixed.items()})
    _place(source, tmp_path / "placed", mixed)
    with pytest.raises(ValueError, match="2: mxu0 is not authorized"):
        _place(source, tmp_path / "reassigned", mixed, selected={"2": "mxu0"})
    choice = _export(tmp_path / "choice", allowed=both)
    with pytest.raises(ValueError, match="select one"):
        _place(choice, tmp_path / "ambiguous", mixed)
    outputs = []
    for unit in both:
        units = dict.fromkeys(mixed, unit)
        golden, _ = _place(choice, tmp_path / unit, units, selected=units)
        outputs.append(golden)
    assert outputs[0] != outputs[1]
    default = _export(tmp_path / "default")
    narrower = _export(tmp_path / "narrower", allowed=both, sites=dict.fromkeys(mixed, ["mxu0"]))
    assert _place(default, tmp_path / "implicit", dict.fromkeys(mixed, "mxu1"))[0] == outputs[1]
    assert _place(narrower, tmp_path / "site", dict.fromkeys(mixed, "mxu0"))[0] == outputs[0]


def test_seed_and_restore_match_the_selected_hardware_golden(tmp_path):
    source = _export(tmp_path / "seed", width=64, allowed=["mxu0"])
    for case in source.fixtures:
        _, counts = _place(source, tmp_path / str(case.index), {"0": "mxu0"}, fixture=case.index)
        assert counts["VMATMUL_MXU0"] == counts["VMATMUL_ACC_MXU0"] == counts["VMUL_BF16"] == 1
        assert counts["VMATPOP_BF16_MXU0"] == counts["VFP8PACK"] == 2
    with pytest.raises(ValueError, match="0: mxu1 is not authorized"):
        _place(source, tmp_path / "illegal", {"0": "mxu0"}, selected={"0": "mxu1"})
    (source.export_dir / "policy.json").unlink()
    with pytest.raises(ValueError, match="missing inventory member"):
        load_export(source.root)
