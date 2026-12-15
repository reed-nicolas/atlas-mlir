from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atlas_mlir_native.authored_constants import fold_constants, fold_math, prove_constants
from atlas_mlir_native.export_loader import TensorRecord
from atlas_mlir_native.reference_eval.constant_rows import authenticate_constant_rows, math_observer
from atlas_mlir_native.reference_eval.evaluator import EvaluationError, evaluate
from atlas_mlir_native.reference_eval.export_io import export_sources


class Tables(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("freq", torch.tensor([1., -0., .125, .875]))

    def forward(self, live):
        indices = (torch.arange(8) + 0).unsqueeze(0).unsqueeze(2)
        angles = indices.to(torch.float32) * self.freq.to("cpu", torch.float32)
        both = torch.cat([angles, angles], -1)
        c = (both.cos() * 1.0).bfloat16()
        s = (both.sin() * 1.0).bfloat16()
        rate = (torch.arange(8) * -0.07252236513367073).exp()
        return c, s, (rate * live).sin()


def test_closed_math_matches_serialized_source_and_detects_drift(tmp_path):
    from merlin.runtime.host_math_supplier import ROOT
    from m2m.api import _convert_exported_program

    live = torch.tensor([2.])
    saved = torch.export.export(Tables(), (live,))
    archive = tmp_path / "model.pt2"
    torch.export.save(saved, archive)
    path = tmp_path / "live.raw"
    path.write_bytes(live.numpy().tobytes())
    fixture = TensorRecord("live", "F32", (1,), path, 0, 4)
    nodes, constants, inputs = export_sources(SimpleNamespace(
        graph_path=archive, fixtures=[SimpleNamespace(inputs=[fixture])], verify_unchanged=lambda: None))
    saved = torch.export.load(archive)
    math = fold_math(saved, tmp_path)
    integer = fold_constants(saved, (), prove_constants(saved.graph))
    saved.validate()
    assert math["functions"] == ["cosf", "expf", "sinf"]
    assert set(math["inputs"]) == {"b_freq"}
    assert [r["dtype"] for r in math["rows"].values() if "binding" in r] == ["f32", "bf16", "f32", "bf16", "f32"]
    assert [str(n.target) for n in saved.graph.nodes if n.op == "call_function"
            and "metadata" not in str(n.target)] == ["aten.mul.Tensor", "aten.sin.default"]
    config = dict(binding_path=ROOT / "__init__.py", build_dir=tmp_path / "host-math/x86")
    atlas = dict(folded_math=math, folded_constants=integer)
    authenticate_constant_rows(nodes, integer)

    def replay():
        return evaluate(nodes, constants, inputs, dict(host_math=config),
                        observer=math_observer(nodes, atlas, config))

    result = replay()
    original = constants["freq"]
    changed = original.raw.copy()
    changed[0] ^= 1
    constants["freq"] = type(original)(changed, "f32")
    with pytest.raises(EvaluationError, match="folded math bytes differ"):
        replay()
    constants["freq"] = original
    compiled = _convert_exported_program(saved, (live,), conv_lowering=None, decompositions=None)
    bindings = {arg.target: arg.value for arg in compiled.arguments}
    for site, row in math["rows"].items():
        if "binding" in row:
            tensor = bindings[row["binding"]]
            assert tensor.view(torch.uint8).numpy().tobytes() == result.values["value:" + site].raw.tobytes()
    from atlas_mlir_native.mixed_authored import AuthoredSource
    from xdsl.dialects.builtin import TensorType, f32

    bad = bindings["_atlas_constant_exp"].numpy().copy()
    claim = SimpleNamespace(folded_constants={"exp": math["rows"]["exp"]}, constants={"arg0": bad},
                            slots={"arg0": SimpleNamespace(type=TensorType(f32, bad.shape))})
    source = [SimpleNamespace(target="_atlas_constant_exp")]
    AuthoredSource._check_constant_bindings(claim, source)
    bad.view("u1")[0] ^= 1
    with pytest.raises(ValueError, match="imported constant differs"):
        AuthoredSource._check_constant_bindings(claim, source)
    assert np.signbit(result.values["value:sin"].raw.view("f4")[0, 0, 1])
    for row in [*math["inputs"].values(), *math["rows"].values()]:
        expected = row["sha256"]
        row["sha256"] = "0" * 64
        with pytest.raises(EvaluationError, match="folded math bytes differ"):
            replay()
        row["sha256"] = expected
    for key in math["supplier"]:
        bad = deepcopy(atlas)
        bad["folded_math"]["supplier"][key] = "changed"
        with pytest.raises(ValueError, match="supplier differs"):
            math_observer(nodes, bad, config)
    math["rows"]["exp"]["operands"] = ["live"]
    with pytest.raises(ValueError, match="ancestry differs"):
        replay()


def test_mutable_and_live_operands_do_not_fold(tmp_path):
    class Writes(Tables):
        def forward(self, live):
            self.freq[1:].copy_(live)
            return self.freq.sin(), live.cos(), (torch.arange(3) * live).exp()

    saved = torch.export.export(Writes(), (torch.ones(3),))
    assert not fold_math(saved, tmp_path)
    assert not (tmp_path / "host-math").exists()


def test_dynamic_branch_keeps_stored_prefix_and_shared_users(tmp_path):
    class Dynamic(Tables):
        def forward(self, x):
            table = self.freq * 1.5
            return table, (table * x).sin()

    saved = torch.export.export(Dynamic(), (torch.ones(4),))
    before = str(saved.graph)
    assert not fold_math(saved, tmp_path)
    assert before == str(saved.graph)
    assert not (tmp_path / "host-math").exists()


def test_lifting_cast_tables_keeps_live_view_eligibility(tmp_path, monkeypatch):
    import json
    from atlas_mlir_native import authored_capture as capture
    from atlas_mlir_native.dense_alias import saved_sites

    class Readers(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("freq", torch.arange(32, dtype=torch.float32) / 32)

        def forward(self, x):
            phase = (torch.arange(64) + 0).unsqueeze(0).unsqueeze(2).float() * self.freq
            angles = torch.cat([phase, phase], -1)
            c = (angles.cos() * 1.0).bfloat16()
            s = (angles.sin() * 1.0).bfloat16()
            for _ in range(2):
                x = x * c.unsqueeze(1) + x * s.unsqueeze(1)
            return x, self.freq.exp().unsqueeze(0)

    args = (torch.ones(1, 2, 64, 64, dtype=torch.bfloat16),)
    saved = torch.export.export(Readers(), args)
    original = saved_sites(saved, capture._live_export_nodes(saved))
    assert len(original) == 1
    archive = tmp_path / "model.pt2"
    torch.export.save(saved, archive)
    for name in ("manifest.json", "policy.json"):
        (tmp_path / name).write_text("{}")
    source = SimpleNamespace(graph_path=archive, export_dir=tmp_path, inventory={}, verify_unchanged=lambda: None)
    monkeypatch.setattr(capture, "load_export", lambda _: source)
    monkeypatch.setattr(capture, "load_saved_program", lambda _: (saved, args))
    monkeypatch.setattr(capture, "atlas_fp8_adapter", lambda *a, **kw: (saved, {"atlas": {"calls": []}}))
    output = tmp_path / "capture"
    capture.capture_authored(source, output)
    atlas = json.loads((output / "source.json").read_text())["adapter"]["atlas"]
    assert atlas["folded_math"]["functions"] == ["cosf", "expf", "sinf"]
    assert atlas["dense_alias_sites"] == json.loads(json.dumps(original))
    for x in (args[0], -args[0]):
        assert torch.equal(saved.module()(x)[0], Readers()(x)[0])
