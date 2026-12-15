"""Select a private rotation and check the actual image on every BF16 word."""

from hashlib import sha256
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from m2m.api import _convert_exported_program
from m2m.ir.text import module_to_text
from merlin.contracts import load_design

from atlas_mlir.toolchain import bin_dir
from atlas_mlir_native.authored_capture import _affine_view_sites, _concat_sites, _live_export_nodes
from atlas_mlir_native.authored_images import ImageSelection
from atlas_mlir_native.families import source_family
from atlas_mlir_native.mixed_authored import AuthoredSource
from atlas_mlir_native.model_import import decompositions
from atlas_mlir_native.reference_eval.device import penguin


def bind(tmp_path, case="", *, selection=None, rows=3, half=32):
    class Rotate(torch.nn.Module):
        def forward(self, x, y):
            if case == "axis":
                return torch.cat((-x[rows // 2:], x[:rows // 2]), 0)
            low = x[..., :half]
            high = (y if case == "other" else x)[..., half:]
            neg = -high
            if case == "swap":
                return torch.cat((-low, high), -1)
            out = torch.cat((low, neg) if case == "reverse" else (neg, low), -1)
            return out, {"low": low, "high": high, "neg": neg}.get(case, x)

    if case == "axis":
        rows = 64
    dtype = torch.float32 if case == "fp32" else torch.bfloat16
    args = tuple(torch.zeros((rows, 2 * half), dtype=dtype) for _ in range(2))
    saved = torch.export.export(Rotate(), args)
    nodes = _live_export_nodes(saved)
    concats = _concat_sites(nodes)
    views = _affine_view_sites(nodes, concats)
    sites = {name for site, row in concats.items() for name in (site, *row["operands"])}
    sites.update(row["operand"] for row in views.values())
    if case in ("binding", "neg_input", "geometry"):
        claim, = concats.values()
        edge = claim["negated_slice"]
        if case == "binding":
            edge["operand"] = "y"
        elif case == "neg_input":
            edge["site"] = claim["operands"][1]
        else:
            edge["geometry"] = [1, 0, half, 1]
        sites.add("y")
    sites.update(row["negated_slice"]["site"] for row in concats.values() if "negated_slice" in row)
    imported = _convert_exported_program(saved, args, conv_lowering=None, decompositions=decompositions(),
                                         source_results=tuple((s, 0) for s in sorted(sites)))
    path = tmp_path / "program.mlir"
    text = module_to_text(imported.module)
    if case == "fastmath":
        text = text.replace("#arith.fastmath<none>", "#arith.fastmath<fast>")
    path.write_text(text)
    receipt = {"atlas": dict(calls=[], concat_sites=concats, affine_view_sites=views)}
    if selection is None:
        def allows(phase, *args, **kwargs):
            return case != "refuse" or phase.__name__ != "_layout_phase" or "source_families" not in args[0][1]

        selection = SimpleNamespace(onchip=False, optional={}, excluded=set(), allows=allows,
                                    design=SimpleNamespace(name="test", sha256="0" * 64))
    return AuthoredSource(path, arguments=(), values=(), receipt=receipt, image_selection=selection)


@pytest.mark.parametrize("half", [16, 32, 48])
def test_single_exit(tmp_path, half):
    source = bind(tmp_path, half=half)
    command, = source.commands
    assert command["target"] == "device" and command["reads"] == ["arg0"]
    ((_, claim, segments), parts), = source.layouts.values()
    assert parts == 1 and claim["concat_axis"] == 1
    assert set(claim["source_families"].values()) == {"materialize_slice", "neg"}
    assert [s["source_offset"] for s in segments] == [half * 2, 0]


@pytest.mark.parametrize("case", [
    "binding", "neg_input", "geometry", "reverse", "swap", "low", "high", "neg", "other", "unaligned", "refuse", "axis", "fp32", "fastmath",
])
def test_no_cover(tmp_path, case):
    source = bind(tmp_path, case, half=17 if case == "unaligned" else 32)
    assert len(source.commands) > 1
    assert all("source_families" not in match[1] for match, _ in source.layouts.values())


def test_window_policy_controls_selection(tmp_path, monkeypatch):
    from merlin.compiler.placement import automatic

    apply = automatic.apply_patterns

    def disable(block, design, regions, fusion, **kwargs):
        assert "window" in fusion["prefer"] and len(regions) == 1
        return apply(block, design, regions, {}, **kwargs)

    monkeypatch.setattr(automatic, "apply_patterns", disable)
    assert [row["op"] for row in bind(tmp_path).commands if row["target"] == "device"] == [
        "aten.slice.Tensor", "aten.neg.default", "aten.cat.default"]


def test_rotation_words(tmp_path):
    selection = ImageSelection(load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir())
    source = bind(tmp_path, selection=selection, rows=2048)
    assert len(source.commands) == 1, selection._refusals
    (_, image, (inputs, output), _, _), = selection.candidates.values()
    port, = inputs
    words = np.arange(65536, dtype="<u2").reshape(-1, 32)
    raw = np.concatenate((words[::-1], words), axis=1).tobytes()
    assert port["bytes"] == output["bytes"] == len(raw)
    model, _ = penguin()
    run = model.run_program(image, scratch=tmp_path, interlocked=True,
                            dram=[(port["address"], raw)], dump_dram=[(output["address"], len(raw))])
    assert run.halted and not run.error
    actual = np.frombuffer(run.dram[0], dtype="<u2").reshape(-1, 64)
    assert sha256(actual[:, :32].tobytes()).hexdigest() == source_family("aten.neg.default").arithmetic_sha256
    np.testing.assert_array_equal(actual[:, 32:], words[::-1])


def test_wrong_subtraction_keeps_standalone_calls(tmp_path, monkeypatch):
    from atlas_mlir_native import layout_transport

    emit = layout_transport.virtual_transfers

    def wrong(*args, **kwargs):
        return emit(*args, **kwargs).replace('kind = "sub"', 'kind = "add"')

    monkeypatch.setattr(layout_transport, "virtual_transfers", wrong)
    selection = ImageSelection(load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir())
    source = bind(tmp_path, selection=selection, rows=2048)
    assert any("digest mismatch" in reason for reason in selection._refusals.values())
    assert [row["op"] for row in source.commands if row["target"] == "device"] == [
        "aten.slice.Tensor", "aten.neg.default", "aten.cat.default"]
