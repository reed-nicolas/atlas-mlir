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
from atlas_mlir_native.mixed_authored import AuthoredSource, vpu_match, vpu_operand_maps
from atlas_mlir_native.model_import import decompositions
from atlas_mlir_native.options import CodegenOptions, codegen_options
from atlas_mlir_native.reference_eval.device import penguin


def bind(tmp_path, case="", *, selection=None, rows=3, half=32):
    class Rotate(torch.nn.Module):
        def forward(self, x, y, *tables):
            if tables and case != "full_turned_first":
                plain = (y if case == "full_other" else x) * tables[0]
            if case == "axis":
                return torch.cat((-x[rows // 2:], x[:rows // 2]), 0)
            low = x[..., :half]
            high = (y if case == "other" else x)[..., half:]
            neg = -high
            if case in ("swap", "full_swap"):
                out = torch.cat((-low, high), -1)
            else:
                out = torch.cat((low, neg) if case == "reverse" else (neg, low), -1)
            if tables:
                turned = tables[1] * out if case == "full_reverse" else out * tables[1]
                if case == "full_turned_first":
                    plain = x * tables[0]
                total = turned + plain if case == "full_sum" else plain + turned
                return total, {"full_escape": plain, "full_concat": out}.get(case, total)
            return out, {"low": low, "high": high, "neg": neg}.get(case, x)

    if case == "axis":
        rows = 64
    dtype = torch.float32 if case == "fp32" else torch.bfloat16
    args = tuple(torch.zeros((rows, 2 * half), dtype=dtype) for _ in range(2))
    if case.startswith("full"):
        x = torch.zeros((2, 3, rows, 2 * half), dtype=dtype)
        table = x[:, :1].contiguous()
        other = x.clone() if case == "full_dense" else table.clone()
        if case == "full_feature":
            other = x[0, 0, 0].clone()
        args = (x, x.clone(), table, other)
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
    if case == "full_fast":
        text = text.replace("#arith.fastmath<none>", "#arith.fastmath<fast>", 1)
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


@pytest.mark.parametrize("case, ports", [
    ("full", ["arg:0", "arg:2", "arg:3"]),
    ("full_turned_first", ["arg:0", "arg:3", "arg:2"]),
])
def test_full_rotation(tmp_path, case, ports):
    source = bind(tmp_path, case)
    command, = source.commands
    assert command["op"] == "bf16_rotary" and command["target"] == "device"
    assert command["reads"] == ["arg0", "arg2", "arg3"]
    assert source.returns == command["writes"] * 2
    selected, = [r for r in source.cover_search["alternatives"] if r["id"] in source.cover_search["selected"]]
    assert command["key"] == f'op{selected["ops"][-1]}'
    assert selected["inputs"] == ports
    ((_, claim, _), parts), = source.layouts.values()
    assert parts == 1 and claim["concat_site"] == "cat" and claim["concat_axis"] == 3
    assert claim["source_families"] == {"slice_1": "materialize_slice", "neg": "neg", "cat": "concat",
                                         "mul": "mul", "mul_1": "mul", "add": "add"}
    assert claim["product_operand_maps"] == dict.fromkeys(("mul", "mul_1"), ((0, 1, 2, 3), (0, None, 2, 3)))


@pytest.mark.parametrize("case", ["escape", "concat", "other", "reverse", "sum", "swap", "feature", "fast"])
def test_full_refusal(tmp_path, case):
    source = bind(tmp_path, "full_" + case)
    assert all(c["op"] != "bf16_rotary" for c in source.commands)
    if case != "swap":
        assert [c["op"] for c in source.commands] == [
            "aten.mul.Tensor", "aten.cat.default", "aten.mul.Tensor", "aten.add.Tensor"]


def test_full_selected_inputs(tmp_path, monkeypatch):
    from merlin.compiler.placement import automatic

    apply = automatic.apply_patterns

    def swap_tables(*args, **kwargs):
        indexed, placement = apply(*args, **kwargs)
        selected, = [r for r in placement.search["alternatives"] if r["id"] in placement.search["selected"]]
        selected["inputs"][1:] = reversed(selected["inputs"][1:])
        return indexed, placement

    monkeypatch.setattr(automatic, "apply_patterns", swap_tables)
    with pytest.raises(ValueError, match="selected bf16_rotary inputs"):
        bind(tmp_path, "full")


def test_full_budget_fallback(tmp_path):
    from atlas_mlir_native.authored_application import _layout_phase, _vpu_phase

    selection = ImageSelection(load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir())
    with codegen_options(CodegenOptions(execution_instruction_limit=40000)):
        source = bind(tmp_path, "full", selection=selection, rows=64)
    assert any(key[0][0] == "bf16_rotary" and "instruction budget" in reason
               for key, reason in selection._refusals.items())
    assert [c["op"] for c in source.commands if c["target"] == "device"] == [
        "aten.mul.Tensor", "aten.cat.default", "aten.mul.Tensor", "aten.add.Tensor"]

    tiles = selection.publication(selection.design, selection.binaries, onchip=False, target_memory=None)
    launches = []
    for command in source.commands:
        op = source.nodes[command["key"]]
        if op in source.layouts:
            match, _ = source.layouts[op]
            phase = _layout_phase(tiles, match, op, "entry")
        else:
            row, _ = vpu_match(op)
            phase = _vpu_phase(tiles, row, op, "entry", operand_maps=vpu_operand_maps(row, op))
        launches.extend(phase[1])
    assert len(launches) == 4


@pytest.mark.parametrize("case", ["full", "full_dense", "full_turned_first"])
def test_full_rotation_words(tmp_path, case):
    from atlas_mlir_native.authored_application import _layout_phase

    selection = ImageSelection(load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir())
    source = bind(tmp_path, case, selection=selection, rows=64)
    command, = source.commands
    assert command["op"] == "bf16_rotary", selection._refusals
    assert command["reads"] == ["arg0", "arg2", "arg3"]
    op = source.nodes[command["key"]]
    match, _ = source.layouts[op]
    tiles = selection.publication(selection.design, selection.binaries, onchip=False, target_memory=None)
    _, [index], traffic = _layout_phase(tiles, match, op, "entry")
    (published, image, (inputs, output), _, _), = tiles.values()
    assert published == index
    model, math = penguin()
    rng = np.random.default_rng(17)
    x = rng.integers(0, 65536, (2, 3, 64, 64), dtype="<u2")
    x[..., :4] = (0, 0x8000, 0x7f80, 0xff80)
    x[..., 32:36] = (0x8000, 0, 0x7fc1, 0x0001)
    cos = rng.integers(0x3e00, 0x3fff, (2, 1, 64, 64), dtype="<u2")
    sin = rng.integers(0xbe00, 0xbfff, x.shape if case == "full_dense" else cos.shape, dtype="<u2")
    low, high = np.split(x, 2, axis=-1)
    rotated = np.concatenate((math.binary("sub", 0, high), low), axis=-1)
    expected = math.binary("add", math.binary("mul", x, cos), math.binary("mul", rotated, sin))
    values = {"arg0": x, "arg2": cos, "arg3": sin}
    dram = [(p["address"], values[key].tobytes()) for p, key in zip(inputs, command["reads"], strict=True)]
    assert [p["bytes"] for p in inputs] == [x.nbytes, cos.nbytes, sin.nbytes]
    assert output["bytes"] == x.nbytes
    run = model.run_program(image, scratch=tmp_path, interlocked=True, dram=dram,
                            dump_dram=[(output["address"], x.nbytes)])
    assert run.halted and not run.error
    assert sum(d["bytes"] for d in run.dma if d["op"] == "load") == 3 * x.nbytes
    assert sum(d["bytes"] for d in run.dma if d["op"] == "store") == x.nbytes
    assert traffic == 4 * x.nbytes
    np.testing.assert_array_equal(np.frombuffer(run.dram[0], dtype="<u2").reshape(x.shape), expected)
