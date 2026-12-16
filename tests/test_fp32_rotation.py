"""Private FP32 rotation through a single BF16 exit."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from m2m.api import _convert_exported_program
from m2m.ir.text import module_to_text
from merlin.contracts import load_design

from atlas_mlir.toolchain import bin_dir
from atlas_mlir_native.authored_capture import _cast_sites, _fp32_binary_sites
from atlas_mlir_native.authored_images import ImageSelection
from atlas_mlir_native.mixed_authored import AuthoredSource
from atlas_mlir_native.model_import import decompositions


def bind(tmp_path, case="", selection=None, tokens=3, heads=5):
    class Rotate(torch.nn.Module):
        def forward(self, x, cos, sin):
            wide = x.float()
            lo, hi = torch.split(wide, [32, 32], dim=-1)
            dest = torch.empty_like(wide)
            if case == "reverse":
                b = hi * sin
                a = lo * cos
            else:
                a = lo * cos
                b = hi * (cos if case == "missing" else sin)
            dest[..., :32] = a - b
            dest[..., 32:] = hi * cos + (hi if case == "swap" else lo) * sin
            result = dest.bfloat16()
            return result, {"escape": wide, "reader": a, "view": hi}.get(case, result)

    base = torch.zeros((1, tokens, heads, 64), dtype=torch.bfloat16)
    side = torch.zeros((1, tokens, 1, 32))
    args = (base, side, side.clone())
    saved = torch.export.export(Rotate(), args)
    casts = _cast_sites(saved)
    binaries = _fp32_binary_sites(saved)
    sites = set(casts) | {item["operand"] for item in casts.values()}
    sites.update(name for item in binaries.values() for name in item["operands"])
    imported = _convert_exported_program(saved, args, conv_lowering=None, decompositions=decompositions(),
                                         source_results=tuple((s, 0) for s in sorted(sites)))
    path = tmp_path / "program.mlir"
    text = module_to_text(imported.module)
    if case == "fast":
        text = text.replace("#arith.fastmath<none>", "#arith.fastmath<fast>", 1)
    path.write_text(text)
    if case == "binding":
        next(iter(casts.values()))["operand"] = "cos"
    elif case == "exit":
        list(casts.values())[-1]["family"] = "bf16_to_f32"
    elif case == "map":
        next(iter(binaries.values()))["maps"] = ((0, 1, 2, 3),) * 2
    receipt = {"atlas": dict(calls=[], fp32_cast_sites=casts, fp32_binary_sites=binaries)}
    if selection is None:
        selection = SimpleNamespace(onchip=False, optional={}, excluded=set(), allows=lambda *a, **kw: True,
                                    design=SimpleNamespace(name="test", sha256="0" * 64))
    return AuthoredSource(path, arguments=(), values=(), receipt=receipt, image_selection=selection)


@pytest.mark.parametrize("case", ["", "reverse"])
def test_private_rotation(tmp_path, case):
    source = bind(tmp_path, case)
    command, = source.commands
    assert command["op"] == "vpu.fp32_rotary" and command["target"] == "device"
    assert command["reads"] == ["arg0", "arg1", "arg2"]
    assert source.returns == command["writes"] * 2
    selected, = [r for r in source.cover_search["alternatives"] if r["id"] in source.cover_search["selected"]]
    ports = [0, 2, 1] if case == "reverse" else [0, 1, 2]
    assert selected["inputs"] == [f"arg:{i}" for i in ports]
    assert command["key"] == f'op{selected["ops"][-1]}'
    assert len(selected["ops"]) == 27
    op = source.nodes[command["key"]]
    assert len(source.split_rotations[op]) == 4
    assert len(source.fp32_casts[op]) == 2


@pytest.mark.parametrize("case", ["swap", "escape", "reader", "view", "binding", "exit", "map", "missing", "fast"])
def test_refusal(tmp_path, case):
    source = bind(tmp_path, case)
    assert not source.split_rotations and len(source.commands) > 1


def test_policy_can_keep_standalone_calls(tmp_path, monkeypatch):
    from merlin.compiler.placement import automatic

    apply = automatic.apply_patterns

    def decline(block, design, regions, fusion, **kwargs):
        assert len(regions) == 1 and "window" in fusion["prefer"]
        return apply(block, design, regions, {}, **kwargs)

    monkeypatch.setattr(automatic, "apply_patterns", decline)
    source = bind(tmp_path)
    assert not source.split_rotations and len(source.commands) == 6


def test_budget_fallback(tmp_path, frozen_instruction_cap):
    from atlas_mlir_native.authored_application import _cast_phase, _fp32_phase
    from atlas_mlir_native.mixed_authored import vpu_match

    selection = ImageSelection(load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir())
    source = bind(tmp_path, selection=selection)
    assert "instruction budget" in selection._refusals["split_rotation", 3, 5]
    assert [row["op"] for row in source.commands] == [
        "vpu.bf16_to_f32", *(["vpu.fp32_mul"] * 4), "vpu.fp32_rotary"]
    tiles = selection.publication(selection.design, selection.binaries, onchip=False, target_memory=None)
    for command in source.commands:
        assert command["target"] == "device"
        op = source.nodes[command["key"]]
        if op in source.fp32_binaries:
            phase = _fp32_phase(tiles, source.fp32_binaries[op], op, "entry", **source.fp32_layout(op))
        else:
            phase = _cast_phase(tiles, vpu_match(op)[0], op.results[0].type.get_shape(), "entry")
        assert len(phase[1]) == 1


@pytest.mark.parametrize("case", ["", "reverse"], ids=["cosine-first", "sine-first"])
def test_rotation_words(tmp_path, case):
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
    from atlas_mlir_native.authored_application import _fp32_phase

    selection = ImageSelection(load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir())
    source = bind(tmp_path, case, selection)
    assert len(source.commands) == 1, selection._refusals
    command, = source.commands
    op = source.nodes[command["key"]]
    tiles = selection.publication(selection.design, selection.binaries, onchip=False, target_memory=None)
    driver, launches, traffic = _fp32_phase(tiles, source.fp32_binaries[op], op, "entry", **source.fp32_layout(op))
    (index, image, (inputs, outputs), _, _), = tiles.values()
    assert launches == [index]
    assert driver.index("if (flag)") < driver.index("outputs[0]")
    rng = np.random.default_rng(19)
    x = rng.integers(0x2000, 0x5fff, (1, 3, 5, 64), dtype="<u2")
    x[..., 1::3] |= 0x8000
    cos = rng.uniform(-1, 1, (1, 3, 1, 32)).astype("<f4")
    sin = rng.uniform(-1, 1, cos.shape).astype("<f4")
    x[..., :6] = [0, 0x8000, 1, 0x3f80, 0x3f80, 0x3f80]
    x[..., 32:38] = [0x8000, 0, 1, 0x3f80, 0, 0]
    cos[..., :6] = [1, 1, 0.5, 0.875, 1 + 2**-8, 1 + 3 * 2**-8]
    sin[..., :6] = [1, 1, 0.25, 0.875, 0, 0]
    x[..., 6] = x[..., 38] = 0x3f80
    cos[..., 6], sin[..., 6] = 1 + 2**-12, 1
    low, high = np.split((x.astype("<u4") << 16).view("<f4"), 2, axis=-1)
    result = np.concatenate((low * cos - high * sin, high * cos + low * sin), axis=-1)
    expected = torch.from_numpy(result).bfloat16().view(torch.uint16).numpy()
    assert np.all(expected[..., 6] == 0x3980)
    values = {"arg0": x, "arg1": cos, "arg2": sin}
    binary = penguin_identity()["binary"]

    def run(invalid):
        dram = [(p["address"], values[key].tobytes()) for p, key in zip(inputs, command["reads"], strict=True)]
        execution = run_program(image, scratch=tmp_path, interlocked=True, binary=binary, dram=dram,
                                dump_dram=[(p["address"], p["bytes"]) for p in outputs])
        assert execution.halted and not execution.error
        assert sum(d["bytes"] for d in execution.dma if d["op"] == "load") == x.nbytes + 2 * cos.nbytes
        assert sum(d["bytes"] for d in execution.dma if d["op"] == "store") == x.nbytes + 32
        assert traffic == 2 * (x.nbytes + cos.nbytes) + 32
        assert int.from_bytes(execution.dram[1], "little") == invalid
        return np.frombuffer(execution.dram[0], dtype="<u2").reshape(x.shape)

    np.testing.assert_array_equal(run(0), expected)
    x.flat[0] = 0x7fc1
    run(1)
