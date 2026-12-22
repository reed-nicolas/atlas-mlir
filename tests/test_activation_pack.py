"""Replay the authored pack against the exporter's two original results."""

import json
import os
import subprocess

import pytest
import torch
from m2m.quantize.authored import AuthoredQuantizer, rewrite

from atlas_mlir.torchao import activate
from atlas_mlir_native import export_capture as capture


class Pack(torch.nn.Module):
    def forward(self, x):
        return torch.ops.atlas.quantize_act.default(x, "static", "tensor", "ref", -6, "uint8")


def test_fp32_rounds_to_bf16_before_pack(tmp_path):
    activate()
    import exporter.atlas_fx_ops  # noqa: F401

    # Just above an E4M3 tie, still a tie after BF16 rounding.
    x = torch.tensor([1.06251, -1.06251, 1.07, 0.0]).repeat(1, 50, 8)
    source = torch.export.export(Pack(), (x,))
    rule = capture.pack_rule({"exponent": [-127, 127]}, 8)
    model, _ = rewrite(source, AuthoredQuantizer([rule]))
    path = tmp_path / "pack.pt2"
    torch.export.save(torch.export.export(model, (x,)), path)
    deployed = torch.export.load(path)
    codes, exponent = deployed.module()(x)
    expected, scale = Pack()(x)
    assert torch.equal(codes.view(torch.uint8), expected)
    assert torch.equal(exponent, scale)
    packs = [n for n in deployed.graph.nodes if n.target == torch.ops.atlas_contract.pack_fp8.default]
    assert len(packs) == 2
    for pack in packs:
        assert pack.args[0].target == torch.ops.aten._to_copy.default
        assert pack.args[0].kwargs == {"dtype": torch.bfloat16}
    with pytest.raises(ValueError, match="CPU BF16 or FP32"):
        rewrite(torch.export.export(Pack(), (x.half(),)), AuthoredQuantizer([rule]))


class LivePack(torch.nn.Module):
    def forward(self, x):
        return torch.ops.atlas.quantize_act.default(x, "dynamic", "head", "ref", None, "uint8")


def _lane_image(design, tmp_path, name, tiles):
    """Place `tiles` calls of one live lane alone, compile their device image, and return its runner."""
    from pathlib import Path
    import sys
    from types import SimpleNamespace

    from check_compiled_tile import _execute_penguin
    from atlas_mlir.exactness.penguin_model import penguin_binary
    from merlin.compiler.frontend import FrontendProgram, ir
    from merlin.compiler.interface.unary import emit
    from merlin.compiler.pipeline import lower_prepared
    from merlin.contracts import write_design
    from merlin.oot.repository import forms, hooks, manifest
    from xdsl.dialects import builtin, func

    side = design.software["configuration"]["tile"]
    source, scale = builtin.TensorType(builtin.bf16, (side, side)), builtin.TensorType(builtin.i32, (1, 1))
    if name == "peak_exponent":
        body = func.FuncOp("forward", ([source] * tiles, [scale] * tiles))
        ops = [emit(arg, "finite_peak_exponent") for arg in body.args]
    else:
        codes = builtin.TensorType(builtin.Float8E4M3FNType(), (side, side))
        body = func.FuncOp("forward", ([*[source] * tiles, scale], [codes] * tiles))
        ops = [emit(arg, "exponent_scaled_e4m3_rne", exponent=body.args[-1]) for arg in body.args[:-1]]
    body.body.block.add_ops([*(op for pair in ops for op in pair), func.ReturnOp(*(pair[1].results[0] for pair in ops))])
    program = FrontendProgram.from_prepared_ir(name, ir.print_generic(builtin.ModuleOp([body])))
    capability = SimpleNamespace(accepts=("dispatch_elementwise",), dispatch_schedules=())
    lowered = lower_prepared(program, [design], {"schema": "merlin.plan", "placement": {"automatic": {}}}, outlined=True,
                             supports_region=lambda region: forms.supports_region(capability, region))
    assert lowered.placement["dispatches"] == tiles
    (tmp_path / f"{name}.mlir").write_text(lowered.text)
    root = Path(__file__).resolve().parents[1]
    spec = tmp_path / "spec"
    if not spec.exists():
        write_design(design, spec)
    policy = hooks.load(root, manifest.load(root))
    (tmp_path / "context.json").write_text(json.dumps(hooks.context(policy, designs={design.name: str(spec)})))
    subprocess.run([sys.executable, root / "tools/compile.py", f"{name}.mlir",
                    "--context", "context.json", "--out", name], cwd=tmp_path, check=True)
    abi = json.loads((tmp_path / name / "abi.json").read_text())
    code = (tmp_path / name / "program.bin").read_bytes()

    def run(*inputs):
        poison = [b"\xa5" * port.get("logical_bytes", port["bytes"]) for port in abi["outputs"]]
        results, _ = _execute_penguin(penguin_binary(), code, abi, list(inputs), poison, 2_000_000, 600)
        return [data[:len(fill)] for data, fill in zip(results, poison, strict=True)]
    return run


def _peak_reference(tile):
    """floor(log2) of the largest finite nonzero BF16 magnitude, read through float32 without torch."""
    import numpy as np

    magnitude = (np.frombuffer(tile, np.uint16) & 0x7fff).astype(np.uint32)
    finite = magnitude[(magnitude < 0x7f80) & (magnitude > 0)]
    return int(np.frexp((finite.max() << 16).view(np.float32))[1]) - 1 if finite.size else -1 << 31


def test_live_head_pack_lanes_on_atlas(tmp_path):
    from merlin.contracts import load_design

    activate()
    import exporter.atlas_fx_ops  # noqa: F401

    design = load_design(os.environ["MERLIN_OOT_DESIGN"])
    # One scale covers four tiles. Include a subnormal-only head, signed zeros,
    # and a head with nonfinite extrema whose finite maximum is in another tile.
    x = torch.zeros((1, 4, 64, 64), dtype=torch.bfloat16)
    x[0, 0, 0, 0] = -0.0
    x[0, 1, 0, 0] = 2.0 ** -133
    x[0, 2, 0, :3] = torch.tensor([torch.inf, -torch.inf, torch.nan])
    x[0, 2, -1, -1] = -3
    x[0, 3] = torch.arange(4096).reshape(64, 64)
    source = torch.export.export(LivePack(), (x,))
    headroom = design.software["programming"]["scaled_pack_headroom"]
    model, reports = rewrite(source, AuthoredQuantizer([capture.pack_rule({}, headroom)]))
    path = tmp_path / "live.pt2"
    torch.export.save(torch.export.export(model, (x,)), path)
    deployed = torch.export.load(path)
    origins = capture.lineage(source, deployed, reports, {}, design)
    _, sites = capture.convert_checked(deployed, (x,), origins, design, capture.vector_capture.decompositions())
    targets = [row["target"] for row in sites.values()]
    assert targets.count("atlas_contract.peak_exponent.default") == targets.count("atlas_contract.pack_scaled.default") == 16
    peaks, packs = (_lane_image(design, tmp_path, name, 4) for name in ("peak_exponent", "pack_scaled"))
    for change in (False, True):
        if change:
            x[0, 3, 5, 5] = 2.0 ** 13
        codes, exponent = LivePack()(x)
        for head in range(4):
            tiles = [capture._bytes(x[0, head, r:r + 32, c:c + 32]) for r in (0, 32) for c in (0, 32)]
            found = [int.from_bytes(word, "little", signed=True) for word in peaks(*tiles)]
            assert found == [_peak_reference(tile) for tile in tiles]
            # The host takes the integer maximum of the four panel exponents, then the bias and the zero rule.
            scale = max(found) - 8 if max(found) != -1 << 31 else 0
            assert scale == int(exponent[0, head])
            packed = packs(*tiles, scale.to_bytes(4, "little", signed=True))
            expected = [capture._bytes(codes[0, head, r:r + 32, c:c + 32]) for r in (0, 32) for c in (0, 32)]
            assert packed == expected
            if head == 3:
                assert packs(*tiles, (scale + 1).to_bytes(4, "little", signed=True)) != expected
        if change:
            assert int(exponent[0, 3]) != original
        original = int(exponent[0, 3])
    projection, = (n for n in deployed.graph.nodes if n.target is torch.ops.aten.sub.Tensor)
    projection.update_arg(1, 7)
    with pytest.raises(ValueError, match="changed live exponent"):
        capture.lineage(source, deployed, reports, {}, design)


def test_live_head_pack_pads_heads_to_whole_tiles(tmp_path):
    from merlin.contracts import load_design
    from merlin.verification import reference

    activate()
    import exporter.atlas_fx_ops  # noqa: F401

    design = load_design(os.environ["MERLIN_OOT_DESIGN"])
    x = torch.randn((2, 3, 17, 40), generator=torch.Generator().manual_seed(7)).bfloat16()
    x[0, 1] = 0
    x[1, 2, 16, 39] = torch.inf
    source = torch.export.export(LivePack(), (x,))
    headroom = design.software["programming"]["scaled_pack_headroom"]
    model, reports = rewrite(source, AuthoredQuantizer([capture.pack_rule({}, headroom)]))
    path = tmp_path / "live.pt2"
    torch.export.save(torch.export.export(model, (x,)), path)
    deployed = torch.export.load(path)
    origins = capture.lineage(source, deployed, reports, {}, design)
    converted, _ = capture.convert_checked(deployed, (x,), origins, design, capture.vector_capture.decompositions())
    words = x.view(torch.uint16).numpy().view(reference.storage_dtype("bf16"))
    results = reference.evaluate(converted.module, [words])
    assert [value.tobytes() for value in results] == [capture._bytes(value) for value in LivePack()(x)]


def test_linear_widens_restored_bf16_after_cropping():
    from atlas_mlir.exactness.goldens import hardware
    from merlin.contracts import load_design

    hw = hardware()
    identity = capture.mxu1_capture.register_tile(load_design(os.environ["MERLIN_OOT_DESIGN"]))
    x = torch.randint(8, 112, (1, 33, 32), generator=torch.Generator().manual_seed(51), dtype=torch.uint8)
    w = torch.randint(8, 112, (48, 32), generator=torch.Generator().manual_seed(31), dtype=torch.uint8)
    sx = torch.tensor(-6, dtype=torch.int32)
    sw = torch.full((48, 1), -4, dtype=torch.int32)
    sw[32:] = -5
    expected, _, _ = hw.hw_node(hw.QLINEAR, (x, sx, w, sw, None, "float32", "atlas_e4m3"), {},
                                "mxu1", compile=False, ipt_variant="numba")
    layer = capture.FrozenLinear(identity, w, [-10, -11], shape=x.shape)
    actual = layer(x.view(capture.FP8), sx, None, None, None, "float32", "atlas_e4m3")
    assert actual.dtype == torch.float32
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("rows,columns,depth", [(32, 64, 64), (24, 20, 40)])
@pytest.mark.parametrize("product", ["QK", "PV"])
def test_head_product_restores_after_last_depth_panel(product, rows, columns, depth):
    from atlas_mlir.exactness.goldens import hardware
    from merlin.contracts import load_design

    hw = hardware()
    design = load_design(os.environ["MERLIN_OOT_DESIGN"])
    layer = capture.HeadProduct(capture._tile_identity(design, "mxu1"))
    rng = torch.Generator().manual_seed(19)
    a = torch.randint(8, 112, (1, 2, rows, depth), generator=rng, dtype=torch.uint8)
    b = torch.randint(8, 112, (1, 2, columns, depth), generator=rng, dtype=torch.uint8)
    sl = torch.tensor([-5, -6], dtype=torch.int32).reshape(1, 2, 1, 1)
    if product == "PV":
        sl = torch.tensor(-8, dtype=torch.int32)
        b = b.reshape(1, 2, depth, columns).transpose(-1, -2)
    sr = torch.tensor([-7, -4], dtype=torch.int32).reshape(1, 2, 1, 1)
    expected, _, _ = hw.hw_node(getattr(hw, product), (a, sl, b, sr), {}, "mxu1",
                                compile=False, ipt_variant="numba")
    args = a.view(capture.FP8), sl, b.view(capture.FP8), sr
    assert capture._bytes(layer(*args)) == capture._bytes(expected)
    sr[0, 1] += 1
    assert capture._bytes(layer(*args)) != capture._bytes(expected)
    with pytest.raises(RuntimeError, match="normal BF16 scale"):
        layer(*args[:3], sr - 128)


def test_lane_launches_must_equal_the_captured_calls():
    from atlas_mlir.deploy_placed import lanes_match
    from atlas_mlir_native import vector_capture

    class Live(torch.nn.Module):
        def forward(self, x):
            peak = vector_capture.peak_exponent(x)
            return vector_capture.pack_scaled(x, peak - 8), peak

    def raw(t):
        return t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()

    x = torch.randn((32, 32), generator=torch.Generator().manual_seed(3)).bfloat16()
    engine = torch.fx.Interpreter(torch.export.export(Live(), (x,)).module(), garbage_collect_values=False)
    codes, peak = engine.run(x)

    def launches(exponent):
        scale = exponent - 8
        return [((raw(x),), raw(exponent)), ((raw(x), raw(scale)), raw(vector_capture.pack_scaled(x, scale)))]

    assert lanes_match(launches(peak), engine, raw)
    # One exponent too high keeps the codes and their scale consistent, and usually keeps the model output.
    assert not lanes_match(launches(peak + 1), engine, raw)
    assert not lanes_match(launches(peak)[1:], engine, raw)
    assert not lanes_match(launches(peak) + launches(peak)[:1], engine, raw)
