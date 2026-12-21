"""Replay the authored pack against the exporter's two original results."""

import json
import operator
import os
import subprocess

import pytest
import torch
from xdsl.dialects.builtin import StringAttr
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
    rule = capture.pack_rule({"exponent": [-127, 127]})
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


def _compile_live(op, design, tmp_path, plan):
    from pathlib import Path
    import sys

    from merlin.compiler.frontend import ir
    from merlin.compiler.interface.authored import materialize
    from merlin.compiler.placement import outlined
    from merlin.contracts import write_design
    from merlin.oot.repository import hooks, manifest
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region

    block = Block(arg_types=op.operand_types)
    pack = op.clone({op.input: block.args[0]})
    block.add_ops([pack, func.ReturnOp(*pack.results)])
    module = builtin.ModuleOp([func.FuncOp("forward", (op.operand_types, op.result_types), Region(block))])
    outlined.stamp(module, materialize(module, [design]))
    outlined.verify(module, [design])
    (tmp_path / "slice.mlir").write_text(ir.print_generic(module))
    root = Path(__file__).resolve().parents[1]
    spec = tmp_path / "spec"
    write_design(design, spec)
    policy = hooks.load(root, manifest.load(root))
    context = hooks.context(policy, designs={design.name: str(spec)})
    (tmp_path / "context.json").write_text(json.dumps(context))
    subprocess.run([sys.executable, root / "tools/compile.py", "slice.mlir",
                    "--context", "context.json", "--out", "compiled"], cwd=tmp_path, check=True)
    abi = json.loads((tmp_path / "compiled/abi.json").read_text())
    assert plan.abi("forward").items() <= abi.items()
    (tmp_path / "program.bin").write_bytes((tmp_path / "compiled/program.bin").read_bytes())


def _live(x, tmp_path):
    from merlin.contracts import load_design
    from atlas_mlir_native import model_import
    from atlas_mlir_native.virtual_quantizer import HeadPack

    design = load_design(os.environ["MERLIN_OOT_DESIGN"])
    source = torch.export.export(LivePack(), (x,))
    model, reports = rewrite(source, AuthoredQuantizer([capture.pack_rule({})]))
    path = tmp_path / "live.pt2"
    torch.export.save(torch.export.export(model, (x,)), path)
    deployed = torch.export.load(path)
    origins = capture.lineage(source, deployed, reports, {}, design)
    converted, sites = capture.convert_checked(deployed, (x,), origins, design, model_import.decompositions())
    assert sorted(row["index"] for row in sites.values() if "index" in row) == [0, 1]
    op, = (op for op in converted.module.walk() if op.name == "atlas.quantize_act")
    plan = HeadPack.lower(op, 0x90000000)
    _compile_live(op, design, tmp_path, plan)
    with pytest.raises(ValueError, match="DMA window"):
        HeadPack.lower(op, plan.io_memory_base + 1)
    op.attributes["m2m.literal.rule"] = StringAttr('"nc"')
    with pytest.raises(ValueError, match="live reference exponent"):
        HeadPack.lower(op, plan.io_memory_base)
    projection, = (n for n in deployed.graph.nodes if n.target is operator.getitem and n.args[1] == 1)
    projection.update_arg(1, 0)
    with pytest.raises(ValueError, match="changed result projection"):
        capture.lineage(source, deployed, reports, {}, design)
    return plan


def test_live_head_pack_on_atlas(tmp_path):
    from atlas_mlir.exactness.penguin_model import penguin_binary

    activate()
    import exporter.atlas_fx_ops  # noqa: F401

    # One scale covers four tiles. Include a subnormal-only head, signed zeros,
    # and a head with nonfinite extrema whose finite maximum is in another tile.
    x = torch.zeros((1, 4, 64, 64), dtype=torch.bfloat16)
    x[0, 0, 0, 0] = -0.0
    x[0, 1, 0, 0] = 2.0 ** -133
    x[0, 2, 0, :3] = torch.tensor([torch.inf, -torch.inf, torch.nan])
    x[0, 2, -1, -1] = -3
    x[0, 3] = torch.arange(4096).reshape(64, 64)
    plan = _live(x, tmp_path)
    for change in (False, True):
        if change:
            x.view(torch.uint8)[0, 0, 0, 0] ^= 128
        (tmp_path / "input").write_bytes(capture._bytes(x))
        subprocess.run([penguin_binary(), "program.bin", "--dram", f"input@{plan.io_memory_base}",
                        "--dump-dram", f"result@{plan.code_address}:{plan.count + plan.exponent_bytes}",
                        "--json", "run.json", "-o", "trace.log"], cwd=tmp_path, check=True)
        run = json.loads((tmp_path / "run.json").read_text())
        assert run["halt"] == "ecall" and run["numerics"] == "rtl" and run["error"] is None
        result = (tmp_path / "result").read_bytes()
        codes, exponent = LivePack()(x)
        assert result[:plan.count] == capture._bytes(codes)
        scales = result[plan.count:plan.count + exponent.nbytes]
        assert scales == capture._bytes(exponent)
        if change:
            assert scales != original
        else:
            original = scales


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
