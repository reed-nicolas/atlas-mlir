"""Word-exact open FP32 reduction and reciprocal square root."""

from pathlib import Path

import numpy as np
import pytest
import torch

from atlas_mlir.deploy_authored import deployment_design
from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
from atlas_mlir.toolchain import bin_dir
from atlas_mlir_native.device_image import prove_instruction_budget
from atlas_mlir_native.tile_abi import TileABI


def _image(tmp_path, width, count):
    from atlas_mlir_native.fp32_norm import lower_image

    design, binaries = deployment_design(None), bin_dir()
    geometry = TileABI.selected(design, binaries)
    work = tmp_path / "image"
    image, (inputs, outputs) = lower_image(geometry, width, count, design, binaries, work)
    prove_instruction_budget(work, binaries)
    binary = Path(penguin_identity()["binary"])

    def run(x, invalid=False):
        data = x.numpy().tobytes()
        assert len(data) == width * count * 4
        result = run_program(image, binary=binary, scratch=tmp_path, interlocked=True,
                             dram=[(inputs[0]["address"], data.ljust(inputs[0]["bytes"], b"\0"))],
                             dump_dram=[(p["address"], p["bytes"]) for p in outputs])
        assert result.halted and result.dram[1] == int(invalid).to_bytes(32, "little")
        return result.dram[0][:4 * count]

    return run


class Inverse(torch.nn.Module):
    def forward(self, x):
        root = x.double().sqrt().float()
        return root, root.reciprocal(), x.rsqrt()


def test_fifty_rsqrt_words(tmp_path):
    words = np.random.default_rng(6184).integers(0, 0x7f800000, size=50, dtype=np.uint32)
    words[:11] = [0, 0x80000000, 1, 0x007fffff, 0x00800000, 0x7f7fffff, 0x372b0000,
                  0x3f800000, 0x3f7fffff, 0x40000000, 0x6e4970e1]
    x = torch.from_numpy(words.view(np.float32)).reshape(1, 50, 1)
    fx = torch.export.export(Inverse(), (x,)).module()
    root, reciprocal, expected = fx(x)
    assert root.numpy().tobytes() == np.sqrt(x.numpy()).tobytes()
    assert expected.numpy().tobytes() == reciprocal.numpy().tobytes()
    assert expected.numpy().view(np.uint32).flat[6] == 0x439c9d4f
    assert expected.numpy().view(np.uint32).flat[10] == 0x28104bed
    run = _image(tmp_path, 1, 50)
    assert run(x) == expected.numpy().tobytes()
    words[0] ^= 1
    assert run(x) == fx(x)[2].numpy().tobytes() != expected.numpy().tobytes()
    for invalid in (0x80000001, 0xff800000, 0x7f800000, 0x7fc00001, 0x7f800001):
        words[-1] = invalid
        run(x, invalid=True)


class Average(torch.nn.Module):
    def forward(self, x):
        return x.mean(-1, keepdim=True)


def test_mean_order_and_division(tmp_path):
    x = torch.randn((1, 4, 720), generator=torch.Generator().manual_seed(6184))
    x[0, 0].zero_()
    x[0, 0, 0] = 65
    x[0, 1].fill_(-0.)
    x[0, 2].zero_()
    x[0, 2, 0] = torch.tensor(1080, dtype=torch.int32).view(torch.float32)
    fx = torch.export.export(Average(), (x,)).module()
    expected = fx(x)
    assert list(expected.numpy().view(np.uint32).flat[:3]) == [0x3db8e38e, 0, 2]
    run = _image(tmp_path, 720, 4)
    assert run(x) == expected.numpy().tobytes()
    x.view(torch.uint8)[0, 0, 0] ^= 1
    assert run(x) == fx(x).numpy().tobytes() != expected.numpy().tobytes()
    rng = torch.Generator().manual_seed(720)
    for _ in range(4):
        x.normal_(generator=rng).square_()
        assert run(x) == fx(x).numpy().tobytes()
    x[0, 0].fill_(torch.finfo(torch.float32).max)
    x[0, 1].fill_(-torch.finfo(torch.float32).max)
    assert run(x) == fx(x).numpy().tobytes()
    x[0, 1, -1] = torch.inf
    run(x, invalid=True)
    x[0, 3, -1] = torch.nan
    x[0, 1].zero_()
    run(x, invalid=True)


class Open(torch.nn.Module):
    def forward(self, x):
        square = x.pow(2)
        mean = square.mean(-1, keepdim=True)
        shifted = mean + 1.e-5
        inverse = shifted.rsqrt()
        return x, square, mean, shifted, inverse, x * inverse


def _open_import(tmp_path):
    from m2m.api import _convert_exported_program
    from atlas_mlir_native.authored_capture import _fp32_binary_sites, _fp32_norm_sites
    from atlas_mlir_native.mixed_authored import AuthoredSource
    from atlas_mlir_native.model_import import decompositions

    args = (torch.ones(1, 50, 720),)
    saved = torch.export.export(Open(), args)
    rows, binaries = _fp32_norm_sites(saved), _fp32_binary_sites(saved)
    assert set(rows) == {"mean", "rsqrt"}
    assert not _fp32_norm_sites(saved, covered=set(rows))
    names = set(rows) | {v["operand"] for v in rows.values()} | {x for v in binaries.values() for x in v["operands"]}
    imported = _convert_exported_program(saved, args, conv_lowering=None, decompositions=decompositions(norm_sites=rows),
                                         source_results=tuple((name, 0) for name in sorted(names)))
    path = tmp_path / "source.mlir"
    path.write_text(imported.mlir_text)

    class Selection:
        design = deployment_design(None)
        onchip = False
        optional = {}
        excluded = set()

        def allows(self, *args, **kwargs):
            return True

    def adapter():
        receipt = dict(atlas=dict(calls=[], fp32_norm_sites=rows, fp32_binary_sites=binaries))
        return AuthoredSource(path, arguments=(), values=(), receipt=receipt, image_selection=Selection())

    return rows, path, imported.mlir_text, adapter


def test_fp32_norm_capture_and_placement(tmp_path):
    from xdsl.utils.exceptions import VerifyException

    sites, path, text, adapter = _open_import(tmp_path)

    def placed():
        return {match[0].name for match in adapter().fp32_binaries.values() if match[0].fp32_row}

    assert placed() == {"fp32_mean", "fp32_rsqrt"}
    for before, after in (("axis = 2 : i64", "axis = 1 : i64"),
                          ("torch-default-x86-f32-inner-mean-v1", "other_order")):
        assert before in text
        path.write_text(text.replace(before, after))
        with pytest.raises(VerifyException, match="invalid bound FP32 mean contract"):
            placed()
    path.write_text(text)
    order = sites["mean"].pop("order")
    assert placed() == {"fp32_rsqrt"}
    sites["mean"]["order"] = order
    sites["mean"]["operand"] = "add"
    assert placed() == {"fp32_rsqrt"}
    sites["mean"]["operand"] = "pow_1"
    sites["rsqrt"]["operand"] = "mean"
    assert placed() == {"fp32_mean"}
    sites["mean"]["operand"] = "add"
    assert not placed()


@pytest.mark.parametrize("dim,keep,width", [(1, True, 720), (2, False, 720), (2, True, 721)])
def test_decline_other_mean(dim, keep, width):
    from atlas_mlir_native.authored_capture import _fp32_norm_sites

    class Mean(torch.nn.Module):
        def forward(self, x):
            return x.mean(dim, keepdim=keep)

    assert not _fp32_norm_sites(torch.export.export(Mean(), (torch.ones(1, 50, width),)))


def test_placed_fp32_rows():
    from atlas_mlir_native.reference_eval import placed_device
    from atlas_mlir_native.reference_eval.evaluator import Tensor, _device_site_rules

    x = torch.randn((1, 50, 720), generator=torch.Generator().manual_seed(6184))
    _, squared, mean, shifted, inverse, _ = torch.export.export(Open(), (x,)).module()(x)
    for target, family, source, args, expected in (
        ("aten.mean.dim", "fp32_mean", squared, [[-1], True], mean),
        ("aten.rsqrt.default", "fp32_rsqrt", shifted, [], inverse),
    ):
        node = dict(target=target, args=[{"value_id": "value:x"}, *args], kwargs={},
                    results=[dict(id="value:y", shape=list(expected.shape), dtype="f32")])
        rules = dict(reference_model_revision=penguin_identity()["revision"], numerics="rtl",
                     device_source_sites={"y": family})
        operands = [Tensor(source.numpy().view(np.uint32), "f32"), *args]
        policy = _device_site_rules(node, rules, operands, {}, {}, {})
        assert placed_device.call(target, operands, {}, policy).raw.tobytes() == expected.numpy().tobytes()
        with pytest.raises(ValueError):
            _device_site_rules(node, rules, [operands[0], [1], True], {}, {}, {})
        source.numpy().view(np.uint32).flat[0] = 0x7fc00001
        with pytest.raises(ValueError):
            placed_device.call(target, operands, {}, policy)


def test_norm_phase():
    from xdsl.dialects.builtin import TensorType, f32
    from xdsl.ir import Block
    from types import SimpleNamespace
    from atlas_mlir_native.authored_application import _fp32_phase
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.families import FP32_MEAN, FP32_RSQRT

    tiles = ImageSelection(deployment_design(None), bin_dir()).candidates
    for row, width, expected in ((FP32_RSQRT, 1, 1), (FP32_MEAN, 720, 10)):
        source, result = Block(arg_types=[TensorType(f32, (1, 50, n)) for n in (width, 1)]).args
        op = SimpleNamespace(results=[result])
        _, launches, traffic = _fp32_phase(tiles, (row, ()), op, "test", inputs=(source,))
        assert len(launches) == expected
        assert traffic == (480 if width == 1 else 144640)


def test_open_chain_and_extra_readers(tmp_path, monkeypatch):
    from merlin.compiler.placement import automatic
    from xdsl.dialects.func import ReturnOp

    _, _, _, adapter = _open_import(tmp_path)
    placed = adapter()
    calls = [c for c in placed.commands if c["target"] == "device"]
    assert [placed.fp32_binaries[placed.nodes[c["key"]]][0].name for c in calls] == [
        "fp32_square", "fp32_mean", "fp32_add", "fp32_rsqrt", "fp32_mul"]
    assert placed.returns == ["arg0", *(c["writes"][0] for c in calls)]
    assert calls[-1]["reads"] == ["arg0", calls[-2]["writes"][0]]
    mean = placed.nodes[calls[1]["key"]]
    destination, = placed._fp32_cast_cover[mean]
    extra = ReturnOp(destination.results[0])
    placed._place()
    assert {m[0].name for m in placed.fp32_binaries.values()} == {
        "fp32_square", "fp32_add", "fp32_rsqrt", "fp32_mul"}
    extra.erase()
    select = automatic.apply_patterns
    monkeypatch.setattr(automatic, "apply_patterns",
                        lambda block, design, regions, fusion, **kw: select(block, design, regions, {}, **kw))
    assert not adapter().fp32_binaries


def test_mean_at_selection(tmp_path, monkeypatch):
    from merlin.compiler.frontend.ir import print_generic
    from merlin.compiler.placement import automatic
    from atlas_mlir_native.authored_capture import _host_orders
    from atlas_mlir_native.reference_eval.source_io import DEFAULT_X86_F32_MEAN

    select = automatic.apply_patterns
    seen = []

    def inspect(block, design, regions, fusion, **kwargs):
        region, = (r for r in regions if r["mapping"] == "fp32_mean")
        members = [list(block.ops)[i] for i in region["ops"]]
        assert [op.name for op in members] == ["tensor.empty", "atlas.mean"]
        empty, mean = members
        assert mean.operands[1].owner is empty
        assert str(mean.operands[0].type) == "tensor<1x50x720xf32>"
        assert str(mean.results[0].type) == "tensor<1x50x1xf32>"
        assert mean.attributes["order"].data == DEFAULT_X86_F32_MEAN
        assert mean.attributes["axis"].value.data == 2
        assert _host_orders(block.parent_op()) == {"mean": DEFAULT_X86_F32_MEAN}
        text = print_generic(block.parent_op())
        assert all(op not in text for op in ("scf.for", "arith.divf", "tensor.expand_shape"))
        (tmp_path / "selection.mlir").write_text(text)
        seen.append(mean)
        return select(block, design, regions, fusion, **kwargs)

    monkeypatch.setattr(automatic, "apply_patterns", inspect)
    sites, _, _, adapter = _open_import(tmp_path)
    placed = adapter()
    mean, = seen
    assert sites["mean"]["order"] == DEFAULT_X86_F32_MEAN
    assert placed.fp32_binaries[mean][0].name == "fp32_mean"


def test_host_mean_after_decline(tmp_path, monkeypatch):
    from merlin.compiler.placement import automatic
    from m2m.ir.text import parse_module
    from atlas_mlir_native.authored_capture import _host_orders
    from atlas_mlir_native.authored_host import _outline_host
    from atlas_mlir_native.reference_eval.source_io import DEFAULT_X86_F32_MEAN

    _, _, _, adapter = _open_import(tmp_path)
    select = automatic.apply_patterns
    monkeypatch.setattr(automatic, "apply_patterns",
                        lambda block, design, regions, fusion, **kw: select(block, design, regions, {}, **kw))
    host = adapter()
    mean, = (op for op in host.block.ops if op.name == "atlas.mean")
    text = _outline_host([mean.input], [mean.result], [mean.dest.owner, mean])
    assert "atlas.mean" not in text and "scf.for" in text and "arith.divf" in text
    assert _host_orders(parse_module(text)) == {"mean": DEFAULT_X86_F32_MEAN}
    (tmp_path / "host.mlir").write_text(text)
    with pytest.raises(ValueError, match="unrecognized captured order"):
        _host_orders(parse_module(text.replace("arith.divf", "arith.mulf")))


def test_mean_requires_qualified_profile(monkeypatch):
    from m2m.ir import cpu_reduction
    from atlas_mlir_native.authored_capture import _fp32_norm_sites

    saved = torch.export.export(Open(), (torch.ones(1, 50, 720),))
    monkeypatch.setattr(cpu_reduction, "has_default_x86_sum_profile", lambda _: False)
    assert set(_fp32_norm_sites(saved)) == {"rsqrt"}
