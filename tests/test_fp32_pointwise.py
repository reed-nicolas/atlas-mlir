"""Check source provenance, placement, and exact pointwise arithmetic."""

import numpy as np
import pytest
import torch

from atlas_mlir_native.authored_capture import _cast_sites, _fp32_binary_sites, _reduction_candidates
from atlas_mlir_native.families import FP32_ADD, FP32_MUL, FP32_SQUARE
from atlas_mlir_native.reference_eval.evaluator import check_fp32_binary_source


class Products(torch.nn.Module):
    def forward(self, x, scale, weight):
        residual = x.float()
        product = residual * scale
        weighted = weight * product.float()
        return residual, product, weighted, weighted.bfloat16()


def test_fp32_products_keep_source_casts_and_readers():
    args = (torch.ones(1, 3, 8), torch.ones(1, 3, 1), torch.ones(8, dtype=torch.bfloat16))
    saved = torch.export.export(Products(), args)
    sites = _fp32_binary_sites(saved)
    assert sites == {
        "mul": dict(family="fp32_mul", contiguous=True, operands=["to", "scale"], types=["f32", "f32"],
                    maps=((0, 1, 2), (0, 1, None))),
        "mul_1": dict(family="fp32_mul", contiguous=True, operands=["weight", "to_1"], types=["bf16", "f32"],
                      maps=((2,), (0, 1, 2))),
    }
    assert not _cast_sites(saved)["to_2"]["operand_single_use"]


@pytest.mark.parametrize("types,shapes", [
    (("f32", "f32"), ((1, 3, 8), (1, 1, 8))),
    (("bf16", "f32"), ((3, 1), (1, 3, 8))),
    (("bf16", "f32"), ((1, 3, 8), (1, 3, 1))),
])
def test_fp32_product_rejects_other_axes_and_types(types, shapes):
    node = dict(target=FP32_MUL.source, results=[dict(dtype="f32", shape=(1, 3, 8))])
    with pytest.raises(ValueError, match="static operand maps"):
        check_fp32_binary_source(FP32_MUL, node, tuple(zip(types, shapes)))


def test_products_decline_unproved_nan_order():
    for width, expected in ((7, {"mul"}), (17, set()), (31, set())):
        args = (torch.ones(1, 2, width), torch.ones(1, 2, 1), torch.ones(width, dtype=torch.bfloat16))
        assert set(_fp32_binary_sites(torch.export.export(Products(), args))) == expected


def _place(saved, args, tmp_path, sites):
    from m2m.api import _convert_exported_program

    from atlas_mlir_native.mixed_authored import AuthoredSource
    from atlas_mlir_native.model_import import decompositions

    casts = _cast_sites(saved)
    names = {name for item in sites.values() for name in item["operands"]}
    names.update(casts)
    names.update(item["operand"] for item in casts.values())
    result = _convert_exported_program(saved, args, conv_lowering=None, decompositions=decompositions(),
                                       source_results=tuple((name, 0) for name in sorted(names)))
    path = tmp_path / "source.mlir"
    path.write_text(result.mlir_text)

    from atlas_mlir.deploy_authored import deployment_design

    class Selection:
        design = deployment_design(None)
        onchip = False
        optional = {}
        excluded = set()

        def allows(self, *args, **kwargs):
            return True

    receipt = dict(atlas=dict(calls=[], fp32_binary_sites=sites, fp32_cast_sites=casts))
    return AuthoredSource(path, arguments=(), values=(), receipt=receipt, image_selection=Selection())


def test_fp32_product_placement(tmp_path):
    args = (torch.ones(1, 3, 8), torch.ones(1, 3, 1), torch.ones(8, dtype=torch.bfloat16))
    saved = torch.export.export(Products(), args)
    adapter = _place(saved, args, tmp_path, _fp32_binary_sites(saved))
    first, second, cast = [command for command in adapter.commands if command["target"] == "device"]
    assert first["op"] == second["op"] == "vpu.fp32_mul"
    assert first["reads"] == ["arg0", "arg1"]
    assert second["reads"] == ["arg2", *first["writes"]]
    assert cast["reads"] == second["writes"]
    assert not adapter.fp32_casts

    from atlas_mlir_native.mixed_authored import _fp32_binary_match

    sites = adapter.fp32_binary_sites
    for command, name in ((first, "mul"), (second, "mul_1")):
        op = adapter.nodes[command["key"]]
        proof = sites[name].pop("contiguous")
        assert _fp32_binary_match(op, sites, adapter.source_results) is None
        sites[name]["contiguous"] = False
        assert _fp32_binary_match(op, sites, adapter.source_results) is None
        sites[name]["contiguous"] = proof
        assert _fp32_binary_match(op, sites, adapter.source_results) is not None
    sites["mul"]["maps"] = ((0, 1, 2), (0, None, 2))
    assert _fp32_binary_match(adapter.nodes[first["key"]], sites, adapter.source_results) is None
    sites["mul_1"]["operands"][1] = "to"
    assert _fp32_binary_match(adapter.nodes[second["key"]], sites, adapter.source_results) is None


@pytest.mark.parametrize("row,widths", [(FP32_MUL, (4, 4)), (FP32_MUL, (2, 4)),
                                        (FP32_SQUARE, (4,)), (FP32_ADD, (4, 4))])
def test_fp32_pointwise_on_device(tmp_path, row, widths):
    from pathlib import Path

    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.fp32_image import compile_image
    from atlas_mlir_native.reference_eval import host, placed_device
    from atlas_mlir_native.reference_eval.evaluator import Tensor
    from atlas_mlir_native.tile_abi import TileABI

    design, binaries = deployment_design(None), bin_dir()
    geometry = TileABI.selected(design, binaries)
    tiles = 5 if widths[0] == 2 else 1 if row == FP32_ADD else 3
    image, (inputs, outputs) = compile_image(
        row, geometry, tiles, widths, design, binaries, tmp_path / row.name, full_domain=True)
    identity = penguin_identity()
    binary = Path(identity["binary"])
    count = outputs[0]["bytes"] // 4
    words = np.resize(np.array([0x3f800000, 1, 3, 0x007fffff, 0x80000000, 0x7f800000,
                                0x3f800001, 0x3f800003, 0x7f7fffff], dtype="<u4"), count)
    scale = np.resize(np.array([1., .5, .5, .5, 1., -1., 1.5, 1.5, 2.], dtype="<f4"), count)
    rng = np.random.default_rng(23)
    words[32:] = rng.integers(0, 1 << 32, count - 32, dtype=np.uint32)
    scale.view("<u4")[32:] = rng.integers(0, 1 << 32, count - 32, dtype=np.uint32) & 0xff7fffff
    if row == FP32_ADD:
        scale.fill(1e-5)
    if row == FP32_SQUARE:
        words[1:4] = [0x1a000000, 0x1a000001, 0x1a800000]
    words[12:22] = [0x7fc12345, 0xff812345, 0x7f800000, 0xff800000, 0, 0x80000000,
                    0x3f800000, 0xbf800000, 0x80000001, 0x00800000]
    if row != FP32_SQUARE:
        scale.view("<u4")[12:22] = [0x3f800000, 0, 0, 0x7f800000, 0xff800000, 0x80000000,
                                    0x7fc50000, 0xff810000, 0x3f000000, 0x3f000000]
        words[22:26] = [0x80000000, 0x3f800000, 0x3f800001, 0xff800000]
        scale.view("<u4")[22:26] = [0, 0x33800000, 0x33800000, 0x7f800000]

    rules = dict(reference_model_revision=identity["revision"], numerics="rtl", source_family=row.name,
                 fp32_full_domain=True)
    for changed in (False, True):
        if changed:
            words.view("u1")[0] ^= 1
        data = (words,) if row == FP32_SQUARE else (words, scale.view("<u4"))
        if widths[0] == 2:
            data = ((scale.view("<u4") >> 16).astype("<u2"), words)
        args = [Tensor(a, "bf16" if a.itemsize == 2 else "f32") for a in data]
        cpu = [torch.from_numpy(a).view(torch.bfloat16 if a.itemsize == 2 else torch.float32) for a in data]
        if row == FP32_SQUARE:
            args.append(2)
            expected = cpu[0].pow(2)
        elif row == FP32_ADD:
            expected = cpu[0] + cpu[1]
        else:
            expected = cpu[0] * cpu[1]
        golden = expected.numpy().tobytes()
        with np.errstate(all="ignore"):
            assert host._binary(row.source, args, {}, {}).raw.tobytes() == golden
        run = run_program(image, binary=binary, scratch=tmp_path, interlocked=True,
                          dram=[(p["address"], a.tobytes()) for p, a in zip(inputs, data, strict=True)],
                          dump_dram=[(p["address"], p["bytes"]) for p in outputs])
        assert run.halted
        assert run.dram == [golden, bytes(32)]
        assert placed_device.call(row.source, args, {}, rules).raw.tobytes() == golden
        if changed:
            assert golden != original
        else:
            original = golden


class BroadcastProducts(torch.nn.Module):
    def forward(self, x, scale, weight):
        return x * scale, weight * x


class TransposedProduct(torch.nn.Module):
    def forward(self, x, scale):
        return x.transpose(-2, -1) * scale


def test_transposed_product_stays_on_host(tmp_path):
    args = torch.ones(1, 8, 16), torch.ones(1, 16, 1)
    saved = torch.export.export(TransposedProduct(), args)
    sites = _fp32_binary_sites(saved)
    assert not sites
    assert not _place(saved, args, tmp_path, sites).fp32_binaries


def test_transposed_product_nan_words():
    from atlas_mlir.exactness.penguin_model import penguin_identity
    from atlas_mlir_native.reference_eval import host, placed_device
    from atlas_mlir_native.reference_eval.evaluator import Tensor

    x, scale = torch.empty(1, 8, 16), torch.empty(1, 16, 1)
    x.view(torch.uint32).numpy().fill(0xff810456)
    scale.view(torch.uint32).numpy().fill(0x7fc22222)
    fx = torch.export.export(TransposedProduct(), (x, scale)).module()
    expected = fx(x, scale).view(torch.uint32).numpy()
    assert expected[0, 0, 0] == 0xffc10456
    args = [Tensor(t.view(torch.uint32).numpy(), "f32") for t in (x.transpose(-2, -1), scale)]
    actual = host._binary(FP32_MUL.source, args, {}, {}).raw
    assert actual[0, 0, 0] == expected[0, 0, 0]
    with np.errstate(invalid="ignore"):
        fallback = np.multiply(x.transpose(-2, -1).numpy(), scale.numpy())
    assert actual.tobytes() == fallback.tobytes()
    rules = dict(reference_model_revision=penguin_identity()["revision"], numerics="rtl",
                 source_family=FP32_MUL.name, fp32_full_domain=True)
    with pytest.raises(ValueError, match="contiguous"):
        placed_device.call(FP32_MUL.source, args, {}, rules)
    scale[..., 1:, :].fill_(1)
    assert host._binary(FP32_MUL.source, args, {}, {}).raw.tobytes() == fx(x, scale).numpy().tobytes()


def test_products_require_contiguous_broadcast_inputs():
    args = torch.ones(1, 16, 8), torch.ones(1, 16, 2)[..., :1], torch.ones(16, dtype=torch.bfloat16)[::2]
    saved = torch.export.export(BroadcastProducts(), args)
    assert not _fp32_binary_sites(saved)


@pytest.mark.parametrize("feature", [False, True])
@pytest.mark.parametrize("width", [8, 64])
def test_broadcast_nan_words(tmp_path, feature, width):
    from pathlib import Path

    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.fp32_image import compile_image
    from atlas_mlir_native.reference_eval import host, placed_device
    from atlas_mlir_native.reference_eval.evaluator import Tensor
    from atlas_mlir_native.tile_abi import TileABI

    assert torch.backends.cpu.get_cpu_capability() == "DEFAULT"
    design, binaries = deployment_design(None), bin_dir()
    geometry = TileABI.selected(design, binaries)
    identity = penguin_identity()
    widths = (2, 4) if feature else (4, 4)
    image, (inputs, outputs) = compile_image(
        FP32_MUL, geometry, 1, widths, design, binaries, tmp_path / "mul", full_domain=True, row_width=width)
    x = torch.empty(1, outputs[0]["bytes"] // (4 * width), width)
    scale = torch.empty(*x.shape[:-1], 1)
    weight = torch.empty(width, dtype=torch.bfloat16)
    fx = torch.export.export(BroadcastProducts(), (x, scale, weight)).module()
    rules = dict(reference_model_revision=identity["revision"], numerics="rtl", source_family=FP32_MUL.name,
                 fp32_full_domain=True)
    for first, second in ((0x7fc10123, 0xff810456), (0xff810456, 0x7fc10123)):
        x.view(torch.uint32).numpy().flat[:] = [first] * width + [second] * width
        scale.view(torch.uint32).numpy().flat[:] = [0x7fc22222, 0x7fc22222, 0xff830456, 0xff830456,
                                                    second, first, first, second]
        weight.view(torch.uint16).numpy().flat[:] = [second >> 16] * (width // 2) + [first >> 16] * (width // 2)
        golden = fx(x, scale, weight)[int(feature)].numpy().tobytes()
        operands = (weight, x) if feature else (x, scale)
        args = [Tensor(t.view(torch.uint16 if t.element_size() == 2 else torch.uint32).numpy(),
                       "bf16" if t.element_size() == 2 else "f32") for t in operands]
        data = [np.broadcast_to(a.raw, x.shape).tobytes() for a in args]
        run = run_program(image, binary=Path(identity["binary"]), scratch=tmp_path, interlocked=True,
                          dram=[(p["address"], a) for p, a in zip(inputs, data, strict=True)],
                          dump_dram=[(p["address"], p["bytes"]) for p in outputs])
        assert run.halted and run.dram == [golden, bytes(32)]
        assert placed_device.call(FP32_MUL.source, args, {}, rules).raw.tobytes() == golden
        assert host._binary(FP32_MUL.source, args, {}, {}).raw.tobytes() == golden


class ScalarRows(torch.nn.Module):
    def forward(self, x):
        return x.pow(2), x + 1e-5, x.pow(3), torch.add(x, 1e-5, alpha=2)


def test_square_and_private_add(tmp_path):
    args = (torch.ones(1, 3, 1),)
    saved = torch.export.export(ScalarRows(), args)
    sites = _fp32_binary_sites(saved)
    assert sites == {
        "pow_1": dict(family="fp32_square", operands=["x"], types=["f32"], maps=((0, 1, 2),)),
        "add": dict(family="fp32_add", operands=["x"], types=["f32", "f32"],
                    maps=((0, 1, 2), ()), literal=0x3727c5ac),
    }
    assert not _fp32_binary_sites(saved, covered=set(sites))
    adapter = _place(saved, args, tmp_path, sites)
    square, add = [command for command in adapter.commands if command["target"] == "device"]
    assert (square["op"], add["op"]) == ("vpu.fp32_square", "vpu.fp32_add")
    assert square["reads"] == add["reads"] == ["arg0"]
    assert adapter.fp32_layout(adapter.nodes[add["key"]])["literal"] == 0x3727c5ac


def test_square_and_literal_require_exact_imported_values(tmp_path):
    from xdsl.dialects.func import ReturnOp

    from atlas_mlir_native.mixed_authored import _fp32_binary_match

    args = (torch.ones(1, 3, 1),)
    saved = torch.export.export(ScalarRows(), args)
    sites = _fp32_binary_sites(saved)
    adapter = _place(saved, args, tmp_path, sites)
    square, add = [adapter.nodes[c["key"]] for c in adapter.commands if c["target"] == "device"]
    compute = square.body.block.first_op
    compute.operands = square.body.block.args
    assert _fp32_binary_match(square, sites, adapter.source_results) is None
    sites["add"]["literal"] ^= 1
    assert _fp32_binary_match(add, sites, adapter.source_results) is None
    sites["add"]["literal"] ^= 1
    splat = add.inputs[1]
    for value in (splat, splat.owner.input):
        extra = ReturnOp(value)
        assert _fp32_binary_match(add, sites, adapter.source_results) is None
        extra.erase()
        assert _fp32_binary_match(add, sites, adapter.source_results) is not None


def test_fp32_source_claims_bind_the_exponent_and_literal_bits():
    from atlas_mlir_native.reference_eval.evaluator import Tensor, _device_site_rules

    x = Tensor(np.zeros(5, dtype=np.uint32), "f32")
    node = dict(target=FP32_SQUARE.source, args=[{"value_id": "value:x"}, 2], kwargs={},
                results=[dict(id="value:y", shape=[5], dtype="f32")])
    rules = dict(device_source_sites={"y": "fp32_square"})
    assert _device_site_rules(node, rules, [x, 2], {}, {}, {})["source_family"] == "fp32_square"
    for exponent in (2., 3, True):
        node["args"][1] = exponent
        with pytest.raises(ValueError, match="FP32 square"):
            _device_site_rules(node, rules, [x, exponent], {}, {}, {})
    node.update(target=FP32_ADD.source, kwargs={"alpha": 1})
    claim = dict(operand=1, dtype="f32", bits=0x3727c5ac)
    rules.update(device_source_sites={"y": "fp32_add"}, device_source_operand_maps={"y": [[0], []]},
                 device_source_literals={"y": claim})

    def check(literal):
        node["args"][1] = literal
        return _device_site_rules(node, rules, [x, literal], node["kwargs"], {}, {})

    assert check(1e-5)["source_family"] == "fp32_add"
    for value in (1e-6, float("nan"), float("inf"), 1e40):
        with pytest.raises(ValueError):
            check(value)
    claim["bits"] ^= 1
    with pytest.raises(ValueError, match="literal"):
        check(1e-5)


def test_open_reduction_keeps_residual_and_folds_only_private_cast(tmp_path):
    class Open(torch.nn.Module):
        def forward(self, x, weight):
            residual = x.float()
            mean = residual.pow(2).mean(-1, keepdim=True)
            scale = torch.rsqrt(mean + 1e-5)
            product = residual * scale
            return residual, (weight * product.float()).bfloat16()

    args = (torch.ones(1, 3, 8), torch.ones(8, dtype=torch.bfloat16))
    saved = torch.export.export(Open(), args)
    assert not _reduction_candidates(saved, finite_softmax=set())
    sites = _fp32_binary_sites(saved)
    adapter = _place(saved, args, tmp_path, sites)
    selected = [c for c in adapter.commands if c["target"] == "device"]
    assert [c["op"] for c in selected] == ["vpu.fp32_square", "vpu.fp32_add", "vpu.fp32_mul", "vpu.fp32_mul"]
    assert selected[0]["reads"] == selected[2]["reads"][:1] == ["arg0"]
    assert selected[3]["reads"] == ["arg1", *selected[2]["writes"]]
    assert list(adapter.fp32_casts) == [adapter.nodes[selected[3]["key"]]]


def test_merlin_can_decline_the_declared_forms(tmp_path, monkeypatch):
    from merlin.compiler.placement import automatic

    select = automatic.apply_patterns
    offered = []

    def decline(block, design, regions, fusion, **kwargs):
        offered.extend(region["mapping"] for region in regions)
        return select(block, design, regions, {}, **kwargs)

    monkeypatch.setattr(automatic, "apply_patterns", decline)
    for module, args in [(Products(), (torch.ones(1, 3, 8), torch.ones(1, 3, 1), torch.ones(8, dtype=torch.bfloat16))),
                         (ScalarRows(), (torch.ones(1, 3, 1),))]:
        saved = torch.export.export(module, args)
        adapter = _place(saved, args, tmp_path, _fp32_binary_sites(saved))
        assert not adapter.fp32_binaries
    assert sorted(offered) == ["fp32_add", "fp32_mul", "fp32_mul", "fp32_square"]
