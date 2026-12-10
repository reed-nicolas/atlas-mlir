import os
from pathlib import Path

from merlin.contracts import load_design
import numpy as np
import pytest
import torch

from atlas_mlir.toolchain import bin_dir
from atlas_mlir.torchao import activate
from atlas_mlir_native.authored_quantize import QuantizerImage, compile_image
from atlas_mlir_native.reference_eval import device
from atlas_mlir_native.tile_abi import TileABI
from atlas_mlir_native.vpu_image import handoff_masks


@pytest.fixture(scope="module")
def target():
    design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
    binaries = bin_dir()
    return design, TileABI.selected(design, binaries), binaries


@pytest.fixture(scope="module")
def quantize():
    activate()
    from exporter.atlas_fx_ops import quantize_act

    return quantize_act


def replay(plan, image, ports, words, out):
    input_port, *masks = ports[0]
    codes, exponents = ports[1]
    groups = getattr(plan, "groups", 1)
    data = np.zeros((groups, plan.padded), dtype="<u2")
    data[:, :words.shape[-1]] = words
    dram = [(input_port["address"], data.tobytes())]
    dram.extend((port["address"], np.array(mask, "<u2").tobytes())
                for port, mask in zip(masks, handoff_masks() if masks else (), strict=True))
    model, _ = device.penguin()
    run = model.run_program(image, interlocked=True, trace=True, scratch=out, dram=dram,
                            dump_dram=[(p["address"], p["bytes"]) for p in (codes, exponents)])
    assert run.halted and run.halt in ("ecall", "ebreak"), (run.stop, run.error)
    codes = np.frombuffer(run.dram[0], np.uint8).reshape(groups, plan.padded)[:, :words.shape[-1]]
    exponents = np.frombuffer(run.dram[1], "<i4")[:groups]
    return codes, exponents, run


@pytest.mark.parametrize("exponent", [-127, 0, 127])
def test_static_edges_match_atlas_torchao(target, quantize, tmp_path, exponent):
    words = np.array([[0, 0x8000, 1, 0x807F, 0x3F80, 0x3F88, 0x3F98, 0x43E0, 0x43F0,
                       0x7F7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0]], dtype="<u2")
    plan = QuantizerImage(words.size, exponent, target[1].input_base)
    image, ports = compile_image(plan, *target, tmp_path / "image")
    codes, exponents, _ = replay(plan, image, ports, words, tmp_path)
    ref_codes, ref_exponent = quantize(torch.from_numpy(words).view(torch.bfloat16),
                                      "static", "tensor", "ref", exponent, "uint8")
    np.testing.assert_array_equal(codes, ref_codes.numpy())
    np.testing.assert_array_equal(exponents, [ref_exponent.item()])
