"""Bit-level qualification of the default authored FP32 conversion."""

import os

import numpy as np
import pytest

from atlas_mlir_native.families import source_family
from atlas_mlir_native.reference_eval.evaluator import Tensor, _convert


NARROW_WORDS = np.array([
    0x3F800000, 0x00000000, 0x80000000, 0x00000001, 0x00008000, 0x00008001,
    0x007FFFFF, 0x00800000, 0x3F807FFF, 0x3F808000, 0x3F808001, 0x3F818000,
    0xBF808000, 0xBF818000, 0x7F7F7FFF, 0x7F7F8000, 0xFF7FFFFF,
    0x7F800000, 0xFF800000, 0x7F800001, 0x7FC00001, 0xFF810000, 0xFFFFFFFF,
], dtype=np.uint32)

NARROW_EXPECTED = np.array([
    0x3F80, 0x0000, 0x8000, 0x0000, 0x0000, 0x0001, 0x0080, 0x0080, 0x3F80,
    0x3F80, 0x3F81, 0x3F82, 0xBF80, 0xBF82, 0x7F7F, 0x7F80, 0xFF80, 0x7F80,
    0xFF80, 0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0,
], dtype=np.uint16)


def test_narrowing_reference_includes_c10_special_values():
    row = source_family("aten.to.dtype", "f32_to_bf16")
    result = _convert(Tensor(NARROW_WORDS, "f32"), "bf16", cast_policy=row.cast[2])
    np.testing.assert_array_equal(result.raw, NARROW_EXPECTED)


@pytest.mark.skipif(not os.getenv("ATLAS_PENGUIN_ROOT") or not os.getenv("ATLAS_OOT_BIN_DIR"),
                    reason="requires pinned Penguin and Atlas tools")
def test_narrowing_authored_image_runs_full_slice_and_tail(tmp_path):
    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_at
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _cast_phase
    from atlas_mlir_native.tile_abi import TileABI

    binaries = bin_dir()
    design = deployment_design(None)
    geometry = TileABI.selected(design, binaries)
    row = source_family("aten.to.dtype", "f32_to_bf16")
    cap = 26_112
    tiles = {}
    binary = penguin_identity()["binary"]
    _, launches, traffic = _cast_phase(geometry, binaries, row, (cap + 35,), tmp_path, tiles, "test_cast")
    assert len(launches) == len(tiles) == 2
    assert tuple(key[-1] for key in tiles) == (cap, 35)
    observed = [0, 0]
    for index, (_, image, ([source], (result, status)), _, _) in enumerate(tiles.values()):
        size = cap if index == 0 else 35
        raw = np.resize(NARROW_WORDS, size).tobytes()
        expected = np.resize(NARROW_EXPECTED, size).tobytes()
        guard = bytes([0xA5]) * 32
        frame = guard + raw.ljust(source["bytes"], b"\0") + guard * ((result["bytes"] + 64) // 32)
        base = source["address"] - len(guard)
        out = result["address"] - base
        flag = status["address"] - base
        run, positive = run_at(image, base, frame, binary=binary, interlocked=True)
        assert run.halted and run.halt in ("ecall", "ebreak")
        assert positive[out:out + len(expected)] == expected
        assert positive[flag:flag + 32] == bytes(32)
        assert positive[:32] == positive[-32:] == guard
        for axis, kind in enumerate(("load", "store")):
            observed[axis] += sum(event["bytes"] for event in run.dma if event["op"] == kind)
        changed = bytearray(frame)
        changed[34] ^= 1
        retry, negative = run_at(image, base, changed, binary=binary, interlocked=True)
        assert retry.halted and retry.halt in ("ecall", "ebreak")
        assert negative[out:out + len(expected)] == b"\x81\x3f" + expected[2:]
        assert negative[flag:flag + 32] == bytes(32)
        assert negative[:32] == negative[-32:] == guard
    assert tuple(observed) == traffic
