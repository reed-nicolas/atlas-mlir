from dataclasses import replace

import numpy as np
import pytest

from atlas_mlir_native.families import Family, check_sequence
from atlas_mlir_native.reference_eval import device, placed_device


@pytest.fixture(scope="module")
def rtl():
    return placed_device._PenguinRtl(device.penguin()[1])


STAGED = Family("staged", plan="staged_row", axes="normalized_shape", layout="chunk_rows",
                sequence=(("y", "row_sum", ("x", 0)),))


@pytest.mark.parametrize("width", [1, 24, 33, 1025, 2049])
def test_second_sum_uses_only_logical_centered_words(rtl, width):
    row = replace(STAGED, params=("inv_n",), sequence=(
        ("sum", "row_sum", ("x", 0)), ("mean", "mul", ("sum", "inv_n")),
        ("delta", "sub", ("x", "mean")), ("sq", "mul", ("delta", "delta")),
        ("var", "row_sum", ("sq", 0)),
    ))
    words = np.random.default_rng(34).integers(0x3E00, 0x3FF0, size=(2, width), dtype=np.uint16)

    def staged_sum(input_words):
        partials = list(input_words)
        while len(partials) > 1:
            next_stage = []
            for start in range(0, len(partials), 32):
                values = partials[start:start + 32]
                tile = np.array([values + [0] * (32 - len(values))], dtype=np.uint16)
                next_stage.append(rtl.row_sum(tile)[0, 0])
            partials = next_stage
        return partials[0]

    inv_n = device.bf16_bits(np.float32(1.0 / width))
    total = np.asarray([staged_sum(group) for group in words], dtype=np.uint16)[:, None]
    means = rtl.binary("mul", total, inv_n)
    delta = rtl.binary("sub", words, means)
    squares = rtl.binary("mul", delta, delta)
    expected = np.asarray([staged_sum(group) for group in squares], dtype=np.uint16)[:, None]
    np.testing.assert_array_equal(placed_device.evaluate_sequence(rtl, row, (words,), guarded=False), expected)


@pytest.mark.parametrize("width,expected", [(1, 0xFFC1), (24, 0xFF80), (32, 0xFFC1), (64, 0xFF80)])
def test_staged_max_padding_is_independent_at_each_stage(rtl, width, expected):
    row = replace(STAGED, sequence=(("y", "row_max", ("x", 0xFF80)),))
    words = np.full((2, width), 0xFFC1, dtype=np.uint16)
    got = placed_device.evaluate_sequence(rtl, row, (words,), guarded=False)
    np.testing.assert_array_equal(got, [[expected], [expected]])


@pytest.mark.parametrize("row", [
    replace(STAGED, plan="tile", layout="flat"),
    replace(STAGED, sequence=(("y", "col_min", ("x", 0)),)),
    replace(STAGED, sequence=(("y", "row_sum", ("x", 0x10000)),)),
    replace(STAGED, sequence=(("y", "quantize_exponent", ("x", "x")), ("z", "quantize_exponent", ("x", "x")))),
])
def test_rejects_invalid_reduction_rows(row):
    with pytest.raises(ValueError):
        check_sequence(row)


def test_ordered_masks_preserve_all_words(rtl):
    words = np.arange(65536, dtype=np.uint16)
    keep = rtl.binary("min", words, 0x7FFF)
    drop = rtl.binary("min", words, 0xFFFF)
    np.testing.assert_array_equal(keep, words)
    np.testing.assert_array_equal(drop, np.full_like(words, 0xFFFF))
    np.testing.assert_array_equal(rtl.binary("max", keep, drop), words)


def test_tile_extrema_handoff_keeps_the_signed_exponent_and_clamps_pack(rtl):
    row = Family("quantize", plan="tile", axes="last2", layout="flat", sequence=(
        ("row_min", "row_min", ("x", 0)), ("min", "col_min", ("row_min", 0)),
        ("row_max", "row_max", ("x", 0)), ("max", "col_max", ("row_max", 0)),
        ("exponent", "quantize_exponent", ("min", "max")), ("codes", "pack", ("x", "exponent")),
    ))
    words = np.array([[0x7FC0, 0x8001, 0], [0xBF80, 0x3F00, 0], [0x7F80, 0xFF80, 0x3D80]], dtype=np.uint16)
    codes, exponents = placed_device.evaluate_sequence(rtl, row, (words,), guarded=False)
    np.testing.assert_array_equal(exponents, [[-141], [-8], [-12]])
    assert exponents.dtype == np.int32
    numerics = device.penguin()[1]
    expected = [numerics.to_fp8(value, scale) for value, scale in zip(words, (0, 119, 115), strict=True)]
    np.testing.assert_array_equal(codes, expected)
