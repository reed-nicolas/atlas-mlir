"""The tile form of the MXU1 reference returns the scalar lane's words and refuses what it refuses."""
import numpy as np
import pytest

from atlas_mlir_native.mxu1_lane import mxu1_cap448_lane, mxu1_cap448_tile

CODES = np.array([code for code in range(256) if code == 0 or 1 <= (code >> 3 & 15) <= 14
                  or (code >> 3 & 15) == 15 and (code & 7) <= 6])
SEEDS = np.array([0] + [word for word in range(65536) if 1 <= (word >> 7 & 255) <= 254])


def scalar(a, b, seeds):
    a, b, seeds = a.tolist(), b.tolist(), seeds.tolist()
    return [[mxu1_cap448_lane(row, col, seeds[m][n]) for n, col in enumerate(b)] for m, row in enumerate(a)]


def test_tile_words_equal_the_scalar_lane():
    rng = np.random.default_rng(0)
    seen = set()
    for density in (0, .03, .1, .5, 1):  # sparse rows reach short sums, cancellation, and ties
        for low, high in ((1, 15), (1, 3), (13, 15), (6, 9)):
            codes = np.append(CODES[(CODES >> 3 & 15 >= low) & (CODES >> 3 & 15 <= high)], 0)
            a, b = (np.where(rng.random((32, 32)) < density, rng.choice(codes, (32, 32)), 0) for _ in range(2))
            near = rng.integers(100, 145, (32, 32)) << 7 | rng.integers(0, 128, (32, 32))
            near |= rng.integers(0, 2, (32, 32)) << 15
            for seeds in (np.zeros((32, 32), int), rng.choice(SEEDS, (32, 32)), near):
                expected = scalar(a, b, seeds)
                assert mxu1_cap448_tile(a, b, seeds).tolist() == expected
                seen.update(word for row in expected for word in row)
    assert 0 in seen and len(seen) > 10000


def test_tile_matches_every_pair_of_codes_and_every_seed():
    a = np.zeros((len(CODES), 32), int)
    a[:, 0] = CODES
    expected = scalar(a, a, np.zeros((len(CODES),) * 2, int))
    assert mxu1_cap448_tile(a, a, np.zeros((len(CODES),) * 2, int)).tolist() == expected
    seeds = np.resize(SEEDS, (255, 256))
    for code in (0, 0x08, 0x38, 0x7e, 0xfe):
        a, b = np.full((255, 32), code), np.full((256, 32), 0x7e)
        assert mxu1_cap448_tile(a, b, seeds).tolist() == scalar(a, b, seeds)


def test_tile_normalizes_a_sum_shorter_than_eight_bits():
    # Two large products cancel, so only the aligned bits of a small one remain.
    a, b = np.zeros((len(CODES), 32), int), np.zeros((64, 32), int)
    a[:, 0], a[:, 1], a[:, 2] = 0x7e, 0xfe, CODES
    b[:, 0], b[:, 1], b[:, 2] = 0x7e, 0x7e, range(8, 72)
    seeds = np.zeros((len(CODES), 64), int)
    words = mxu1_cap448_tile(a, b, seeds)
    assert words.tolist() == scalar(a, b, seeds)
    anchor = 24
    lengths = (words[words != 0] >> 7 & 255).astype(int) - 127 - anchor + 31 + 1
    assert set(range(1, 9)) <= set(lengths.tolist())


@pytest.mark.parametrize("code", [1, 7, 0x7f, 0x80, 0xff])
def test_tile_refuses_codes_outside_the_domain(code):
    good, bad, zero = np.zeros((32, 32), int), np.zeros((32, 32), int), np.zeros((32, 32), int)
    bad[31, 31] = code
    for a, b in ((good, bad), (bad, good)):
        with pytest.raises(ValueError, match="outside positive-zero/finite-normal domain"):
            mxu1_cap448_tile(a, b, zero)


@pytest.mark.parametrize("seed", [1, 0x7f, 0x8000, 0x7f80, 0xffff])
def test_tile_refuses_seeds_outside_the_domain(seed):
    good, seeds = np.zeros((32, 32), int), np.zeros((32, 32), int)
    seeds[0, 31] = seed
    with pytest.raises(ValueError, match="finite normal BF16"):
        mxu1_cap448_tile(good, good, seeds)
