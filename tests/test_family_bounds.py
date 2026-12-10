"""Every placed VPU row against the host route on every admitted BF16 word, bit for bit.

Every word whose device and host bits differ is counted. A finite one must be within the row's (ulp, absolute) bound,
and one that differs only at zero (a signed zero, 0 ulp) must be a word the row declares.
"""
import numpy as np
import pytest

from atlas_mlir_native.families import FAMILIES, arity
from atlas_mlir_native.reference_eval import host
from atlas_mlir_native.reference_eval import placed_device as placed
from atlas_mlir_native.reference_eval.evaluator import Tensor

PLACED = [row for row in FAMILIES if row.lowered and arity(row.sequence) == 1]
MUTATIONS = {"relu": (("y", "add", ("x", 0)),)}
ADMITTED = {"relu": 32260}  # guarded domain: |x| zero or in [2**-63, 2**63]
DIFFER = {"relu": 1}  # words whose device and host bits differ


def ordered(bits):
    bits = bits.astype(np.int32)
    return np.where(bits & 0x8000, -(bits & 0x7fff), bits)


def compare(words, device_bits, host_bits):
    """Bit differences of two BF16 word arrays: counts, max ulp and absolute error, and the signed zeros as a set."""
    as_float = lambda bits: (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    a, b = as_float(device_bits), as_float(host_bits)
    finite = np.isfinite(a) & np.isfinite(b)
    differ = device_bits != host_bits
    zero = differ & ((device_bits & 0x7fff) == 0) & ((host_bits & 0x7fff) == 0)
    return dict(differ=int(np.count_nonzero(differ)), ulp=int(np.abs(ordered(device_bits) - ordered(host_bits))[finite].max(initial=0)),
                error=float(np.abs(a - b)[finite].max(initial=0.0)), flips=int(np.count_nonzero(finite & (a * b < 0))),
                nonfinite=int(np.count_nonzero(~finite & differ)),
                zeros={(tuple(int(v) for v in words[i]), int(host_bits[i]), int(device_bits[i])) for i in np.flatnonzero(zero)})


def sweep(rtl, admitted, row, sequence):
    words = np.arange(65536, dtype=np.uint32).astype(np.uint16)[:, None]
    words = admitted(lambda w: placed.evaluate_sequence(rtl, sequence, list(w.T)), words)
    got = placed.evaluate_sequence(rtl, sequence, list(words.T))
    expected = host.call(row.source, [Tensor(column, "bf16") for column in words.T], dict(row.kwargs), {}).raw
    return len(words), compare(words, got, expected)


def within(row, found):
    return (found["flips"], found["nonfinite"]) == (0, 0) and found["ulp"] <= row.bound[0] and found["error"] <= row.bound[1] \
        and found["zeros"] == set(row.declared)


@pytest.mark.parametrize("row", PLACED, ids=lambda row: row.name)
def test_row_differs_from_the_host_route_only_within_its_bound_and_declared_words(rtl, admitted, row):
    count, found = sweep(rtl, admitted, row, row.sequence)
    assert count == ADMITTED[row.name] > 0
    assert found["differ"] == DIFFER[row.name], found["differ"]
    assert within(row, found), found


@pytest.mark.parametrize("row", PLACED, ids=lambda row: row.name)
def test_seeded_mutation_fails_the_sweep(rtl, admitted, row):
    assert not within(row, sweep(rtl, admitted, row, MUTATIONS[row.name])[1])


def test_every_placed_row_has_a_bound_and_a_mutation():
    assert all(len(row.bound) == 2 and row.name in MUTATIONS and row.name in DIFFER for row in FAMILIES if row.lowered)
