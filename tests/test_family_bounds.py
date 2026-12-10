"""Every placed VPU row against the host route, bit for bit.

Unary rows run every admitted BF16 word. Binary rows run the admitted pairs of 1,048,576 seeded word pairs, of every word
with +0.0 and -0.0 on either side, and of every word with its negation. Every word whose device and host bits differ is
counted. A finite one must be within the row's (ulp, absolute) bound, and one that differs only at zero (a signed zero,
0 ulp) must be a word the row declares.
"""
import numpy as np
import pytest

from atlas_mlir_native.families import FAMILIES, GELU_C1, GELU_NEG_2C0, ONE, SIGMOID_STEPS, arity
from atlas_mlir_native.reference_eval import host
from atlas_mlir_native.reference_eval import placed_device as placed
from atlas_mlir_native.reference_eval.evaluator import Tensor

PLACED = [row for row in FAMILIES if row.lowered]
MUTATIONS = {"relu": (("y", "add", ("x", 0)),), "add": (("y", "sub", ("x", "w")),), "sub": (("y", "add", ("x", "w")),), "min": (("y", "max", ("x", "w")),), "max": (("y", "min", ("x", "w")),), "mul": (("y", "add", ("x", "w")),),
             "silu": (*SIGMOID_STEPS, ("y", "mul", ("s", "s"))),
             "sigmoid": (("n", "mul", ("x", ONE)), *SIGMOID_STEPS[1:]),
             "gelu_tanh": tuple(("i", "add", ("x", 0)) if step[0] == "i" else step
                                for step in {row.name: row for row in FAMILIES}["gelu_tanh"].sequence)}
# Rows whose host route needs the deploy's host math supplier: the sweep compares with the float64 source formula,
# rounded to nearest-even BF16, within the given ulp, and lanes/scaffold receipts/gelu-candidates-bits.txt records the
# host-route sweep behind `bound` (receipts/sigmoid-sweep.txt for sigmoid, receipts/gelu-clamp-candidate.txt for the
# clamped GELU). GELU's 13,029 ulp is its clamped tail below x = -6.7, where the formula rounds to 0 and the device
# gives about x * 1.3e-14.
EXACT = {"sigmoid": (2, lambda x: 1 / (1 + np.exp(-x))),
         "gelu_tanh": (13029, lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3))))}
# Guarded domain: each operand is zero or has magnitude in [2**-63, 2**63], and the result is finite normal or zero.
ADMITTED = {"relu": 32260, "add": 414884, "sub": 414884, "min": 414884, "max": 414884, "mul": 414884, "silu": 17412, "gelu_tanh": 10394, "sigmoid": 17412}
DIFFER = {"relu": 1, "add": 41322, "sub": 41350, "min": 3, "max": 3, "mul": 0, "silu": 1405, "gelu_tanh": 3792, "sigmoid": 1201}  # words whose device and host bits differ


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
    every = np.arange(65536, dtype=np.uint32).astype(np.uint16)
    if arity(row.sequence) == 1:
        words = every[:, None]
    else:
        zeros = np.repeat(np.array([0, 0x8000], np.uint16), 65536)
        words = np.concatenate([np.random.default_rng(20261209).integers(0, 65536, (1 << 20, 2), dtype=np.uint32).astype(np.uint16),
                                np.stack([zeros, np.tile(every, 2)], 1), np.stack([np.tile(every, 2), zeros], 1),
                                np.stack([every, every ^ 0x8000], 1)])
        words = words[placed._domain(words).all(axis=1)]  # the operand guard first, so the bisection stays shallow
    words = admitted(lambda w: placed.evaluate_sequence(rtl, sequence, list(w.T)), words)
    got = placed.evaluate_sequence(rtl, sequence, list(words.T))
    if row.name in EXACT:
        exact = np.float32(EXACT[row.name][1]((words[:, 0].astype(np.uint32) << 16).view(np.float32).astype(np.float64)))
        bits = exact.view(np.uint32)
        expected = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    else:
        kwargs = {name: value for name, value, _ in row.kwargs}
        expected = host.call(row.source, [Tensor(column, "bf16") for column in words.T], kwargs, {}).raw
    return len(words), compare(words, got, expected)


def within(row, found):
    ulp = EXACT[row.name][0] if row.name in EXACT else row.bound[0]
    return (found["flips"], found["nonfinite"]) == (0, 0) and found["ulp"] <= ulp and found["error"] <= row.bound[1] \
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


def bf16(value):
    bits = int(np.float32(value).view(np.uint32))
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def test_row_constants_are_the_source_constants_rounded_to_bf16():
    # model2MLIR builds sqrt(2 / pi) and 0.044715 as float32 constants (decompositions.py:552-553).
    root = np.float32(np.sqrt(np.float32(2 / np.pi)))
    assert (ONE, GELU_C1, GELU_NEG_2C0) == (bf16(1.0), bf16(np.float32(0.044715)), bf16(np.float32(-2) * root))
