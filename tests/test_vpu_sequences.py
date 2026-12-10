"""Family rows evaluate on penguin's rtl-math with the same bits as the per-target code they replace."""
import numpy as np
import pytest

from atlas_mlir_native.families import FAMILIES, SIGMOID_STEPS, arity, check_sequence, source_family
from atlas_mlir_native.reference_eval import placed_device as placed
from atlas_mlir_native.reference_eval.evaluator import Tensor

ROWS = {row.name: row for row in FAMILIES}


def test_rows_are_well_formed():
    assert ROWS["silu"].sequence == (*SIGMOID_STEPS, ("y", "mul", ("x", "s")))
    assert [arity(ROWS[name].sequence) for name in ("add", "mul", "silu")] == [2, 2, 1]
    assert source_family("aten.silu.default") is ROWS["silu"]
    assert source_family("aten.add.Scalar") is None
    check_sequence(SIGMOID_STEPS)
    for bad in [(), (("y", "div", ("x", "w")),), (("y", "exp", ("x", "w")),), (("y", "add", ("x", "z")),),
                (("y", "add", ("x", 70000)),), (("y", "mov", ("x",)),), (("y", "log2", ("x",)),),
                (("t", "relu", ("x",)), ("t", "exp", ("t",)))]:
        with pytest.raises(ValueError):
            check_sequence(bad)


def legacy_silu(rtl, bits):
    """placed_device's SiLU before the family table: sign flip, exp, add one, then divide."""
    placed._bounded(bits)
    exponential = placed._bits(rtl.unary("exp", placed._words(placed._bounded(bits ^ np.uint16(0x8000),
                                                                                 exponential=True))))
    denominator = placed._pointwise(rtl, "add", [np.asarray(0x3f80, np.uint16), exponential])
    return placed._pointwise(rtl, "div", [bits, denominator])


def test_silu_row_equals_the_legacy_sequence_on_every_admitted_word(rtl, admitted):
    words = np.arange(65536, dtype=np.uint32).astype(np.uint16)
    legacy_words = admitted(lambda w: legacy_silu(rtl, w), words)
    row_words = admitted(lambda w: placed.evaluate_sequence(rtl, ROWS["silu"].sequence, [w]), words)
    np.testing.assert_array_equal(row_words, legacy_words)
    assert legacy_words.size == 17412  # guarded SiLU domain: |x| zero or in [2**-63, 32]
    np.testing.assert_array_equal(placed.evaluate_sequence(rtl, ROWS["silu"].sequence, [legacy_words]),
                                  legacy_silu(rtl, legacy_words))


def test_output_is_the_last_steps_result(rtl):
    words = np.asarray([0x3f80, 0xc000, 0x4120, 0x0000], np.uint16)
    sigmoid = placed.evaluate_sequence(rtl, SIGMOID_STEPS, [words])
    np.testing.assert_array_equal(placed.evaluate_sequence(rtl, (*SIGMOID_STEPS, ("y", "mul", ("x", "s"))), [words]),
                                  placed._pointwise(rtl, "mul", [words, sigmoid]))
    np.testing.assert_array_equal(placed.evaluate_sequence(rtl, (*SIGMOID_STEPS, ("z", "add", ("s", 0))), [words]),
                                  sigmoid)


def test_row_targets_have_no_legacy_branch():
    sources = {row.source for row in FAMILIES if row.source}
    assert not sources & (placed._BINARY.keys() | placed._UNARY.keys())
    assert all(placed.handles(source) for source in sources)


def test_row_kwargs_admit_only_their_value(penguin_rules):
    x = Tensor(np.asarray([0x3f80, 0xc000], np.uint16), "bf16")
    w = Tensor(np.asarray([0x3f81, 0x3e00], np.uint16), "bf16")
    np.testing.assert_array_equal(placed.call("aten.add.Tensor", [x, w], {"alpha": 1}, penguin_rules).raw,
                                  placed.call("aten.add.Tensor", [x, w], {}, penguin_rules).raw)
    for target, kwargs in [("aten.add.Tensor", {"alpha": 2}), ("aten.mul.Tensor", {"alpha": 1}),
                           ("aten.silu.default", {"inplace": False})]:
        with pytest.raises(ValueError):
            placed.call(target, [x, w][:arity(source_family(target).sequence)], kwargs, penguin_rules)


def test_call_routes_row_targets_through_their_rows(rtl, penguin_rules):
    x = Tensor(np.asarray([0x3f80, 0xc000, 0x4120, 0x0000], np.uint16), "bf16")
    w = Tensor(np.asarray([0x3f81, 0x3e00, 0xc0a0, 0x3f80], np.uint16), "bf16")
    for target, args, sequence in [("aten.add.Tensor", [x, w], ROWS["add"].sequence),
                                   ("aten.mul.Tensor", [x, w], ROWS["mul"].sequence),
                                   ("aten.silu.default", [x], ROWS["silu"].sequence),
                                   ("aten.relu.default", [x], ROWS["relu"].sequence)]:
        result = placed.call(target, args, {}, penguin_rules)
        expected = placed.evaluate_sequence(rtl, sequence, [arg.raw for arg in args])
        np.testing.assert_array_equal(result.raw, expected)
        assert result.dtype == "bf16"
    np.testing.assert_array_equal(placed.call("aten.silu.default", [x], {}, penguin_rules).raw, legacy_silu(rtl, x.raw))


def test_device_sites_take_their_row_and_check_its_source(penguin_rules):
    from atlas_mlir_native.reference_eval import evaluator

    sites = {**penguin_rules, "execution": "host", "device_source_sites": {"relu": "relu"}}
    relu, add = ({"id": "source_node_1", "results": [{"id": f"value:{site}"}]} for site in ("relu", "add"))
    assert evaluator._device_site_rules(relu, sites, "aten.relu.default")["execution"] == "device"
    assert evaluator._device_site_rules(add, sites, "aten.add.Tensor") is None
    with pytest.raises(ValueError, match="differs from family row"):
        evaluator._device_site_rules(relu, sites, "aten.add.Tensor")
    with pytest.raises(ValueError, match="not in the source graph"):
        evaluator.evaluate([{"id": "x", "op": "placeholder"}], {}, {}, sites)
