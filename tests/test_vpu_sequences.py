"""Family rows: well-formed sequences, row-first dispatch in placed_device, and device-placed source sites."""
import numpy as np
import pytest

from atlas_mlir_native.families import FAMILIES, Family, SIGMOID_STEPS, source_family
from atlas_mlir_native.reference_eval import placed_device as placed
from atlas_mlir_native.reference_eval.evaluator import Tensor

ROWS = {row.name: row for row in FAMILIES}


def test_rows_are_well_formed():
    assert ROWS["silu"].sequence == (*SIGMOID_STEPS, ("y", "mul", ("x", "s")))
    assert [len(ROWS[name].inputs) for name in ("add", "mul", "silu")] == [2, 2, 1]
    assert source_family("aten.silu.default") is ROWS["silu"]
    assert source_family("aten.add.Scalar") is None
    assert Family("sigmoid", sequence=SIGMOID_STEPS).inputs == ("x",)
    for bad in [(("y", "div", ("x", "w")),), (("y", "exp", ("x", "w")),), (("y", "add", ("x", "z")),),
                (("y", "add", ("x", 70000)),), (("y", "mov", ("x",)),), (("y", "log2", ("x",)),),
                (("t", "relu", ("x",)), ("t", "exp", ("t",)))]:
        with pytest.raises(ValueError):
            Family("invalid", sequence=bad)


def test_output_is_the_last_steps_result(rtl):
    words = np.asarray([0x3f80, 0xc000, 0x4120, 0x0000], np.uint16)
    sigmoid = placed.evaluate_sequence(rtl, Family("sigmoid", sequence=SIGMOID_STEPS), [words])
    np.testing.assert_array_equal(placed.evaluate_sequence(rtl, ROWS["silu"], [words]),
                                  placed._pointwise(rtl, "mul", [words, sigmoid]))
    np.testing.assert_array_equal(placed.evaluate_sequence(rtl, Family("sigmoid_add", sequence=(*SIGMOID_STEPS, ("z", "add", ("s", 0)))), [words]),
                                  sigmoid)


def test_row_targets_leave_the_per_target_maps():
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
            placed.call(target, [x, w][:len(source_family(target).inputs)], kwargs, penguin_rules)


def test_call_routes_row_targets_through_their_rows(rtl, penguin_rules):
    x = Tensor(np.asarray([0x3f80, 0xc000, 0x4120, 0x0000], np.uint16), "bf16")
    w = Tensor(np.asarray([0x3f81, 0x3e00, 0xc0a0, 0x3f80], np.uint16), "bf16")
    for target, args, row in [("aten.add.Tensor", [x, w], ROWS["add"]),
                                   ("aten.mul.Tensor", [x, w], ROWS["mul"]),
                                   ("aten.silu.default", [x], ROWS["silu"]),
                                   ("aten.relu.default", [x], ROWS["relu"])]:
        result = placed.call(target, args, {}, penguin_rules)
        expected = placed.evaluate_sequence(rtl, row, [arg.raw for arg in args])
        np.testing.assert_array_equal(result.raw, expected)
        assert result.dtype == "bf16"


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
