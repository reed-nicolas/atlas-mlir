import copy

import pytest

from atlas_mlir_native.reference_eval.rms_norm_sites import fuse_claimed_rms_norms


SOURCES = {"rms_norm_default": ["to_1", "check", "mul", "rsqrt", "add", "mean", "pow_1", "to"]}


def _value(name, dtype, shape=(2, 8)):
    return {"id": "value:" + name, "dtype": dtype, "shape": list(shape), "device": "cpu", "storage_offset": 0}


def _call(name, target, args, dtype, shape=(2, 8), kwargs=None):
    return {"id": name, "op": "call_function", "target": target, "args": args, "kwargs": kwargs or {},
            "results": [_value(name, dtype, shape)]}


def _ref(name):
    return {"value_id": "value:" + name}


def _trace(exponent=2, axis=-1, extra_reader=False, input_dtype="bfloat16"):
    nodes = [
        {"id": "x", "op": "placeholder", "target": "x", "input_kind": "USER_INPUT", "results": [_value("x", input_dtype)]},
        {"id": "w", "op": "placeholder", "target": "w", "input_kind": "PARAMETER", "results": [_value("w", "bfloat16", (8,))]},
        _call("to", "aten.to.dtype", [_ref("x"), {"kind": "dtype", "value": "torch.float32"}], "float32"),
        _call("pow_1", "aten.pow.Tensor_Scalar", [_ref("to"), exponent], "float32"),
        _call("mean", "aten.mean.dim", [_ref("pow_1"), [axis], True], "float32", (2, 1)),
        _call("add", "aten.add.Tensor", [_ref("mean"), 1e-05], "float32", (2, 1)),
        _call("rsqrt", "aten.rsqrt.default", [_ref("add")], "float32", (2, 1)),
        _call("mul", "aten.mul.Tensor", [_ref("to"), _ref("rsqrt")], "float32"),
        {"id": "check", "op": "call_function", "target": "aten._assert_tensor_metadata.default",
         "args": [_ref("mul")], "kwargs": {}, "results": []},
        _call("to_1", "aten.to.dtype", [_ref("mul"), {"kind": "dtype", "value": "torch.bfloat16"}], "bfloat16"),
        _call("mul_1", "aten.mul.Tensor", [_ref("w"), _ref("to_1")], "bfloat16"),
    ]
    if extra_reader:
        nodes.append(_call("neg", "aten.neg.default", [_ref("to")], "float32"))
    nodes.append({"id": "__source_output__", "op": "output", "target": "output", "args": [[_ref("mul_1")]]})
    return nodes


def test_claimed_chain_becomes_one_unweighted_rms_norm():
    nodes = _trace()
    sites = fuse_claimed_rms_norms(nodes, {"rms_norm_default": "torch-default-x86-f32-inner-mean-v1"}, SOURCES)
    assert sites == {"rms_norm_default": ["to", "pow_1", "mean", "add", "rsqrt", "mul", "check", "to_1"]}
    assert [node["id"] for node in nodes] == ["x", "w", "rms_norm_default", "mul_1", "__source_output__"]
    fused = nodes[2]
    assert fused["target"] == "aten.rms_norm.default"
    assert fused["args"] == [{"value_id": "value:x"}, [8], None, 1e-05]
    assert fused["results"][0]["id"] == "value:rms_norm_default" and fused["results"][0]["dtype"] == "bfloat16"
    assert nodes[3]["args"] == [_ref("w"), {"value_id": "value:rms_norm_default"}]


def test_unclaimed_chain_is_unchanged():
    nodes = _trace()
    before = copy.deepcopy(nodes)
    assert fuse_claimed_rms_norms(nodes, {"mean": "torch-default-x86-f32-inner-mean-v1"}, SOURCES) == {}
    assert nodes == before


@pytest.mark.parametrize("variant", [{"exponent": 3}, {"axis": 0}, {"extra_reader": True},
                                     {"input_dtype": "float32"}])
def test_claimed_site_without_exact_chain_refuses(variant):
    nodes = _trace(**variant)
    with pytest.raises(ValueError, match="no verified decomposed source chain"):
        fuse_claimed_rms_norms(nodes, {"rms_norm_default": "rms_norm"}, SOURCES)


def test_site_binds_by_lineage_not_position():
    native = {"id": "rms_norm_default", "op": "call_function", "target": "aten.rms_norm.default",
              "args": [_ref("x"), [8], None, 1e-05], "kwargs": {},
              "results": [_value("rms_norm_default", "bfloat16")]}
    nodes = _trace()
    nodes.insert(2, native)
    sites = fuse_claimed_rms_norms(nodes, {"rms_norm_default": "a", "rms_norm_default_1": "a"},
                                   {"rms_norm_default_1": SOURCES["rms_norm_default"]})
    assert list(sites) == ["rms_norm_default_1"]
    assert [node["id"] for node in nodes][:4] == ["x", "w", "rms_norm_default", "rms_norm_default_1"]


@pytest.mark.parametrize("sources", [{}, {"rms_norm_default": ["to_1", "mul", "rsqrt", "add", "mean", "pow_1", "to"]},
                                     {"rms_norm_default": ["mul_1"]}])
def test_claimed_site_without_matching_lineage_refuses(sources):
    nodes = _trace()
    with pytest.raises(ValueError, match="no verified decomposed source chain"):
        fuse_claimed_rms_norms(nodes, {"rms_norm_default": "rms_norm"}, sources)


def _norm(suffix, source, axis=(-1,)):
    n = {name: name + suffix for name in ("to", "pow_1", "mean", "add", "rsqrt", "mul", "check", "to_1")}
    return n, [
        _call(n["to"], "aten.to.dtype", [_ref(source), {"kind": "dtype", "value": "torch.float32"}], "float32"),
        _call(n["pow_1"], "aten.pow.Tensor_Scalar", [_ref(n["to"]), 2], "float32"),
        _call(n["mean"], "aten.mean.dim", [_ref(n["pow_1"]), list(axis) if axis else axis, True], "float32", (2, 1)),
        _call(n["add"], "aten.add.Tensor", [_ref(n["mean"]), 1e-05], "float32", (2, 1)),
        _call(n["rsqrt"], "aten.rsqrt.default", [_ref(n["add"])], "float32", (2, 1)),
        _call(n["mul"], "aten.mul.Tensor", [_ref(n["to"]), _ref(n["rsqrt"])], "float32"),
        {"id": n["check"], "op": "call_function", "target": "aten._assert_tensor_metadata.default",
         "args": [_ref(n["mul"])], "kwargs": {}, "results": []},
        _call(n["to_1"], "aten.to.dtype", [_ref(n["mul"]), {"kind": "dtype", "value": "torch.bfloat16"}], "bfloat16"),
    ]


def _listed(names):
    return [names[name] for name in ("to_1", "check", "mul", "rsqrt", "add", "mean", "pow_1", "to")]


def test_chained_norms_read_the_fused_value():
    first, first_nodes = _norm("A", "x")
    second, second_nodes = _norm("B", first["to_1"])
    nodes = [{"id": "x", "op": "placeholder", "target": "x", "input_kind": "USER_INPUT",
              "results": [_value("x", "bfloat16")]}, *first_nodes, *second_nodes,
             {"id": "__source_output__", "op": "output", "target": "output", "args": [[_ref(second["to_1"])]]}]
    sources = {"rms_norm_default": _listed(first), "rms_norm_default_1": _listed(second)}
    fuse_claimed_rms_norms(nodes, {"rms_norm_default": "a", "rms_norm_default_1": "a"}, sources)
    assert [node["id"] for node in nodes] == ["x", "rms_norm_default", "rms_norm_default_1", "__source_output__"]
    assert nodes[2]["args"][0] == {"value_id": "value:rms_norm_default"}
    assert nodes[3]["args"] == [[{"value_id": "value:rms_norm_default_1"}]]


def test_whole_tensor_mean_refuses():
    names, chain = _norm("", "x", axis=None)
    nodes = [{"id": "x", "op": "placeholder", "target": "x", "input_kind": "USER_INPUT",
              "results": [_value("x", "bfloat16")]}, *chain]
    with pytest.raises(ValueError, match="no verified decomposed source chain"):
        fuse_claimed_rms_norms(nodes, {"rms_norm_default": "a"}, {"rms_norm_default": _listed(names)})
