"""Recognize a decomposed BF16 RMSNorm in the exporter's own trace, independently of capture.

A capture may bind ``(x.float() * rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(bfloat16)``
as one ``aten.rms_norm.default`` site, and its authenticated receipt lists, for each such site, the
names of the exporter nodes it replaced, cast back first. The exporter's trace still holds the seven
decomposed operations. This module verifies the chain ending at that listed cast itself, requires its
nodes to be exactly the listed ones, and replaces them with the one ``aten.rms_norm.default`` node they
compute, so the reference evaluates the claimed site with its own placement rules. A chain that is
not claimed is never rewritten, and a claimed site without a listed, verified chain refuses.
"""
from __future__ import annotations

from collections import defaultdict

from .evaluator import _dtype, _references

RMS_NORM_TARGET = "aten.rms_norm.default"
_CASTS = {"aten.to.dtype", "aten._to_copy.default"}
_ASSERT = "aten._assert_tensor_metadata.default"


def _ref(value):
    if isinstance(value, dict) and set(value) in ({"value_id"}, {"node_id"}):
        return value.get("value_id", value.get("node_id"))
    return None


def _single(node):
    results = node.get("results") or ()
    if len(results) != 1 or node.get("result_container"):
        return None
    return results[0]


def _cast(node, dtype):
    """The tensor a cast reads if ``node`` only converts it to ``dtype``, else None."""
    if node.get("op") != "call_function" or node.get("target") not in _CASTS:
        return None
    args, kwargs, result = node.get("args", ()), node.get("kwargs", {}), _single(node)
    if result is None or _dtype(result["dtype"]) != dtype:
        return None
    if node["target"] == "aten.to.dtype":
        if len(args) != 2 or kwargs or not isinstance(args[1], dict) or args[1].get("kind") != "dtype":
            return None
        declared = args[1]["value"]
    else:
        allowed = {"dtype": "dtype", "layout": "layout", "device": "device"}
        if len(args) != 1 or set(kwargs) - set(allowed) or "dtype" not in kwargs:
            return None
        if any(value is not None and (not isinstance(value, dict) or value.get("kind") != allowed[name])
               for name, value in kwargs.items()):
            return None
        if (kwargs.get("layout") or {"value": "strided"})["value"] != "strided" or (
                kwargs.get("device") or {"value": "cpu"})["value"] != "cpu":
            return None
        declared = kwargs["dtype"]["value"]
    if _dtype(declared) != dtype:
        return None
    return _ref(args[0])


def _chain(cast_back, by_value, users, meta):
    """Verify the seven nodes ending at ``cast_back``; return (x, width, eps, nodes) or None."""
    normalized = by_value.get(_cast(cast_back, "bf16"))
    if normalized is None or normalized.get("target") != "aten.mul.Tensor" or normalized.get("kwargs"):
        return None
    args = normalized.get("args", ())
    result = _single(normalized)
    if len(args) != 2 or result is None or _dtype(result["dtype"]) != "f32":
        return None
    asserts = [user for user in users[result["id"]] if user is not cast_back]
    if any(user.get("target") != _ASSERT or users[user["id"]] for user in asserts):
        return None
    for wide_ref, inverse_ref in (args, args[::-1]):
        wide, inverse = by_value.get(_ref(wide_ref)), by_value.get(_ref(inverse_ref))
        if wide is None or inverse is None or inverse.get("target") != "aten.rsqrt.default":
            continue
        x = _cast(wide, "f32")
        if x is None or x not in meta or _dtype(meta[x]["dtype"]) != "bf16":
            continue
        shape = meta[x]["shape"]
        if not shape or not all(type(size) is int and size > 0 for size in shape):
            continue
        shifted = by_value.get(_ref((inverse.get("args") or [None])[0]))
        if (len(inverse.get("args", ())) != 1 or inverse.get("kwargs") or shifted is None
                or shifted.get("target") != "aten.add.Tensor" or shifted.get("kwargs")
                or len(shifted.get("args", ())) != 2 or type(shifted["args"][1]) not in (int, float)):
            continue
        mean = by_value.get(_ref(shifted["args"][0]))
        if (mean is None or mean.get("target") != "aten.mean.dim" or mean.get("kwargs")
                or len(mean.get("args", ())) != 3 or mean["args"][2] is not True
                or [axis % len(shape) for axis in mean["args"][1]] != [len(shape) - 1]):
            continue
        square = by_value.get(_ref(mean["args"][0]))
        if (square is None or square.get("target") != "aten.pow.Tensor_Scalar" or square.get("kwargs")
                or len(square["args"]) != 2 or _ref(square["args"][0]) != _single(wide)["id"]
                or type(square["args"][1]) is not int or square["args"][1] != 2):
            continue
        chain = (square, mean, shifted, inverse)
        values = [_single(node) for node in (wide, *chain)]
        if any(value is None or _dtype(value["dtype"]) != "f32" for value in values):
            continue
        if {id(user) for user in users[values[0]["id"]]} != {id(square), id(normalized)}:
            continue
        if any([id(user) for user in users[value["id"]]] != [id(after)]
               for value, after in zip(values[1:], (*chain[1:], normalized))):
            continue
        if list(_single(cast_back)["shape"]) != list(shape):
            continue
        return x, shape[-1], float(shifted["args"][1]), [wide, *chain, normalized, *asserts, cast_back]
    return None


def fuse_claimed_rms_norms(nodes, claimed, sources):
    """Replace, in place, each verified decomposed chain that ``sources`` lists for a claimed site."""
    present = {result.get("id", "").removeprefix("value:") for node in nodes for result in node.get("results") or ()}
    present.update(node["id"] for node in nodes)
    wanted = {site for site in claimed if site.startswith("rms_norm_default") and site not in present}
    if not wanted:
        return {}
    by_value, users, meta, by_id = {}, defaultdict(list), {}, {}
    for node in nodes:
        by_id.setdefault(node["id"], node)
        for ref in set(_references((node.get("args", ()), node.get("kwargs", {})))):
            users[ref].append(node)
        for result in node.get("results") or ():
            by_value[result["id"]] = node
            meta[result["id"]] = result
        if _single(node) is not None:
            by_value.setdefault(node["id"], node)
    replacements, sites = {}, {}
    for site in sorted(wanted):
        listed = (sources or {}).get(site)
        cast_back = by_id.get(listed[0]) if isinstance(listed, list) and listed else None
        match = None
        if cast_back is not None and cast_back.get("op") == "call_function" and cast_back.get("target") in _CASTS:
            match = _chain(cast_back, by_value, users, meta)
        if match is None or sorted(node["id"] for node in match[3]) != sorted(listed):
            continue
        x, width, epsilon, chain = match
        value_id = "value:" + site
        fused = {"id": site, "op": "call_function", "target": RMS_NORM_TARGET,
                 "args": [{"value_id": x}, [width], None, epsilon], "kwargs": {},
                 "results": [{**_single(cast_back), "id": value_id}],
                 "decomposed_source": [node["id"] for node in chain]}
        replacements[_single(cast_back)["id"]] = value_id
        replacements[cast_back["id"]] = value_id
        for node in chain[:-1]:
            replacements[id(node)] = None
        replacements[id(cast_back)] = fused
        sites[site] = fused["decomposed_source"]
    if set(sites) != wanted:
        missing = sorted(wanted - set(sites))
        raise ValueError(f"claimed RMSNorm site has no verified decomposed source chain: {missing}")

    def rename(value):
        if isinstance(value, dict):
            ref = _ref(value)
            if ref is not None and ref in replacements:
                return {"value_id": replacements[ref]}
            return value if value.get("kind") else {key: rename(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rename(item) for item in value]
        if isinstance(value, tuple):
            return tuple(rename(item) for item in value)
        return value

    rewritten = []
    for node in nodes:
        if id(node) in replacements:
            if replacements[id(node)] is not None:
                rewritten.append(replacements[id(node)])
            continue
        if "args" in node or "kwargs" in node:
            node = {**node, "args": rename(node.get("args", [])), "kwargs": rename(node.get("kwargs", {}))}
        rewritten.append(node)
    nodes[:] = rewritten
    return sites
