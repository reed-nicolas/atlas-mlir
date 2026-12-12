"""Source proof for leading-axis gathers with pre-launch INT64 indices."""

from dataclasses import dataclass
from math import prod

import numpy as np


TARGETS = frozenset({"aten.index.Tensor", "aten.embedding.default"})
ELEMENT_BYTES = {"bool": 1, "u8": 1, "i32": 4, "i64": 8, "f32": 4}
_MAX_DMA_ROWS = 64
_MAX_CACHED_INDICES = 131072


@dataclass(frozen=True)
class LiveGather:
    extent: int
    row_bytes: int
    count: int
    wrap_negative: bool

    @property
    def table_bytes(self):
        return self.extent * self.row_bytes

    @property
    def cached(self):
        return self.row_bytes == 4 and self.table_bytes <= 2048


def live_gather(target, table, dtype, indices, result):
    """Approve a dense leading-axis INT64 gather with a fixed launch envelope."""
    if (target not in TARGETS or dtype not in ELEMENT_BYTES or not table or not indices
            or any(type(n) is not int or n <= 0 for n in (*table, *indices))
            or (target == "aten.embedding.default" and len(table) != 2)
            or result != (*indices, *table[1:])):
        raise ValueError("live gather needs a dense leading-axis result")
    row_bytes = prod(table[1:]) * ELEMENT_BYTES[dtype]
    plan = LiveGather(table[0], row_bytes, prod(indices), target == "aten.index.Tensor")
    if (row_bytes != 4 and (not 32 <= row_bytes <= 2048 or row_bytes & (row_bytes - 1))
            or not 0 < plan.table_bytes < 1 << 28 or plan.table_bytes % 32
            or plan.count * 8 % 32 or plan.count * row_bytes % 32
            or plan.count > (_MAX_CACHED_INDICES if plan.cached else _MAX_DMA_ROWS)):
        raise ValueError("live gather exceeds its aligned table, row, or index envelope")
    return plan


def gather_map(target, input_shape, dtype, indices, result_shape):
    """Recover a bounded affine map from the actual index words."""
    if (target not in TARGETS or dtype not in ELEMENT_BYTES or not input_shape or not indices
            or not 0 < len(indices) <= len(input_shape)
            or any(type(n) is not int or n <= 0 for n in (*input_shape, *result_shape))
            or any(index.dtype != np.dtype("int64") or not index.ndim or not index.size for index in indices)
            or (target == "aten.embedding.default" and (len(input_shape) != 2 or len(indices) != 1))):
        raise ValueError("static gather needs dense typed data and nonempty INT64 indices")
    index_shape = np.broadcast_shapes(*(index.shape for index in indices))
    tail = input_shape[len(indices):]
    if (*index_shape, *tail) != result_shape or prod(index_shape) > (1 << 20):
        raise ValueError("static gather result differs from the bounded index broadcast")
    rank = len(result_shape)
    coefficients, offsets = [], []
    for dim, index in enumerate(indices):
        values = np.broadcast_to(index, index_shape)
        if np.any(values < 0) or np.any(values >= input_shape[dim]) or input_shape[dim] >= 1 << 28:
            raise ValueError("static gather index is outside the nonnegative source address domain")
        origin = int(values.flat[0])
        reconstructed = np.full(index_shape, origin, dtype=np.int64)
        slopes = [0] * rank
        for axis, extent in enumerate(index_shape):
            if extent > 1:
                slopes[axis] = int(values[tuple(int(i == axis) for i in range(values.ndim))]) - origin
                coordinate_shape = tuple(extent if i == axis else 1 for i in range(values.ndim))
                reconstructed += slopes[axis] * np.arange(extent, dtype=np.int64).reshape(coordinate_shape)
        if not np.array_equal(values, reconstructed):
            raise ValueError("static gather indices do not have an affine byte layout")
        coefficients.append(slopes)
        offsets.append(origin)
    for dim in range(len(index_shape), rank):
        coefficients.append([int(axis == dim) for axis in range(rank)])
        offsets.append(0)
    return dict(loop_rank=rank, coefficients=coefficients, offsets=offsets)


def check_gather_call(target, args, kwargs):
    from .evaluator import _arity, _tensor

    _arity(args, kwargs, 2)
    source, index = args
    indices = [index] if target == "aten.embedding.default" else index
    if not isinstance(indices, (tuple, list)) or not indices:
        raise ValueError("static gather requires leading tensor indices")
    return _tensor(source), [_tensor(value).raw for value in indices]


def authenticate_gather_rows(nodes, claims, constants):
    from .constant_rows import written_storage
    from .evaluator import _arity, _dtype, _references, _resolve, _sites, _tensor

    if not claims:
        return
    written = written_storage(nodes)
    metadata = {result["id"]: result for node in nodes for result in node.get("results", ())}
    matched = set()
    for node in nodes:
        sites = [site for site in _sites(node) if site in claims]
        if not sites:
            continue
        site, = sites
        claim = claims[site]
        target, args, kwargs = node["target"], node["args"], node["kwargs"]
        _arity(args, kwargs, 2)
        source, index = args
        index_refs = list(_references(index))
        if written.intersection(index_refs):
            raise ValueError("static gather index storage can be written")
        refs = [ref.removeprefix("value:") for ref in index_refs]
        source_ref, = _references(source)
        result, = node["results"]
        data = metadata[source_ref]
        dtype = _dtype(data["dtype"])
        resolved = _resolve(index, constants, {})
        indices = [resolved] if target == "aten.embedding.default" else resolved
        if (claim["target"] != target or claim["source"] != source_ref.removeprefix("value:")
                or claim["indices"] != refs or claim["dtype"] != dtype or _dtype(result["dtype"]) != dtype
                or not isinstance(indices, list) or not indices or len(indices) != len(refs)):
            raise ValueError("static gather operands differ from the authenticated source")
        index_words = [_tensor(value).raw for value in indices]
        mapping = gather_map(target, tuple(data["shape"]), dtype, index_words, tuple(result["shape"]))
        if mapping != claim["mapping"]:
            raise ValueError("static gather mapping differs from the authenticated source")
        matched.add(site)
    if matched != claims.keys():
        raise ValueError("static gather claim is absent from the authenticated source graph")


def authenticate_live_gathers(nodes, claims):
    """Bind the table and index edges to the original export without reading their values."""
    from .evaluator import _arity, _dtype, _references, _sites

    metadata = {result["id"]: result for node in nodes for result in node.get("results", ())}
    checked = set()
    for node in nodes:
        sites = [site for site in _sites(node) if site in claims]
        if not sites:
            continue
        site, = sites
        target, args = node["target"], node["args"]
        _arity(args, node["kwargs"], 2)
        source, index = args
        if target == "aten.index.Tensor":
            if not isinstance(index, list) or len(index) != 1:
                raise ValueError("live gather requires one leading index tensor")
            index, = index
        source_ref, = _references(source)
        index_ref, = _references(index)
        result, = node["results"]
        table, indices = metadata[source_ref], metadata[index_ref]
        dtype = _dtype(table["dtype"])
        if (claims[site] != dict(target=target, source=source_ref.removeprefix("value:"),
                                 indices=[index_ref.removeprefix("value:")], dtype=dtype)
                or _dtype(indices["dtype"]) != "i64" or _dtype(result["dtype"]) != dtype):
            raise ValueError("live gather claim differs from its authenticated source operands")
        live_gather(target, tuple(table["shape"]), dtype, tuple(indices["shape"]), tuple(result["shape"]))
        checked.add(site)
    if checked != claims.keys():
        raise ValueError("live gather claim is absent from the authenticated source graph")
