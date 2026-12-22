"""Bind a frozen atlas-torchao export to authored tiles and vector operations."""

from collections import Counter
from dataclasses import replace
from functools import wraps
import json
import math
import operator
import os
from pathlib import Path
import subprocess
import sys

import torch
from safetensors.torch import load_file

from m2m.api import convert
from m2m.bundle import write_manifest, write_program
from m2m.contract_tile import tile
from m2m.ir.decompositions import DecompResult, _bin_build, _elementwise, _splat_scalar, decompose_mul_tensor
from m2m.quantize.authored import AuthoredRule, rewrite
from merlin.compiler.quantization.rows import RowQuantizer
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.interface.tiles import RECIPE_SET, reference_recipe, source_tiles
from merlin.oot.repository import hooks
from merlin.oot.repository.quantization import schemes_for
from xdsl.dialects.arith import MulfOp

from atlas_mlir.exactness.goldens import resolve_unit
from atlas_mlir.export_intake import load_saved_program
from atlas_mlir.torchao import source_root
from . import mxu1_capture, vector_capture
from .export_loader import _fixtures, _json, _member, _tensors, load_export

FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
_WINDOWS = (torch.ops.aten.im2col.default, torch.ops.aten.permute.default, torch.ops.aten.reshape.default)
_HEAD_SCALE = "Atlas live readout requires a normal BF16 scale"
_READOUT = "Atlas matrix readout requires finite normal BF16 or zero"
_RESTORE = "Atlas matrix restoration requires finite normal BF16 or zero"


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _bytes(value):
    return value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _tile_identity(design, unit):
    if unit == "mxu1":
        return mxu1_capture.register_tile(design)
    _require(unit == "mxu0", "unknown matrix unit")
    from m2m.contract_tile import register_implementation
    from merlin.testgen.workload.tile_references import tile_result
    from .tile_reference import ordered_fp8_tile

    recipe = reference_recipe(design, "mxu0_matmul")
    pins = (design.name, recipe["mapping"], design.sha256, recipe["contract_sha256"])
    register_implementation(*pins, ordered_fp8_tile, fake=tile_result((32, 32), BF16))
    return pins


def _check_bf16(node):
    value = node.args[0].meta["val"]
    if value.dtype != BF16 or value.device.type != "cpu" or value.ndim < 2 or any(n <= 0 for n in value.shape):
        return "requires a nonempty CPU BF16 tensor of rank two or more"


def panels(value):
    """Split (..., K) into row-major 32 by 32 panels, zero-padding the row and column tails."""
    matrix = value.reshape(-1, value.shape[-1])
    rows, depth = matrix.shape
    matrix = torch.nn.functional.pad(matrix, (0, -depth % 32, 0, -rows % 32))
    return tuple(part.contiguous() for row in matrix.split(32, 0) for part in row.split(32, 1))


def _matrix(parts, width):
    count = -(-width // 32)
    return torch.cat([torch.cat(parts[i:i + count], 1) for i in range(0, len(parts), count)], 0)


def assemble(parts, shape):
    """Invert panels for a logical (..., N) tensor."""
    *leading, width = shape
    return _matrix(parts, width)[:math.prod(leading), :width].reshape(shape)


def output_ports(value, authored):
    """Overlay a logical result on the authored output panels. Their padded tails are layout, not results."""
    *leading, width = value.shape
    full = _matrix(authored, width).clone()
    full[:math.prod(leading), :width] = value.reshape(-1, width)
    return panels(full)


def _pack(x, mode, reduce, rule, static_exp, code_dtype, tag="", rows=32, *, headroom):
    if mode == "dynamic":
        *leading, m, k = x.shape
        heads = math.prod(leading)
        # Each head takes whole tiles. A padded zero has no exponent, and its code is cropped.
        whole = x if m % 32 == k % 32 == 0 else torch.nn.functional.pad(x, (0, -k % 32, 0, -m % 32))
        tiles = _split(whole)
        # The host takes the integer maximum of each head's tile exponents and subtracts the design's headroom.
        # A head with no finite value scales by one.
        peak = _join([vector_capture.peak_exponent(tile) for tile in tiles], 0).reshape(heads, -1).amax(1, True)
        # -133 is the least BF16 exponent, so the clamp only keeps an absent peak from wrapping.
        exponent = (peak.clamp(-133) - headroom) * (peak != vector_capture.ABSENT)
        scales = [exponent[head:head + 1] for head in range(heads)] if heads > 1 else [exponent]
        codes = [vector_capture.pack_scaled(tile, scales[n * heads // len(tiles)]) for n, tile in enumerate(tiles)]
        codes = _crop(codes, whole.shape)
        for dim, size in ((len(leading), m), (len(leading) + 1, k)):
            if size != whole.shape[dim]:
                codes = torch.ops.aten.slice.Tensor(codes, dim, 0, size)
        return codes, exponent.reshape(*leading, 1, 1)

    def pack(matrix):
        # quantize_act rounds to BF16 before E4M3 encoding, including FP32 layers.
        if matrix.dtype == torch.float32:
            matrix = torch.ops.aten._to_copy.default(matrix, dtype=BF16)
        return vector_capture.pack_fp8(matrix, static_exp + 127)

    if isinstance(x, tuple):
        codes = tuple(pack(panel) for panel in x)
    elif x.ndim == 2:
        codes = pack(x)
    else:
        codes = _crop([pack(part) for part in _split(x)], x.shape)
    return codes, torch.full((), static_exp, dtype=torch.int32)


def _relu(x):
    # Like the pack, the sign clear sees a matrix and keeps the exported shape.
    return vector_capture.relu_bf16(x) if x.ndim == 2 else vector_capture.relu_bf16(
        x.reshape(-1, x.shape[-1])).reshape(x.shape)


def _panel_relu(x):
    return _crop([vector_capture.relu_bf16(panel) for panel in _split(x)], x.shape)


def pack_rule(scale, headroom):
    """Keep live per-head reductions intact, and panelize only fixed scales."""
    def check(node):
        if node.args[1] == "dynamic":
            if (node.args[2:5] != ("head", "ref", None) or node.args[5] not in ("uint8", "float8_e4m3fn")
                    or node.kwargs):
                return "requires reference per-head dynamic E4M3 quantization"
            if reason := _check_bf16(node):
                return reason
            shape = node.args[0].meta["val"].shape
            if any(n <= 0 for n in shape) or len(shape) < 2:
                return "requires nonempty heads"
            return None
        if (node.args[1] != "static" or type(node.args[4]) is not int
                or not scale["exponent"][0] <= node.args[4] <= scale["exponent"][1]
                or node.args[5] not in ("uint8", "float8_e4m3fn")):
            return "requires a static E8M0 exponent and E4M3 codes"
        value = node.args[0].meta["val"]
        if (value.dtype not in (BF16, torch.float32) or value.device.type != "cpu"
                or value.ndim < 2 or any(n <= 0 for n in value.shape)):
            return "requires a nonempty CPU BF16 or FP32 tensor of rank two or more"

    @wraps(_pack)
    def pack(*args, **kwargs):
        return _pack(*args, headroom=headroom, **kwargs)

    return AuthoredRule(torch.ops.atlas.quantize_act.default, pack, check, "atlas.pack_fp8", (FP8, torch.int32))


def _is_pack(node):
    return getattr(node.target, "__wrapped__", None) is _pack


def _join(parts, dim):
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim)


def _split(x):
    """The traced form of panels, for a value computed inside the program."""
    if x.ndim != 2:
        x = x.reshape(-1, x.shape[-1])
    height, depth = x.shape
    if height % 32 or depth % 32:
        x = torch.nn.functional.pad(x, (0, -depth % 32, 0, -height % 32))
    height, depth = x.shape
    return tuple(row if depth == 32 else torch.ops.aten.slice.Tensor(row, 1, k, k + 32)
                 for row in (x if height == 32 else x[m:m + 32] for m in range(0, height, 32))
                 for k in range(0, depth, 32))


def _crop(parts, shape):
    """The traced form of assemble."""
    *leading, width = shape
    height, count = math.prod(leading), -(-width // 32)
    result = _join([_join(parts[i:i + count], 1) for i in range(0, len(parts), count)], 0)
    if result.shape[0] != height:
        result = torch.ops.aten.slice.Tensor(result, 0, 0, height)
    if result.shape[1] != width:
        result = torch.ops.aten.slice.Tensor(result, 1, 0, width)
    return result if len(leading) == 1 else result.reshape(*leading, width)


class _HostPanels(torch.nn.Module):
    """Run a pointwise row program on the padded panels of a logical host value.

    Padded lanes are layout, and sigmoid makes them nonzero. They never reach a
    logical lane. A crop drops them, and a contraction meets padded columns with
    zero weight columns and crops its padded rows.
    """

    def __init__(self, rows, shape, split, join, cast=False):
        super().__init__()
        self.rows, self.shape, self.split, self.join, self.cast = rows, shape, split, join, cast

    def forward(self, x, *args, **kwargs):
        if self.cast:  # An FP32 softmax runs on BF16 between casts.
            x = torch.ops.aten._to_copy.default(x, dtype=BF16)
        y = self.rows(_split(x) if self.split else x, *args, **kwargs)
        y = _crop(y, self.shape) if self.join else y
        return torch.ops.aten._to_copy.default(y, dtype=torch.float32) if self.cast else y


class HeadProduct(torch.nn.Module):
    """Batched NT products with one live scale restore after the last K tile."""

    def __init__(self, identity):
        super().__init__()
        self.identity = identity

    def forward(self, left, sl, right, sr, pop_shift=0):
        *batch, rows, depth = left.shape
        columns = right.shape[-2]
        # Each head takes whole tiles. A zero code adds nothing to a product.
        left, right = (x if x.shape[-1] % 32 == x.shape[-2] % 32 == 0 else torch.nn.functional.pad(
            x, (0, -x.shape[-1] % 32, 0, -x.shape[-2] % 32)) for x in (left, right))
        m, k = left.shape[-2:]
        n = right.shape[-2]
        a, b = _split(left), _split(right)
        out = []
        depth = k // 32
        for head in range(math.prod(batch)):
            for i in range(m // 32):
                for j in range(n // 32):
                    partial = None
                    for p in range(depth):
                        x = a[(head * (m // 32) + i) * depth + p]
                        y = b[(head * (n // 32) + j) * depth + p]
                        partial = tile(x, y, *self.identity, partial)
                    out.append(partial)
        raw = _crop(out, (*batch, m, n))
        exponent = sl + sr
        torch._assert_async(((exponent >= -126) & (exponent <= 127)).all(), _HEAD_SCALE)
        factor = torch.ops.aten.view.dtype((exponent + 127) * (1 << 23), torch.float32)
        scales = _split(torch.ops.aten._to_copy.default(factor, dtype=BF16).expand(*batch, m, n))
        restored = _crop([panel * scale for panel, scale in zip(out, scales, strict=True)], (*batch, m, n))
        normal = torch.isfinite(restored) & (restored.abs() >= torch.finfo(BF16).smallest_normal)
        torch._assert_async(torch.where(raw == 0, restored == 0, normal).all(), _RESTORE)
        for dim, size, whole in ((len(batch), rows, m), (len(batch) + 1, columns, n)):
            if size != whole:
                restored = torch.ops.aten.slice.Tensor(restored, dim, 0, size)
        return torch.ops.aten._to_copy.default(restored, dtype=torch.float32)


def _head_check(node):
    left, sl, right, sr, *shift = node.args
    a, b = (v.meta["val"] for v in (left, right))
    if (a.ndim < 2 or b.ndim != a.ndim or a.shape[:-2] != b.shape[:-2] or a.shape[-1] != b.shape[-1]
            or any(n <= 0 for n in (*a.shape[-2:], b.shape[-2]))
            or any(v.dtype not in (torch.uint8, FP8) or v.device.type != "cpu" for v in (a, b))
            or node.kwargs or shift not in ([], [0])):
        return "requires batched E4M3 operands with no pop shift"
    if any(v.meta["val"].dtype != torch.int32 or tuple(v.meta["val"].shape) not in ((), (*a.shape[:-2], 1, 1))
           for v in (sl, sr)):
        return "requires scalar or per-head int32 exponents"


class FrozenLinear(torch.nn.Module):
    def __init__(self, identity, weight, shifts, panel_bias=None, shape=None):
        super().__init__()
        self.identity, self.shifts = identity, shifts
        # The activation's logical shape. Row and column tails are zero panels, cropped after readout.
        self.shape, self.channels = shape, weight.shape[0]
        weight = torch.nn.functional.pad(weight, (0, -weight.shape[1] % 32, 0, -weight.shape[0] % 32))
        self.depth = weight.shape[1]
        self.output_panels = False
        for n in range(0, weight.shape[0], 32):
            if panel_bias is not None:
                self.register_buffer(f"bias_{n}", _bias_panel(panel_bias, n))
            for k in range(0, self.depth, 32):
                self.register_buffer(f"w_{n}_{k}", weight[n:n + 32, k:k + 32].contiguous().view(FP8))

    def forward(self, codes, exp, weight, weight_exp, bias, dtype, fmt):
        rows = []
        count = self.depth // 32
        if not isinstance(codes, tuple):
            codes = _split(codes)
        for row in (codes[i:i + count] for i in range(0, len(codes), count)):
            panels = dict(zip(range(0, self.depth, 32), row, strict=True))
            columns = []
            for j, shift in enumerate(self.shifts):
                partial = None
                for k, panel in panels.items():
                    partial = tile(panel, getattr(self, f"w_{32 * j}_{k}"), *self.identity, partial)
                raw_normal = torch.isfinite(partial) & (partial.abs() >= torch.finfo(BF16).smallest_normal)
                torch._assert_async(torch.where(partial == 0, True, raw_normal).all(), _READOUT)
                restored = partial * (2.0 ** shift)
                normal = torch.isfinite(restored) & (restored.abs() >= torch.finfo(BF16).smallest_normal)
                torch._assert_async(torch.where(partial == 0, restored == 0, normal).all(), _RESTORE)
                if (panel := getattr(self, f"bias_{32 * j}", None)) is not None:
                    restored = vector_capture.bias_bf16(restored, panel)
                columns.append(restored)
            rows.append(columns)
        if self.output_panels:
            return tuple(panel for columns in rows for panel in columns)
        if self.shape is None:
            result = _join([_join(columns, 1) for columns in rows], 0)
        else:
            result = _crop([panel for columns in rows for panel in columns], (*self.shape[:-1], self.channels))
        if dtype == "float32":
            return torch.ops.aten._to_copy.default(result, dtype=torch.float32)
        return result if bias is None else vector_capture.bias_bf16(result, bias)


class FrozenConv2d(FrozenLinear):
    """The exporter already unfolded NCHW to a matrix of windows before PACK."""

    def forward(self, codes, exp, weight, weight_exp, bias, dtype, fmt, batch, height, width):
        rows, depth = codes.shape
        if rows % 32 or depth % 32:
            codes = torch.nn.functional.pad(codes, (0, -depth % 32, 0, -rows % 32))
        result = super().forward(codes, exp, weight, weight_exp, None, dtype, fmt)
        if rows % 32:
            result = result[:rows]
        if self.channels % 32:
            result = torch.ops.aten.slice.Tensor(result, 1, 0, self.channels)
        return result.reshape(batch, height, width, self.channels).permute(0, 3, 1, 2)


def _single(shape, channels):
    return tuple(shape[:-1]) == (32,) and channels == 32


def _bias_panel(bias, n):
    panel = bias[n:n + 32]
    return torch.nn.functional.pad(panel, (0, 32 - len(panel)))


def _producer(codes, exponent):
    _require(codes.target is exponent.target is operator.getitem and codes.args[1] == 0
             and exponent.args == (codes.args[0], 1), "codes and exponent must share one quantizer")
    return codes.args[0]


def _check_window(node, matrix, name, site):
    shape, window = site["weight_shape"], site["conv"]
    n, k = site["weight"]["codes_shape"]
    _require(matrix.target is torch.ops.aten.reshape.default, f"{name}: expected flattened windows")
    permute = matrix.args[0]
    _require(permute.target is torch.ops.aten.permute.default and permute.args[1] == [0, 2, 1],
             f"{name}: expected windows in batch and spatial order")
    unfold = permute.args[0]
    geometry = tuple(window[key] for key in ("kernel_size", "dilation", "padding", "stride"))
    _require(unfold.target is torch.ops.aten.im2col.default and unfold.args[1:] == geometry,
             f"{name}: inconsistent im2col policy")
    batch, channels, h, width = unfold.args[0].meta["val"].shape
    spatial = [(size + 2 * p - d * (length - 1) - 1) // step + 1
               for size, length, d, p, step in zip((h, width), *geometry, strict=True)]
    _require(shape == [n, channels, *geometry[0]] and k == math.prod(shape[1:])
             and node.args[7:] == (batch, *spatial) and matrix.meta["val"].shape == (batch * math.prod(spatial), k),
             f"{name}: inconsistent convolution geometry")


class CaptureRefusal(ValueError):
    """An authored rule declined the export before binding any parameters."""


def _rule(node):
    return node.meta.get("m2m_authored_annotation", {}).get("rule")


def _panel_rows():
    """Rules that run on any padded BF16 panels. A row reduction spells its logical rows over them."""
    from .row_capture import ACTIVATIONS

    return (*ACTIVATIONS.values(), *_REDUCTIONS)


def _panel_paths(model):
    """Find whole input and output grids carried through private chains of panel rows."""
    def path(node):
        chain = []
        while _rule(node) in _panel_rows() and node.args[0].meta["val"].dtype == BF16 and len(node.users) == 1:
            chain.append(node)
            node, = node.users
        return node, chain

    tiled = set()
    inputs = [n for n in model.graph.nodes if n.op == "placeholder"]
    if len(inputs) == 1:
        arg, = inputs
        paths = [path(n) for n in arg.users if n.target != "_guards_fn"]
        if paths and all(_rule(end) == "atlas.pack_fp8" and end.args[1] == "static" for end, _ in paths):
            tiled.add(arg)
            for _, chain in paths:
                tiled.update(chain)
    window = any(_rule(n) == "atlas.qconv2d" for n in model.graph.nodes)
    for node in model.graph.nodes:
        if _rule(node) == "atlas.qlinear" and node.args[5] == "bfloat16" and len(node.users) == 1:
            end, chain = path(next(iter(node.users)))
            if end.op == "output" and len(end.args[0]) == 1:
                # Window replay checks the logical result inside the last host region.
                shape = node.meta["val"].shape
                if window and math.prod(shape[:-1]) <= 32 and shape[-1] <= 32:
                    continue
                tiled.add(node)
                tiled.update(chain)
    return tiled


class _ExportQuantizer(RowQuantizer):
    def validate(self, model):
        from .row_capture import ACTIVATIONS

        super().validate(model)
        for node in model.graph.nodes:
            report = node.meta.get("m2m_authored_annotation")
            if report and report["status"] == "refused":
                raise CaptureRefusal(f"{node.name} ({report['rule']}): {report['reason']}")
            if report and (node.target in ACTIVATIONS or report["rule"] in _REDUCTIONS):
                # Pointwise activations take any panels, and row reductions spell their rows over panels.
                # Only softmax casts at its FP32 boundary.
                x = node.args[0].meta["val"]
                if (x.dtype != BF16 and (report["rule"] != "softmax" or x.dtype != torch.float32)
                        or x.ndim < 2 or x.shape[-1] < 2):
                    raise CaptureRefusal(f"{node.name} ({report['rule']}): requires BF16 of rank two or more "
                                         f"and two or more lanes, not {x.dtype} {tuple(x.shape)}")

_REDUCTIONS = ("rms_norm", "layer_norm", "softmax")

_REDUCTIONS = ("rms_norm", "layer_norm", "softmax")


def _host_panels(model, tiled, digest):
    """Place each other panel row on the padded panels of its logical host value.

    A chain keeps its panels into the next panel row or a PACK, and otherwise
    crops them back. A row reduction that is not on one complete BF16 tile is spelled
    over its panels. A PACK read only by linears packs each panel of any other
    logical value. Return the source sites that split a logical input, the
    source sites that keep their panels, and the spelled sites.
    """
    from .row_capture import Spell

    kept, split, spelled = {}, set(), set()
    window = any(_rule(n) == "atlas.qconv2d" for n in model.graph.nodes)
    for node in model.graph.nodes:
        if window and node.target is _relu and _rule(node.args[0]) is None:
            # A following PACK already distributes the clamp onto its own panels.
            if len(node.users) != 1 or _rule(next(iter(node.users))) != "atlas.pack_fp8":
                node.target = _panel_relu
                split.add(node.meta["m2m_authored_annotation"]["site"])
            continue
        if node.op != "call_module" or _rule(node) not in _panel_rows():
            continue
        shape = tuple(node.args[0].meta["val"].shape)
        cast = node.args[0].meta["val"].dtype != BF16
        if shape == (32, 32) and not cast:
            continue
        site = node.meta["m2m_authored_annotation"]["site"]
        rows = model.get_submodule(node.target)
        if _rule(node) in _REDUCTIONS:
            spell = Spell(_rule(node), digest, shape[-1])
            rows = type(rows)(spell, rows.rms) if hasattr(rows, "rms") else type(rows)(spell)
            setattr(model, node.target, rows)
            spelled.add(site)
        if node in tiled:
            continue
        user = next(iter(node.users)) if len(node.users) == 1 else None
        keep = user is not None and not cast and (_rule(user) in _panel_rows()
                                     or _rule(user) == "atlas.pack_fp8" and user.args[1] == "static")
        if node.args[0] not in kept:
            split.add(site)
        if keep:
            kept[node] = site
        setattr(model, node.target, _HostPanels(rows, shape, site in split, not keep, cast))
    for node in list(model.graph.nodes):
        x = node.args[0] if _is_pack(node) else None
        if (x is None or x in tiled or x in kept or tuple(x.meta["val"].shape) == (32, 32)
                or any(_rule(u) != "atlas.qlinear" for item in node.users for u in item.users)):
            continue
        # Window panelization distributes the ReLU and its PACK together after reload.
        if window and x.target is _relu:
            continue
        with model.graph.inserting_before(node):
            parts = model.graph.call_function(_split, (x,))
        parts.meta["custom"] = node.meta["custom"]
        node.update_arg(0, parts)
        site = kept[node] = node.meta["m2m_authored_annotation"]["site"]
        split.add(site)
    return split, set(kept.values()), spelled


def quantizer(design, source, bundle, bindings, selected=None):
    scale = design.reduction_policy(mxu1_capture.MAPPING)["scale"]
    policy, fx = (bundle.metadata[k] for k in ("policy", "fx_policy"))
    prefix = source._atlas_export_prefix
    frozen = load_file(bundle.export_dir / "model.safetensors")
    operand_policy = policy["operand"]
    _require(all(policy.get(k) and policy[k] == fx.get(k) for k in ("operand", "scale", "accumulate"))
             and operand_policy["dtype"] == "f8E4M3" and operand_policy["finite_max"] == 448
             and operand_policy["rounding"] == "rne" and operand_policy["subnormal_flush"]
             and operand_policy["saturate"] and not operand_policy["signed_zero"]
             and policy["scale"]["encoding"] == "e8m0_exponent_int32"
             and policy["accumulate"]["readout"] == "bf16", "inconsistent numerical policy")

    def check(node):
        if node.args[0].meta["val"].ndim < 2:
            return "requires an activation matrix"
        if node.args[5:] == ("float32", "atlas_e4m3") and node.args[4] is None and not node.kwargs:
            return None
        if node.args[5:] != ("bfloat16", "atlas_e4m3") or node.kwargs:
            return "requires an E4M3 linear with BF16 readout"

    def check_conv(node):
        if node.args[5:7] != ("bfloat16", "atlas_e4m3") or node.kwargs or len(node.args) != 10:
            return "requires an E4M3 convolution with BF16 readout"
        if any(type(d) is not int or d <= 0 for d in node.args[7:]):
            return "requires static positive convolution dimensions"

    def bind(node):
        conv = node.target is torch.ops.atlas.qconv2d.default
        codes, exp, w, e, bias = node.args[:5]
        pack = _producer(codes, exp)
        _require(_is_pack(pack) and pack.args[1] == "static", "missing admitted static quantizer")
        name = w.target.removeprefix(prefix).rsplit(".", 1)[0]
        unit = resolve_unit(policy, name, (selected or {}).get(name))
        if node.args[5] == "float32":
            result = design.software["mappings"][unit + "_matmul"]["result"]
            _require(result["conversion"] == "widen_bf16" and result["application"]["dtype"] == "fp32.raw",
                     "missing BF16 readout widening")
        site, other = policy["sites"][name], fx["sites"].get(name, {})
        # The exporter enriches the advisory pack plan after inspecting the FX producers.
        _require({k: v for k, v in site.items() if k != "pack_plan"} ==
                 {k: v for k, v in other.items() if k != "pack_plan"}, f"{name}: inconsistent site policy")
        activation, weight_policy = site["activation"], site["weight"]
        n, k = weight_policy["codes_shape"]
        granularity = "per_panel(32,partial_tail)" if n % 32 else "per_panel(32)"
        shift = pack.args[4]
        calibrated = frozen[activation["tensor"]]
        _require(site["kind"] == ("conv2d" if conv else "linear") and site["status"] == "quantized"
                 and weight_policy["granularity"] == granularity and weight_policy["panel_rows"] == 32
                 and activation["mode"] == "static" and activation["source"] == "static_calib"
                 and activation["tensor"] == f"{name}.input_scale_exp"
                 and activation["exp"] == shift and activation["e8m0_code"] == shift + 127
                 and calibrated.dtype == torch.int32 and calibrated.shape == () and calibrated.item() == shift,
                 f"{name}: inconsistent frozen recipe")

        def operand(arg, key, dtype, shape):
            _require(arg.op == "get_attr" and arg.target == prefix + key, f"{name}: wrong operand {key}")
            value = source.state_dict[arg.target]
            _require(value.dtype == frozen[key].dtype == dtype and value.shape == frozen[key].shape == shape
                     and _bytes(value) == _bytes(frozen[key]), f"{name}: changed frozen operand {key}")
            return value

        shape = tuple(codes.meta["val"].shape)
        _require(n > 0 and shape[-1] == k, "expected the policy contraction depth")
        if conv:
            _require(sum((s.get("weight") or {}).get("codes") == weight_policy["codes"]
                         for s in policy["sites"].values()) == 1, f"{name}: ambiguous weight policy")
            _check_window(node, pack.args[0], name, site)
        weight = operand(w, weight_policy["codes"], torch.uint8, (n, k))
        scales = operand(e, weight_policy["scale_exp"], torch.int32, (n, 1)).flatten()
        if conv:
            magnitude = weight & 127
            _require(torch.all((weight == 0) | ((magnitude >= 8) & (magnitude < 127))), "invalid E4M3 weight")
        _require((bias is None) == (site.get("bias") is None), f"{name}: missing bias evidence")
        bias_value = None if bias is None else operand(bias, site["bias"]["tensor"], BF16, (n,))
        shifts = [shift + x for x in scales[::32].tolist()]
        code_range = {"min": min(shifts) - shift + 127, "max": max(shifts) - shift + 127}
        low, high = scale["exponent"]
        _require(torch.all(scales == scales[::32].repeat_interleave(32)[:n])
                 and torch.all((scales >= low) & (scales <= high))
                 and weight_policy["e8m0_code_range"] == code_range
                 and all(scale["sum"][0] <= s <= scale["sum"][1] for s in shifts), f"{name}: invalid panel exponent")
        bindings[node.name] = dict(site=name, unit=unit, codes=w.target, exponent=e.target,
                                   bias=bias.target if bias is not None else None, activation=shift, shifts=shifts)
        identity = _tile_identity(design, unit)
        if conv:
            return FrozenConv2d(identity, weight, shifts, bias_value)
        # One complete tile adds its bias whole. Otherwise each output panel adds its slice.
        module = FrozenLinear(identity, weight, shifts, None if _single(shape, n) else bias_value, shape)
        module.site = node.name
        return module

    def bind_product(node):
        pv = node.target == torch.ops.atlas.pv_matmul.default
        left, sl, right, sr = node.args[:4]
        if pv:
            _require(right.target == torch.ops.aten.transpose.int and right.args[1:] == (-1, -2),
                     "PV requires transposed V codes")
            right = right.args[0]
        packs = (_producer(left, sl), _producer(right, sr))
        stack = node.meta.get("nn_module_stack")
        _require(stack, "missing attention site")
        name = list(stack.values())[-1][0].removeprefix(prefix)
        site, other = policy["sites"].get(name, {}), fx["sites"].get(name, {})
        _require(site.get("kind") == "attention" and site["status"] == "quantized"
                 and {k: v for k, v in site.items() if k != "pack_plans"} ==
                 {k: v for k, v in other.items() if k != "pack_plans"}, "inconsistent attention site")
        for pack, role in zip(packs, "pv" if pv else "qk", strict=True):
            spec = site["operands"][role]
            _require(_is_pack(pack) and pack.args[1] == spec["mode"] and pack.args[4] == spec.get("exp")
                     and pack.args[3] == spec.get("rule", "ref")
                     and (len(pack.args) < 7 or pack.args[6] in ("", f"{name}:{role}")),
                     "inconsistent attention operand")
        unit = resolve_unit(policy, name, (selected or {}).get(name))
        bindings[node.name] = dict(site=name, unit=unit, product="pv" if pv else "qk")
        return HeadProduct(_tile_identity(design, unit))

    from examples.designs.atlas.spec import rows
    from . import row_capture

    return row_capture.quantizer(design, rows, quantizer_type=_ExportQuantizer, extra_rules=[
        pack_rule(scale, design.software["programming"]["scaled_pack_headroom"]),
        AuthoredRule(torch.ops.atlas.qk_matmul.default, None, _head_check, "atlas.qk_matmul", bind=bind_product),
        AuthoredRule(torch.ops.atlas.pv_matmul.default, None, _head_check, "atlas.pv_matmul", bind=bind_product),
        AuthoredRule(torch.ops.atlas.qconv2d.default, None, check_conv, "atlas.qconv2d", bind=bind),
        AuthoredRule(torch.ops.atlas.qlinear.default, None, check, "atlas.qlinear", bind=bind),
        AuthoredRule(torch.ops.aten.relu.default, _relu, _check_bf16, "atlas.relu_bf16"),
    ])


def _multiply(operands, meta, name):
    # Stock scalar mul widens to f32. Only a verified tile restore has an exact BF16 literal.
    args = meta["_fx_args"]
    if getattr(args[0], "target", None) != torch.ops.merlin_contract.tile.default:
        return decompose_mul_tensor(operands, meta, name)
    if len(operands) == 2:
        from merlin.compiler.interface.elementwise import emit_binary

        init, body = emit_binary("multiply", *operands)
        return DecompResult(ops=[init, body], result=body.results[0], pattern_hint="mul")
    x, = operands
    setup, scale = _splat_scalar(args[1], x.type)
    ops, result = _elementwise([x, scale], x.type, _bin_build(MulfOp))
    return DecompResult(ops=setup + ops, result=result, pattern_hint="mul")


class _Reference(torch.fx.Interpreter):
    def run_node(self, n):
        result = super().run_node(n)
        # Only a tile readout's restore is authored. Host multiplies stay as exported.
        if (n.target is torch.ops.aten.mul.Tensor and n.args[0].target is torch.ops.merlin_contract.tile.default
                and not isinstance(n.args[1], torch.fx.Node)):
            expected = mxu1_capture._restore(self.env[n.args[0]], int(math.log2(n.args[1])))
            _require(_bytes(result) == expected.tobytes(), "restore differs from the checked BF16 readout")
        return result

    def call_function(self, target, args, kwargs):
        if target == torch.ops.atlas_contract.pack_fp8.default:
            _require(torch.isfinite(args[0]).all(), "pack requires finite BF16 source operands")
        return super().call_function(target, args, kwargs)


def _host_operations(source, reports):
    """Name each exported operation that no authored rule annotated. Capture keeps it on the host unchanged."""
    authored = {r["overload"] for r in reports}
    return [{"site": n.name, "target": str(n.target)} for n in source.graph.nodes
            if n.op == "call_function" and n.target is not operator.getitem and str(n.target) not in authored]


def lineage(source, deployed, reports, bindings, design, *, ports=False, panelled=(), split=(), kept=(),
            spelled=()):
    """Walk both graphs from the actual return operands to the user inputs, then check labels."""
    from .row_capture import ACTIVATIONS, _epsilon, _reference, claim_row

    native = [n for n in source.graph.nodes if n.op == "call_function" and n.target is not operator.getitem]
    hosts = {row["site"] for row in _host_operations(source, reports)}
    expected = Counter((n.name, str(n.target), "replaced") for n in native if n.name not in hosts)
    _require(Counter((r["site"], r["overload"], r["status"]) for r in reports) == expected,
             "missing, refused or duplicate authored site")
    live = deployed.graph_signature.user_inputs
    inputs = dict(zip(source.graph_signature.user_inputs, (tuple(live),) if ports else live, strict=True))
    frozen = {i.arg.name: i.target for i in source.graph_signature.input_specs}
    bound = {i.arg.name: i.target for i in deployed.graph_signature.input_specs}
    owners, seen = {}, {}

    # The current native site owns every step consumed along its reloaded operand path.
    def claim(node, target, kwargs=None):
        _require(node.target == target and node.kwargs == (kwargs or {}) and owners.get(node, site) is site,
                 f"{site.name}: changed operand edge for {target}")
        owners[node] = site
        return node.args

    def parts(node, count, dim):
        if count == 1:
            return [node]
        tensors, *axis = claim(node, torch.ops.aten.cat.default)
        _require(len(tensors) == count and (axis or [0]) == [dim], "changed panel assembly")
        return tensors

    def unslice(node, size, dim, start):
        if size <= 32:
            return node
        parent, *window = claim(node, torch.ops.aten.slice.Tensor)
        _require(window == [dim, start, start + 32], "changed activation slice")
        return parent

    def uncrop(node, shape):
        *leading, width = shape
        rows = math.prod(leading)
        if len(leading) != 1:
            node, layout = claim(node, torch.ops.aten.reshape.default)
            _require(layout == list(shape), "changed activation layout")
        for dim, size in ((1, width), (0, rows)):
            if size % 32:
                node, *window = claim(node, torch.ops.aten.slice.Tensor)
                _require(window == [dim, 0, size], "changed activation crop")
        return tuple(tile for row in parts(node, -(-rows // 32), 0) for tile in parts(row, -(-width // 32), 1))

    def unsplit(tiles, shape):
        *leading, width = shape
        rows, count = math.prod(leading), -(-width // 32)
        _require(len(tiles) == -(-rows // 32) * count, "changed activation panels")
        sources = {unslice(unslice(tile, width, 1, 32 * (n % count)), rows, 0, 32 * (n // count))
                   for n, tile in enumerate(tiles)}
        _require(len(sources) == 1, "changed activation panel producer")
        node, = sources
        if rows % 32 or width % 32:
            node, padding = claim(node, torch.ops.aten.pad.default)
            _require(padding == [0, -width % 32, 0, -rows % 32], "changed activation padding")
        if len(leading) != 1:
            node, layout = claim(node, torch.ops.aten.reshape.default)
            _require(layout == [-1, width], "changed activation layout")
        return node

    def product(node, binding):
        left, sl, right, sr = site.args[:4]
        *batch, rows, depth = left.meta["val"].shape
        columns = right.meta["val"].shape[-2]
        m, n, k = (-(-size // 32) * 32 for size in (rows, columns, depth))
        identity = _tile_identity(design, binding["unit"])
        aten = torch.ops.aten
        value, = claim(node, aten._to_copy.default, {"dtype": torch.float32})
        shape = (*batch, m, n)
        for dim, size, whole in ((len(batch) + 1, columns, n), (len(batch), rows, m)):
            if size != whole:
                value, *window = claim(value, aten.slice.Tensor)
                _require(window == [dim, 0, size], "changed product crop")
        outputs, scales = zip(*(claim(part, aten.mul.Tensor) for part in uncrop(value, shape)), strict=True)
        factor, expanded = claim(unsplit(scales, shape), aten.expand.default)
        _require(expanded == list(shape), "changed live scale broadcast")
        factor, = claim(factor, aten._to_copy.default, {"dtype": BF16})
        bits, dtype = claim(factor, aten.view.dtype)
        biased, stride = claim(bits, aten.mul.Tensor)
        exponent, bias = claim(biased, aten.add.Tensor)
        _require((dtype, stride, bias) == (torch.float32, 1 << 23, 127), "changed live scale construction")
        lhs_exp, rhs_exp = claim(exponent, aten.add.Tensor)
        a, b = {}, {}
        for index, output in enumerate(outputs):
            h, pos = divmod(index, (m // 32) * (n // 32))
            row, col = divmod(pos, n // 32)
            for p in reversed(range(k // 32)):
                x, y, *pins = claim(output, torch.ops.merlin_contract.tile.default)
                _require(tuple(pins[:4]) == identity and len(pins) == 4 + (p != 0), "changed product seed or tile")
                _require(a.setdefault((h, row, p), x) is x and b.setdefault((h, col, p), y) is y,
                         "changed shared product panel")
                if p:
                    output = pins[-1]
        lhs = unsplit([a[key] for key in sorted(a)], (*batch, m, k))
        rhs = unsplit([b[key] for key in sorted(b)], (*batch, n, k))
        if depth != k or rows != m:
            lhs, padding = claim(lhs, aten.pad.default)
            _require(padding == [0, k - depth, 0, m - rows], "changed product padding")
        if depth != k or columns != n:
            rhs, padding = claim(rhs, aten.pad.default)
            _require(padding == [0, k - depth, 0, n - columns], "changed product padding")
        return [(left, lhs), (sl, lhs_exp), (right, rhs), (sr, rhs_exp)]

    def spell(tiles, shape):
        """Claim each output tile of a spelled row and return its input tiles."""
        aten = torch.ops.aten
        program = {aten.rms_norm.default: "rms_norm", aten.layer_norm.default: "layer_norm"}.get(site.target, "softmax")
        eps = None if program == "softmax" else _epsilon(site, program == "rms_norm")
        width, count = shape[-1], -(-shape[-1] // 32)
        # The norm module sits at its site, or inside the host panels that wrap it.
        lanes = [f"_m2m_authored_{site.name}.{inner}operation.lanes" for inner in ("", "rows.")]
        inputs = []
        for n, tile in enumerate(tiles):
            operands, *attributes = claim(tile, torch.ops.atlas_contract.row_span.default)
            _require(attributes == [program, width, eps, n % count, design.sha256]
                     and operands[:count] == (inputs[-count:] if n % count else operands[:count]),
                     f"{site.name}: changed spelled row")
            if n % count == 0:
                inputs.extend(operands[:count])
                extra = operands[count:]
                words = _reference(program, design.sha256).lanes().tobytes()
                _require(len(extra) <= 1 and all(bound.get(v.name) in lanes for v in extra)
                         and all(_bytes(deployed.state_dict[bound[v.name]]) == words for v in extra),
                         f"{site.name}: changed lane tile")
            _require(operands[count:] == extra, f"{site.name}: changed lane tile")
        return tuple(inputs)

    def contraction(node, binding):
        identity = _tile_identity(design, binding["unit"])
        codes, exponent, bias = (frozen[n.name] if n is not None else None for n in site.args[2:5])
        _require([codes, exponent, bias] == [binding[k] for k in ("codes", "exponent", "bias")],
                 "changed native operand")
        weight = source.state_dict[codes]
        *leading, depth = site.args[0].meta["val"].shape
        rows = math.prod(leading)
        channels = weight.shape[0]
        conv = site.target is torch.ops.atlas.qconv2d.default
        single = not conv and _single(site.args[0].meta["val"].shape, channels)
        terminal = site.name in panelled
        if conv:
            node, order = claim(node, torch.ops.aten.permute.default)
            node, shape = claim(node, torch.ops.aten.reshape.default)
            _require(order == [0, 3, 1, 2] and shape == [*site.args[7:], channels], "changed output layout")
        if site.args[5] == "float32":
            node, = claim(node, torch.ops.aten._to_copy.default, {"dtype": torch.float32})
        if bias and single:
            node, arg = claim(node, torch.ops.atlas_contract.bias_bf16.default)
            _require(bound[arg.name] == bias and _bytes(deployed.state_dict[bias]) == _bytes(source.state_dict[bias]),
                     "changed bias operand")
        producer = _producer(*site.args[:2])
        activation = producer.args[4]
        shifts = binding["shifts"]
        scales = torch.tensor(shifts, dtype=torch.int32) - activation
        _require(binding["activation"] == activation
                 and _bytes(scales.repeat_interleave(32)[:channels]) == _bytes(source.state_dict[exponent]),
                 "changed panel exponent")
        if not conv and not terminal and len(leading) != 1:
            node, shape = claim(node, torch.ops.aten.reshape.default)
            _require(shape == [*leading, channels], "changed output layout")
        for dim, size in ((1, channels), (0, rows)):
            if size % 32 and not terminal:
                node, *window = claim(node, torch.ops.aten.slice.Tensor)
                _require(window == [dim, 0, size], "changed output crop")
        weight = torch.nn.functional.pad(weight, (0, -depth % 32, 0, -channels % 32))
        origin = producer.args[0]
        while origin.target in ACTIVATIONS or origin.name in spelled:
            origin = origin.args[0]
        panel_input = ports and origin.name in inputs or producer.args[0].name in kept or producer.name in kept
        packs = {}
        height, width = -(-rows // 32), len(shifts)
        if terminal:
            flat = node if isinstance(node, tuple) else (node,)
            _require(len(flat) == height * width, "changed output panels")
            grid = [flat[i:i + width] for i in range(0, len(flat), width)]
        else:
            grid = [parts(row, width, 1) for row in parts(node, height, 0)]
        for i, row in enumerate(grid):
            for j, output in enumerate(row):
                if bias and not single:
                    output, arg = claim(output, torch.ops.atlas_contract.bias_bf16.default)
                    key = f"_m2m_authored_{site.name}.bias_{32 * j}"
                    _require(bound[arg.name] == key and _bytes(deployed.state_dict[key]) ==
                             _bytes(_bias_panel(source.state_dict[bias], 32 * j)), "changed bias panel")
                partial, literal = claim(output, torch.ops.aten.mul.Tensor)
                _require(literal == 2.0 ** shifts[j], "changed restore literal")
                for k in reversed(range(0, depth, 32)):
                    x, w, *pins = claim(partial, torch.ops.merlin_contract.tile.default)
                    _require(tuple(pins[:4]) == identity and len(pins) == 4 + (k != 0), "changed tile or seed")
                    if k:
                        partial = pins[4]
                    panel = weight[32 * j:32 * j + 32, k:k + 32]
                    key = bound[w.name]
                    _require(key == f"_m2m_authored_{site.name}.w_{32 * j}_{k}"
                             and _bytes(deployed.state_dict[key]) == _bytes(panel), "changed tile codes")
                    panel = x if panel_input else unslice(unslice(x, depth, 1, k), rows, 0, 32 * i)
                    _require(packs.setdefault((i, k) if panel_input else 0, panel) is panel,
                             "changed activation panel producer")
        if panel_input:
            return producer, tuple(packs[i, k] for i in range(height) for k in range(0, depth, 32))
        pack = packs[0]
        if rows % 32 or depth % 32:
            pack, padding = claim(pack, torch.ops.aten.pad.default)
            _require(padding == [0, -depth % 32, 0, -rows % 32], "changed activation padding")
        if len(leading) != 1:
            pack, shape = claim(pack, torch.ops.aten.reshape.default)
            _require(shape == [-1, depth], "changed activation layout")
        return producer, pack

    def outputs(program):
        return next(n for n in program.graph.nodes if n.op == "output").args[0]

    original, results = outputs(source), outputs(deployed)
    if panelled:
        results = (results,)
    elif len(original) == 1:
        _require(len(results) == 1, "unexpected split output")
    pending = list(zip(original, results, strict=True))
    for original_node in native:
        if original_node.target == torch.ops.aten._assert_tensor_metadata.default:
            matches = [n for n in deployed.graph.nodes if n.target == original_node.target
                       and (n.meta.get("custom") or {}).get("m2m_lineage") == [original_node.name]]
            _require(len(matches) == 1, "changed metadata guard")
            pending.append((original_node, matches[0]))
    while pending:
        site, node = pending.pop()
        if site in seen:
            _require(node == seen[site], "changed shared operand")
            continue
        seen[site] = node
        if site.name in inputs:
            names = tuple(v.name for v in node) if isinstance(node, tuple) else node.name
            _require(names == inputs[site.name], "changed input edge")
        elif site.op == "placeholder":
            # A frozen operand of a host operation keeps its tensor and bytes.
            key = frozen[site.name]
            _require(bound.get(node.name) == key and _bytes(deployed.state_dict.get(key, deployed.constants.get(key)))
                     == _bytes(source.state_dict.get(key, source.constants.get(key))), "changed frozen operand")
        elif site.target is torch.ops.aten._assert_tensor_metadata.default:
            kwargs = dict(site.kwargs)
            # PT2 reload can move dtype from the keyword to the fourth argument.
            expected = site.args[1:]
            if len(node.args) == 4 and len(site.args) == 1 and "dtype" in kwargs:
                expected = (None, None, kwargs.pop("dtype"))
            value, *literals = claim(node, site.target, kwargs)
            _require(tuple(literals) == expected, "changed metadata guard arguments")
            pending.append((site.args[0], value))
        elif site.target is operator.getitem and site.args[0].target is torch.ops.atlas.quantize_act.default:
            producer, index = site.args
            if producer.args[1] == "static":
                if index == 0:
                    pending.append((producer, node))
                else:
                    _require(node.target == torch.ops.aten.full.default and
                             node.meta["custom"]["m2m_lineage"] == [producer.name], "changed fixed scale edge")
                continue
            _require(index in (0, 1), "unexpected quantizer projection")
            site = producer
            aten, contract = torch.ops.aten, torch.ops.atlas_contract
            shape = tuple(producer.args[0].meta["val"].shape)
            heads = math.prod(shape[:-2])
            whole = (*shape[:-2], *(-(-n // 32) * 32 for n in shape[-2:]))
            if index == 0:
                for dim in (len(shape) - 1, len(shape) - 2):
                    if shape[dim] != whole[dim]:
                        node, *window = claim(node, aten.slice.Tensor)
                        _require(window == [dim, 0, shape[dim]], "changed live pack crop")
                tiles, scales = zip(*(claim(part, contract.pack_scaled.default) for part in uncrop(node, whole)),
                                    strict=True)
                exponents = set()
                for n, scale in enumerate(scales):
                    exponent, *window = claim(scale, aten.slice.Tensor) if heads > 1 else (scale, 0, 0, 1)
                    head = n * heads // len(tiles)
                    _require(window == [0, head, head + 1], "changed live pack scale")
                    exponents.add(exponent)
                _require(len(exponents) == 1, "changed live pack scale")
                exponent, = exponents
            else:
                exponent, layout = claim(node, aten.reshape.default)
                _require(layout == [*shape[:-2], 1, 1], "changed live exponent layout")
            # Both results share the tile exponents, their integer maximum on the host, and the bias.
            _require(seen.setdefault(producer, exponent) is exponent, "changed shared operand")
            biased, present = claim(exponent, aten.mul.Tensor)
            peak, missing = claim(present, aten.ne.Scalar)
            floored, bias = claim(biased, aten.sub.Tensor)
            same, least = claim(floored, aten.clamp.default)
            headroom = design.software["programming"]["scaled_pack_headroom"]
            _require(same is peak and (least, bias, missing) == (-133, headroom, vector_capture.ABSENT),
                     "changed live exponent")
            table, *reduction = claim(peak, aten.amax.default)
            table, layout = claim(table, aten.reshape.default)
            _require(reduction == [[1], True] and layout == [heads, -1], "changed live exponent maximum")
            count = math.prod(whole[-2:]) // 1024 * heads
            peaks = [claim(part, contract.peak_exponent.default)[0] for part in parts(table, count, 0)]
            _require(index == 1 or peaks == list(tiles), "changed live pack operand")
            value = unsplit(peaks, whole)
            if whole != shape:
                value, padding = claim(value, aten.pad.default)
                _require(padding == [0, whole[-1] - shape[-1], 0, whole[-2] - shape[-2]], "changed live pack padding")
            pending.append((producer.args[0], value))
        elif site.target is torch.ops.atlas.quantize_act.default:
            shape = tuple(site.args[0].meta["val"].shape)
            logical = not isinstance(node, tuple) and len(shape) != 2
            if logical:
                node = uncrop(node, shape)
            panels = node if isinstance(node, tuple) else (node,)
            args = [claim(panel, torch.ops.atlas_contract.pack_fp8.default) for panel in panels]
            _require(all(code == site.args[4] + 127 for _, code in args), "changed pack exponent")
            sources = tuple(v for v, _ in args)
            if site.args[0].meta["val"].dtype == torch.float32:
                sources = tuple(claim(v, torch.ops.aten._to_copy.default, {"dtype": BF16})[0] for v in sources)
            node = sources if isinstance(node, tuple) else sources[0]
            if logical or site.name in split:
                node = unsplit(node, shape)
            pending.append((site.args[0], node))
        elif site.target is torch.ops.aten.relu.default:
            shape = list(site.args[0].meta["val"].shape)
            if site.name in split:
                tiles = uncrop(node, shape)
                values = [claim(t, torch.ops.atlas_contract.relu_bf16.default)[0] for t in tiles]
                pending.append((site.args[0], unsplit(values, shape)))
                continue
            if len(shape) != 2:
                node, layout = claim(node, torch.ops.aten.reshape.default)
                _require(layout == shape, "changed ReLU layout")
            node, = claim(node, torch.ops.atlas_contract.relu_bf16.default)
            if len(shape) != 2:
                node, layout = claim(node, torch.ops.aten.reshape.default)
                _require(layout == [-1, shape[-1]], "changed ReLU layout")
            pending.append((site.args[0], node))
        elif site.target in _WINDOWS:
            node, *args = claim(node, site.target)
            _require(tuple(args) == site.args[1:], "changed window arguments")
            pending.append((site.args[0], node))
        elif site.target in (torch.ops.atlas.qk_matmul.default, torch.ops.atlas.pv_matmul.default):
            pending.extend(product(node, bindings[site.name]))
        elif site.target in (torch.ops.atlas.qlinear.default, torch.ops.atlas.qconv2d.default):
            pending.append(contraction(node, bindings[site.name]))
        elif site.name in spelled:
            shape = tuple(site.args[0].meta["val"].shape)
            cast = site.args[0].meta["val"].dtype != BF16
            if cast:
                node, = claim(node, torch.ops.aten._to_copy.default, {"dtype": torch.float32})
            value = spell(node if isinstance(node, tuple) else uncrop(node, shape), shape)
            value = unsplit(value, shape) if site.name in split else value
            if cast:
                value, = claim(value, torch.ops.aten._to_copy.default, {"dtype": BF16})
            pending.append((site.args[0], value))
        elif site.name not in hosts:
            shape = tuple(site.args[0].meta["val"].shape)
            if site.target in ACTIVATIONS and shape != (32, 32) and not isinstance(node, tuple):
                node = uncrop(node, shape)  # a host consumer reads the logical value
            x, value = claim_row(site, node, design.sha256, claim)
            pending.append((x, unsplit(value, shape) if site.name in split else value))
        else:
            # A host operation stays as exported, with the same literals. Each tensor operand is followed.
            args = claim(node, site.target, site.kwargs)
            sources, spec = torch.utils._pytree.tree_flatten(site.args)
            values, other = torch.utils._pytree.tree_flatten(args)
            pairs = list(zip(sources, values))
            _require(spec == other and not any(isinstance(v, torch.fx.Node) for v in site.kwargs.values()) and all(
                isinstance(b, torch.fx.Node) if isinstance(a, torch.fx.Node) else a == b for a, b in pairs),
                f"{site.name}: changed host operation")
            pending.extend((a, b) for a, b in pairs if isinstance(a, torch.fx.Node))
    _require(set(seen) >= set(native), "missing site on output edge")

    # Only fixed scales leave an unused int32 constant.
    constants = {n.name: n for n in native if n.target is torch.ops.atlas.quantize_act.default and n.args[1] == "static"}
    receipt = {n.name: [] for n in native}
    for node in deployed.graph.nodes:
        if node.op != "call_function":
            continue
        label = (node.meta.get("custom") or {}).get("m2m_lineage", [])
        owner = owners.get(node)
        if node.target is torch.ops.aten.full.default and len(label) == 1:
            owner = constants.pop(label[0], None)
            _require(owner and all(owners.get(u) in seen and owners[u].target in (
                                 torch.ops.atlas.qk_matmul.default, torch.ops.atlas.pv_matmul.default)
                                   for u in node.users) and node.args == ([], owner.args[4])
                     and node.kwargs.get("dtype") == torch.int32, "changed exponent constant")
        _require(owner and label == [owner.name], f"{node.name}: missing or inconsistent lineage")
        receipt[owner.name].append(node.name)
    _require(not constants, "missing exponent constant")
    return receipt


def _recipe(design, units):
    members = [reference_recipe(design, unit + "_matmul") for unit in sorted(set(units))]
    return members[0] if len(members) == 1 else {"schema": RECIPE_SET, "contracts": members}


def check_recipe(oot, design, recipe, units=("mxu1",)):
    _require(recipe is not None, "missing tile recipe")
    if problems := hooks.admit_recipe(schemes_for(oot, design), recipe):
        raise ValueError("; ".join(problems))
    _require(recipe == _recipe(design, units), "stale tile recipe")


def convert_checked(deployed, inputs, origins, design, rules, *, recipe=None):
    """Import the reloaded program and verify its authored operand edges."""
    converted = convert(deployed, inputs, decompositions=rules)
    converted.module.verify()
    _require(not converted.opaque_calls, f"opaque call in authored export: {converted.opaque_calls}")
    return converted, _occurrences(deployed, origins, converted, design, recipe)


def _occurrences(deployed, origins, converted, design, recipe):
    """Name each operand by its FX value after checking the actual SSA edge."""
    verified = {op for op, _, _ in source_tiles(converted.module, [design], recipe)}
    nodes = {n.name: n for n in deployed.graph.nodes}
    # Torch preparation can rename a cast or append aliases to a view.
    arguments = {arg.name for arg in converted.arguments}
    prepared = {s["site"]: set(s["decomposed_nodes"]) - arguments for s in converted.original_aten_sites}

    def resolve(name):
        node = nodes[name]
        if (node.target is torch.ops.aten.to.dtype and prepared.get(name) == set()
                and len(node.args) == 2 and not node.kwargs and node.args[0].meta["val"].dtype == node.args[1]):
            return resolve(node.args[0].name)
        if nodes[name].target in (torch.ops.aten.reshape.default, torch.ops.aten.flatten.using_ints,
                                  torch.ops.aten.pad.default):
            # A reshape, flatten, or pad may prepare multiple nodes. Only its result carries the original site.
            values = {v for v in converted.fx_values.values()
                      if [s.data for s in getattr(v.owner, "attributes", {}).get("prov.original_sites", ())] == [name]}
            if (not values and node.target is torch.ops.aten.reshape.default
                    and node.meta["val"].shape == node.args[0].meta["val"].shape):
                return resolve(node.args[0].name)  # a reshape to the same shape leaves no operation
        else:
            values = {converted.fx_values[n] for n in prepared.get(name, [name]) if n in converted.fx_values}
        _require(len(values) == 1, f"{name}: missing or ambiguous MLIR value")
        return values.pop()

    occurrences = {}
    for site, calls in origins.items():
        for name in calls:
            node = nodes[name]
            if node.target is torch.ops.aten.full.default:  # exponent constant checked by lineage
                continue
            if node.target is operator.getitem:
                producer, index = node.args
                result = resolve(name)
                _require(producer.target is torch.ops.atlas.quantize_act.default
                         and result is resolve(producer.name).owner.results[index], "changed MLIR pack result")
                occurrences[name] = dict(site=site, target=str(node.target), operands=[producer.name], index=index)
                continue
            value = resolve(name)
            operands = [n.name for n in torch.utils._pytree.tree_leaves((node.args, node.kwargs))
                        if isinstance(n, torch.fx.Node)]
            if node.target is torch.ops.aten.reshape.default and value is resolve(operands[0]):
                occurrences[name] = dict(site=site, target=str(node.target), operands=operands)
                continue
            if node.target is torch.ops.merlin_contract.tile.default:
                _require(value.owner in verified, "unverified tile")
                verified.remove(value.owner)
            else:
                _require([s.data for s in value.owner.attributes.get("prov.original_sites", ())] == [name],
                         f"{name}: lost MLIR provenance")
            # Walk the data edge through the reshape and the padded im2col gather.
            edge = value.owner
            if node.target in (torch.ops.aten.im2col.default, torch.ops.aten.reshape.default, torch.ops.aten.amax.default):
                operation = converted.fx_operations[edge]
                while edge.operands and converted.fx_operations.get(edge.operands[0].owner) == operation:
                    edge = edge.operands[0].owner
            _require(tuple(edge.operands[:len(operands)]) == tuple(resolve(n) for n in operands),
                     f"{name}: changed MLIR operands")
            occurrences[name] = dict(site=site, target=str(node.target), operands=operands)
    _require(not verified, "unclaimed tile")
    return occurrences


def _hardware_outputs(bundle, case, target, units):
    # Replay the unchanged FX first. Its saved outputs precede the approved
    # truncating bias and sign clamp, so compare the authored graph to the
    # independent hardware replay of the same sealed inputs.
    producer = Path(__file__).parents[1] / "atlas_mlir/exactness/goldens.py"
    choices = [arg for site, unit in units.items() for arg in ("--unit", f"{site}={unit}")]
    subprocess.run([sys.executable, producer, bundle.fx_dir, target, *choices], check=True,
                   env={**os.environ, "ATLAS_TORCHAO_ROOT": str(source_root())})
    seal = json.loads((target / "seal.json").read_text())
    path = target / "goldens.safetensors"
    _require(seal["producer_sha256"] == sha256_file(producer) and seal["goldens_sha256"] == sha256_file(path),
             "hardware golden seal differs")
    _require(seal["units"] == units, "hardware fixture units differ")
    record = seal["cases"][case.index]
    _require(record["inputs"] == {t.name: t.sha256() for t in case.inputs}, "hardware fixture inputs differ")
    tensors = load_file(path)
    return [_bytes(tensors[t.name]) for t in case.outputs]


def _input_panels(model, inputs, tiled):
    """Expose zero-padded live panels in row-major order up to PACK."""
    if len(inputs) != 1 or inputs[0].ndim < 2 or tuple(inputs[0].shape) == (32, 32):
        return inputs, None
    arg, = (n for n in model.graph.nodes if n.op == "placeholder")
    if arg not in tiled:
        return inputs, None
    shape = tuple(inputs[0].shape)
    parts = panels(inputs[0])
    with model.graph.inserting_before(arg):
        ports = tuple(model.graph.placeholder(f"{arg.name}_k{i}") for i in range(len(parts)))
    for user in list(arg.users):
        if user.target != "_guards_fn":
            user.update_arg(0, ports)
        else:
            with model.graph.inserting_before(user):
                user.replace_input_with(arg, model.graph.call_function(assemble, (ports, shape)))
    model.graph.erase_node(arg)
    model.graph.set_codegen(torch.fx.graph.CodeGen())
    return parts, shape


def _save(model, inputs, saved, tiled=()):
    # The bound panels and restore literals replace both frozen weight operands.
    # Leaving the old get_attrs live exports duplicate, unused inputs to the ABI.
    panelled = set()
    for node in model.graph.nodes:
        if node.op == "call_module" and isinstance(model.get_submodule(node.target), FrozenLinear):
            node.update_arg(2, None)
            node.update_arg(3, None)
            layer = model.get_submodule(node.target)
            # Expose the terminal output panels to Merlin before it verifies the ABI.
            if node in tiled and tuple(node.meta["val"].shape) != (32, 32):
                layer.output_panels = True
                panelled.add(layer.site)
            if hasattr(layer, "bias_0"):
                node.update_arg(4, None)
    model.graph.eliminate_dead_code()
    program = torch.export.export(torch.fx.GraphModule(model, model.graph), inputs)
    # Discharge the fixture's readout guards before placement. Keep the unused pack exponents for lineage.
    with torch.no_grad():
        program.module()(*inputs)

    def keep(node):
        if node.target is torch.ops.aten._assert_async.msg and node.args[1] in (_READOUT, _RESTORE, _HEAD_SCALE):
            return False
        return node.is_impure() or node.target is torch.ops.aten.full.default

    program.graph.eliminate_dead_code(keep)
    program.graph_module.recompile()
    torch.export.save(program, saved)
    return panelled


def _mxu1_outputs(bundle, case):
    # FX fixtures use framework accumulation. Authenticate the hardware replay against the same export.
    root = _member(bundle.root, "hw")
    manifest = _member(root, "fixtures_hw.json")
    seal = _json(manifest)
    path = _member(root, "fixtures_hw_mxu1.safetensors")
    _require(seal["results"]["mxu1"]["ipt_variant"] == "numba"
             and sha256_file(path) == seal["files"][path.name]["sha256"]
             and all(seal["source_files"][key]["sha256"] == bundle.inventory[f"fx/{key}"]["sha256"]
                     for key in ("model.pt2", "fixtures.safetensors")), "inconsistent MXU1 fixture seal")
    golden = _fixtures(_tensors(path))[case.index]
    _require(all((a.shape, a.dtype, a.sha256()) == (b.shape, b.dtype, b.sha256())
                 for a, b in zip(case.inputs, golden.inputs, strict=True)), "MXU1 fixture inputs differ")
    _require([(t.shape, t.dtype) for t in case.outputs] == [(t.shape, t.dtype) for t in golden.outputs],
             "MXU1 fixture output signature differs")
    return golden.outputs, {
        f"hw/{manifest.name}": dict(bytes=manifest.stat().st_size, sha256=sha256_file(manifest)),
        f"hw/{path.name}": seal["files"][path.name],
    }


def capture(oot, design, source, output, *, fixture=0, selected=None, panels=False):
    """Capture one authenticated fixture and record operand identities before placement."""
    bundle = load_export(source)
    case = bundle.fixtures[fixture]
    original, inputs = load_saved_program(replace(bundle, fixtures=(case,)))
    _require(set(selected or {}) <= set(bundle.metadata["quantized_sites"]), "unknown unit selection site")
    bindings = {}
    model, reports = rewrite(original, quantizer(design, original, bundle, bindings, selected))
    # An export of part of a model keeps the whole model's policy. Bind each weight and product its graph carries.
    carried = {name.removeprefix(original._atlas_export_prefix) for name in bundle.metadata["buffer_inventory"]}
    expected = Counter()
    for name in bundle.metadata["quantized_sites"]:
        site = bundle.metadata["policy"]["sites"][name]
        if site["kind"] == "attention":
            products = Counter(b.get("product") for b in bindings.values() if b["site"] == name)
            _require(not products or products == Counter(("qk", "pv")), "incomplete attention product pair")
            expected[name] = products.total()
        else:
            expected[name] = int(site["weight"]["codes"] in carried)
    calls = sum(n.target in (torch.ops.atlas.qlinear.default, torch.ops.atlas.qconv2d.default,
                             torch.ops.atlas.qk_matmul.default, torch.ops.atlas.pv_matmul.default)
                for n in original.graph.nodes)
    _require(len(bindings) == calls > 0 and Counter(b["site"] for b in bindings.values()) == expected,
             "missing or duplicated contraction policy site")
    units = {b["site"]: b["unit"] for b in bindings.values()}
    recipe = _recipe(design, units.values())
    check_recipe(oot, design, recipe, units.values())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    saved = output / "deployed.pt2"
    tiled = _panel_paths(model)
    split, kept, spelled = _host_panels(model, tiled, design.sha256)
    inputs, layout = _input_panels(model, inputs, tiled)
    panelled = _save(model, inputs, saved, tiled)
    deployed = torch.export.load(saved)
    origins = lineage(original, deployed, reports, bindings, design, ports=layout is not None, panelled=panelled,
                      split=split, kept=kept, spelled=spelled)
    lowered = origins
    if panels and any(n.target is torch.ops.atlas.qconv2d.default for n in original.graph.nodes):
        from .window_panels import panelize
        lowered = {site: calls.copy() for site, calls in origins.items()}
        panelize(deployed, lowered)
    with torch.no_grad():
        outputs = torch.utils._pytree.tree_leaves(_Reference(deployed.module()).run(*inputs))
    expected = _hardware_outputs(bundle, case, output / "goldens", units)
    shapes = [tuple(t.shape) for t in case.outputs]
    logical = [assemble(outputs, shapes[0])] if panelled else outputs
    _require([_bytes(value) for value in logical] == expected,
             f"fixture {fixture}: authored output differs from sealed reference")
    evidence = {}
    if set(units.values()) == {"mxu1"} and any(n.target is torch.ops.atlas.qconv2d.default for n in original.graph.nodes):
        reference, evidence = _mxu1_outputs(bundle, case)
        _require(expected == [t.read_bytes() for t in reference], "inconsistent MXU1 fixture replay")
    from . import row_capture

    rules = {**row_capture.decompositions(design), **vector_capture.decompositions(), "aten.mul.Tensor": _multiply}
    # Unchanged host spans are verified separately from authored and window operations.
    checked = {r["site"] for r in reports} | {n.name for n in original.graph.nodes if n.target in _WINDOWS}
    device = {site: calls for site, calls in lowered.items() if site in checked}
    converted, occurrences = convert_checked(deployed, inputs, device, design, rules, recipe=recipe)
    row_programs = row_capture.expand_rows(converted, design)
    root = output / "bundle"
    entry = write_program(root / "forward", mlir_text=converted.mlir_text, arguments=converted.arguments,
                          outputs=outputs)
    path = root / "recipe.json"
    write_pretty_json(path, recipe)
    manifest = write_manifest(root, {
        "format": "as_authored", "workload": {"name": "frozen"},
        "programs": [{"name": "forward", "dir": "forward", "census": {"integer_contractions": 0}, **entry}],
        "quantization": {"recipe": {"path": path.name, "schema": recipe["schema"], "sha256": sha256_file(path)}},
    })
    check_recipe(oot, design, (hooks.recipe_of(root) or {}).get("recipe"), units.values())
    write_pretty_json(output / "source.json", {
        "fixture": fixture, "source_files": bundle.inventory | evidence, "deployed_sha256": sha256_file(saved),
        "golden_seal_sha256": sha256_file(output / "goldens/seal.json"),
        "bundle_sha256": sha256_file(manifest), "outputs": deployed.graph_signature.user_outputs,
        "reports": reports, "bindings": bindings, "lineage": origins, "occurrences": occurrences,
        "host_operations": _host_operations(original, reports), "row_programs": row_programs,
        # A head of several panels takes the integer maximum of its panel exponents on the host.
        "host_maxima": sorted(site for site, calls in lowered.items() for node in deployed.graph.nodes
                              if node.name in calls and node.target is torch.ops.aten.amax.default
                              and node.args[0].meta["val"].shape[1] > 1),
        # Live ports carry row-major 32 by 32 panels of these logical tensors (see panels and assemble).
        "panels": {"input": layout and list(layout), "output": list(shapes[0]) if panelled else None},
    })
    return root
