"""Bind a frozen atlas-torchao export to authored tiles and vector operations."""

from collections import Counter
from dataclasses import replace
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
from m2m.quantize.authored import AuthoredQuantizer, AuthoredRule, rewrite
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


def _check_bf16(node, *, whole=True, batch=False):
    value = node.args[0].meta["val"]
    if (value.dtype != BF16 or value.device.type != "cpu" or value.ndim not in ((2, 3) if batch else (2,))
            or any(n != 1 for n in value.shape[:-2]) or any(n <= 0 or (whole and n % 32) for n in value.shape[-2:])):
        return "requires a CPU BF16 matrix of the supported shape"


def _pack(x, mode, reduce, rule, static_exp, code_dtype, tag="", rows=32):
    codes = (tuple(vector_capture.pack_fp8(panel, static_exp + 127) for panel in x)
             if isinstance(x, tuple) else vector_capture.pack_fp8(x, static_exp + 127))
    return codes, torch.full((), static_exp, dtype=torch.int32)


def pack_rule(scale):
    """Share the static pack across linear and unfolded convolution consumers."""
    def check(node):
        if (node.args[1] != "static" or type(node.args[4]) is not int
                or not scale["exponent"][0] <= node.args[4] <= scale["exponent"][1]
                or node.args[5] not in ("uint8", "float8_e4m3fn")):
            return "requires a static E8M0 exponent and E4M3 codes"
        return _check_bf16(node, whole=False, batch=True)

    return AuthoredRule(torch.ops.atlas.quantize_act.default, _pack, check, "atlas.pack_fp8", (FP8, torch.int32))


def _join(parts, dim):
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim)


class FrozenLinear(torch.nn.Module):
    def __init__(self, identity, weight, shifts, panel_bias=None):
        super().__init__()
        self.identity, self.shifts = identity, shifts
        self.depth = weight.shape[1]
        self.output_panels = False
        for n in range(0, weight.shape[0], 32):
            if panel_bias is not None:
                self.register_buffer(f"bias_{n}", panel_bias[n:n + 32].clone())
            for k in range(0, self.depth, 32):
                self.register_buffer(f"w_{n}_{k}", weight[n:n + 32, k:k + 32].contiguous().view(FP8))

    def forward(self, codes, exp, weight, weight_exp, bias, dtype, fmt):
        if not isinstance(codes, tuple) and codes.ndim > 2:
            # Rewrite traces a batched input before live panels replace it. Lineage refuses a kept reshape.
            result = self.forward(codes.reshape(codes.shape[-2:]), exp, weight, weight_exp, bias, dtype, fmt)
            return result.reshape(*codes.shape[:-1], -1)
        rows, outputs, depth = [], [], self.depth // 32
        height = 32 * len(codes) // depth if isinstance(codes, tuple) else codes.shape[0]
        for m in range(0, height, 32):
            row = (codes[m // 32 * depth:(m // 32 + 1) * depth] if isinstance(codes, tuple)
                   else codes if height == 32 else codes[m:m + 32])
            if isinstance(row, tuple):
                panels = dict(zip(range(0, self.depth, 32), row, strict=True))
            else:
                panels = {k: row if self.depth == 32 else torch.ops.aten.slice.Tensor(row, 1, k, k + 32)
                          for k in range(0, self.depth, 32)}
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
            outputs.extend(columns)
            rows.append(_join(columns, 1))
        if self.output_panels:
            return tuple(outputs)
        result = _join(rows, 0)
        return result if bias is None else vector_capture.bias_bf16(result, bias)


class FrozenConv2d(FrozenLinear):
    """The exporter already unfolded NCHW to a matrix of windows before PACK."""

    def __init__(self, identity, weight, shifts):
        channels, depth = weight.shape
        super().__init__(identity, torch.nn.functional.pad(weight, (0, -depth % 32, 0, -channels % 32)), shifts)
        self.channels = channels

    def forward(self, codes, exp, weight, weight_exp, bias, dtype, fmt, batch, height, width):
        rows, depth = codes.shape
        if rows % 32 or depth % 32:
            codes = torch.nn.functional.pad(codes, (0, -depth % 32, 0, -rows % 32))
        result = super().forward(codes, exp, weight, weight_exp, None, dtype, fmt)
        if rows % 32:
            result = result[:rows]
        if self.channels % 32:
            result = torch.ops.aten.slice.Tensor(result, 1, 0, self.channels)
        if bias is not None:
            result = vector_capture.bias_bf16(result, bias)
        return result.reshape(batch, height, width, self.channels).permute(0, 3, 1, 2)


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
        shape = node.args[0].meta["val"].shape
        if any(n != 1 for n in shape[:-2]) or any(size % 32 for size in shape[-2:]):
            return "requires complete activation panels"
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
        _require(pack.target is _pack, "missing admitted static quantizer")
        name = w.target.removeprefix(prefix).rsplit(".", 1)[0]
        unit = resolve_unit(policy, name, (selected or {}).get(name))
        site, other = policy["sites"][name], fx["sites"].get(name, {})
        # The exporter enriches the advisory pack plan after inspecting the FX producers.
        _require({k: v for k, v in site.items() if k != "pack_plan"} ==
                 {k: v for k, v in other.items() if k != "pack_plan"}, f"{name}: inconsistent site policy")
        activation, weight_policy = site["activation"], site["weight"]
        n, k = weight_policy["codes_shape"]
        granularity = "per_panel(32,partial_tail)" if conv and n % 32 else "per_panel(32)"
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

        _require(n > 0 and (conv or n % 32 == 0) and codes.meta["val"].shape[-1] == k, "expected complete panels")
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
            return FrozenConv2d(identity, weight, shifts)
        return FrozenLinear(identity, weight, shifts, bias_value if n > 32 else None)

    return AuthoredQuantizer([
        pack_rule(scale),
        AuthoredRule(torch.ops.atlas.qconv2d.default, None, check_conv, "atlas.qconv2d", bind=bind),
        AuthoredRule(torch.ops.atlas.qlinear.default, None, check, "atlas.qlinear", bind=bind),
        AuthoredRule(torch.ops.aten.relu.default, vector_capture.relu_bf16, _check_bf16, "atlas.relu_bf16"),
    ])


def _multiply(operands, meta, name):
    # Stock scalar mul widens to f32. Only a verified tile restore has an exact BF16 literal.
    args = meta["_fx_args"]
    if len(operands) != 1 or getattr(args[0], "target", None) != torch.ops.merlin_contract.tile.default:
        return decompose_mul_tensor(operands, meta, name)
    x, = operands
    setup, scale = _splat_scalar(args[1], x.type)
    ops, result = _elementwise([x, scale], x.type, _bin_build(MulfOp))
    return DecompResult(ops=setup + ops, result=result, pattern_hint="mul")


class _Reference(torch.fx.Interpreter):
    def call_function(self, target, args, kwargs):
        if target == torch.ops.atlas_contract.pack_fp8.default:
            _require(torch.isfinite(args[0]).all(), "pack requires finite BF16 source operands")
        result = super().call_function(target, args, kwargs)
        if target == torch.ops.aten.mul.Tensor:
            expected = mxu1_capture._restore(args[0], int(math.log2(args[1])))
            _require(_bytes(result) == expected.tobytes(), "restore differs from the checked BF16 readout")
        return result


def _host_operations(source):
    """Name each exported operation without an authored rule. Capture keeps it on the host unchanged."""
    authored = {torch.ops.atlas.quantize_act.default, torch.ops.atlas.qlinear.default,
                torch.ops.atlas.qconv2d.default, torch.ops.aten.relu.default}
    return [{"site": n.name, "target": str(n.target)} for n in source.graph.nodes
            if n.op == "call_function" and n.target is not operator.getitem and n.target not in authored]


def lineage(source, deployed, reports, bindings, design):
    """Walk both graphs from the actual return operands to the user inputs, then check labels."""
    native = [n for n in source.graph.nodes if n.op == "call_function" and n.target is not operator.getitem]
    hosts = {row["site"] for row in _host_operations(source)}
    expected = Counter((n.name, str(n.target), "replaced") for n in native if n.name not in hosts)
    _require(Counter((r["site"], r["overload"], r["status"]) for r in reports) == expected,
             "missing, refused or duplicate authored site")
    live = deployed.graph_signature.user_inputs
    split = len(source.graph_signature.user_inputs) == 1 and len(live) > 1
    inputs = dict(zip(source.graph_signature.user_inputs, (live,) if split else live, strict=True))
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
        if isinstance(node, tuple):
            size, rest = divmod(len(node), count)
            _require(not rest and (dim == 0 or size == 1), "changed output panels")
            return [node[i:i + size] for i in range(0, len(node), size)] if dim == 0 else list(node)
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

    def contraction(node, binding):
        identity = _tile_identity(design, binding["unit"])
        codes, exponent, bias = (frozen[n.name] if n is not None else None for n in site.args[2:5])
        _require([codes, exponent, bias] == [binding[k] for k in ("codes", "exponent", "bias")],
                 "changed native operand")
        weight = source.state_dict[codes]
        *_, rows, depth = site.args[0].meta["val"].shape
        channels = weight.shape[0]
        conv = site.target is torch.ops.atlas.qconv2d.default
        if conv:
            node, order = claim(node, torch.ops.aten.permute.default)
            node, shape = claim(node, torch.ops.aten.reshape.default)
            _require(order == [0, 3, 1, 2] and shape == [*site.args[7:], channels], "changed output layout")
        if bias and (conv or channels <= 32):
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
        for dim, size in ((1, channels), (0, rows)):
            if size % 32:
                node, *window = claim(node, torch.ops.aten.slice.Tensor)
                _require(window == [dim, 0, size], "changed output crop")
        if conv:
            weight = torch.nn.functional.pad(weight, (0, -depth % 32, 0, -channels % 32))
        panel_input = split and producer.args[0].name in inputs
        packs = {}
        for i, row in enumerate(parts(node, (rows + 31) // 32, 0)):
            for j, output in enumerate(parts(row, len(shifts), 1)):
                if bias and not conv and channels > 32:
                    output, arg = claim(output, torch.ops.atlas_contract.bias_bf16.default)
                    key = f"_m2m_authored_{site.name}.bias_{32 * j}"
                    _require(bound[arg.name] == key and _bytes(deployed.state_dict[key]) ==
                             _bytes(source.state_dict[bias][32 * j:32 * j + 32]), "changed bias panel")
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
            return producer, tuple(packs[key] for key in sorted(packs))
        pack = packs[0]
        if rows % 32 or depth % 32:
            pack, padding = claim(pack, torch.ops.aten.pad.default)
            _require(padding == [0, -depth % 32, 0, -rows % 32], "changed activation padding")
        return producer, pack

    def outputs(program):
        return next(n for n in program.graph.nodes if n.op == "output").args[0]

    original, results = outputs(source), outputs(deployed)
    if len(original) == 1 and len(results) > 1:
        _require(original[0].target is torch.ops.atlas.qlinear.default, "unexpected split output")
        results = (results,)
    for site, node in zip(original, results, strict=True):
        while site.name not in inputs and site not in seen:
            seen[site] = node
            if site.target is torch.ops.atlas.quantize_act.default:
                panels = node if isinstance(node, tuple) else (node,)
                args = [claim(panel, torch.ops.atlas_contract.pack_fp8.default) for panel in panels]
                _require(all(code == site.args[4] + 127 for _, code in args), "changed pack exponent")
                site = site.args[0]
                node = tuple(v for v, _ in args) if isinstance(node, tuple) else args[0][0]
            elif site.target is torch.ops.aten.relu.default:
                node, = claim(node, torch.ops.atlas_contract.relu_bf16.default)
                site = site.args[0]
            elif site.target in _WINDOWS:
                node, *args = claim(node, site.target)
                _require(tuple(args) == site.args[1:], "changed window arguments")
                site = site.args[0]
            elif site.target in (torch.ops.atlas.qlinear.default, torch.ops.atlas.qconv2d.default):
                site, node = contraction(node, bindings[site.name])
            else:
                # A host operation stays as exported, with one tensor operand and the same literals.
                args = claim(node, site.target, site.kwargs)
                tensors = [i for i, arg in enumerate(site.args) if isinstance(arg, torch.fx.Node)]
                _require(len(tensors) == 1 and len(args) == len(site.args) and not any(
                    isinstance(value, torch.fx.Node) for value in site.kwargs.values()) and all(
                    a == b for i, (a, b) in enumerate(zip(args, site.args)) if i not in tensors),
                    f"{site.name}: changed host operation")
                site, node = site.args[tensors[0]], args[tensors[0]]
        if site in seen:
            _require(node == seen[site], "changed shared operand")
        else:
            names = tuple(v.name for v in node) if isinstance(node, tuple) else node.name
            _require(names == inputs[site.name], "changed input edge")
    _require(set(seen) == set(native), "missing site on output edge")

    # The unused second result has no live edges. Require one exact int32 constant per pack.
    constants = {n.name: n for n in native if n.target is torch.ops.atlas.quantize_act.default}
    receipt = {n.name: [] for n in native}
    for node in deployed.graph.nodes:
        if node.op != "call_function":
            continue
        label = (node.meta.get("custom") or {}).get("m2m_lineage", [])
        owner = owners.get(node)
        if node.target is torch.ops.aten.full.default and len(label) == 1:
            owner = constants.pop(label[0], None)
            _require(owner and not node.users and node.args == ([], owner.args[4])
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
        if nodes[name].target in (torch.ops.aten.reshape.default, torch.ops.aten.pad.default):
            # A reshape or pad may prepare multiple nodes. Only its result carries the original site.
            values = {v for v in converted.fx_values.values()
                      if [s.data for s in getattr(v.owner, "attributes", {}).get("prov.original_sites", ())] == [name]}
        else:
            values = {converted.fx_values[n] for n in prepared.get(name, [name]) if n in converted.fx_values}
        _require(len(values) == 1, f"{name}: missing or ambiguous MLIR value")
        return values.pop()

    occurrences = {}
    for site, calls in origins.items():
        for name in calls:
            node = nodes[name]
            if node.target is torch.ops.aten.full.default:  # unused exponent constant
                continue
            value = resolve(name)
            operands = [n.name for n in torch.utils._pytree.tree_leaves((node.args, node.kwargs))
                        if isinstance(n, torch.fx.Node)]
            if node.target is torch.ops.merlin_contract.tile.default:
                _require(value.owner in verified, "unverified tile")
                verified.remove(value.owner)
            else:
                _require([s.data for s in value.owner.attributes.get("prov.original_sites", ())] == [name],
                         f"{name}: lost MLIR provenance")
            # Walk the data edge through the reshape and the padded im2col gather.
            edge = value.owner
            if node.target in (torch.ops.aten.im2col.default, torch.ops.aten.reshape.default):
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


def _input_panels(model, inputs):
    """Expose complete row and K panels at a direct live PACK edge, in row-major order."""
    if len(inputs) != 1:
        return inputs
    x, = inputs
    if (x.ndim not in (2, 3) or any(n != 1 for n in x.shape[:-2]) or any(n % 32 for n in x.shape[-2:])
            or x.shape[-2:] == (32, 32)):
        return inputs
    arg, = (n for n in model.graph.nodes if n.op == "placeholder")
    targets = {n.target for n in arg.users}
    if _pack not in targets or targets - {_pack, "_guards_fn"}:
        return inputs
    width = x.shape[-1] // 32
    parts = tuple(t.contiguous() for row in x.reshape(x.shape[-2:]).split(32, 0) for t in row.split(32, 1))
    with model.graph.inserting_before(arg):
        ports = tuple(model.graph.placeholder(f"{arg.name}_k{i}") for i in range(len(parts)))
    for user in list(arg.users):
        if user.target is _pack:
            user.update_arg(0, ports)
        else:
            with model.graph.inserting_before(user):
                rows = [model.graph.call_function(torch.cat, (ports[i:i + width], 1))
                        for i in range(0, len(ports), width)]
                whole = model.graph.call_function(torch.cat, (rows, 0)) if len(rows) > 1 else rows[0]
                user.replace_input_with(arg, model.graph.call_function(torch.reshape, (whole, tuple(x.shape))))
    model.graph.erase_node(arg)
    model.graph.set_codegen(torch.fx.graph.CodeGen())
    return parts


def _save(model, inputs, saved):
    # The bound panels and restore literals replace both frozen weight operands.
    # Leaving the old get_attrs live exports duplicate, unused inputs to the ABI.
    for node in model.graph.nodes:
        if node.op == "call_module" and isinstance(model.get_submodule(node.target), FrozenLinear):
            node.update_arg(2, None)
            node.update_arg(3, None)
            layer = model.get_submodule(node.target)
            # Expose the terminal output panels to Merlin before it verifies the ABI.
            if (type(layer) is FrozenLinear and len(layer.shifts) * node.meta["val"].shape[-2] > 32
                    and any(user.op == "output" and user.args[0] == (node,) for user in node.users)):
                layer.output_panels = True
            if hasattr(layer, "bias_0"):
                node.update_arg(4, None)
    model.graph.eliminate_dead_code()
    program = torch.export.export(torch.fx.GraphModule(model, model.graph), inputs)
    # Issue each pack beside its first consumer, so an image cut keeps an activation panel with its chain.
    order = {node: n for n, node in enumerate(program.graph.nodes)}
    for node in list(program.graph.nodes):
        if node.target is torch.ops.atlas_contract.pack_fp8.default and node.users:
            min(node.users, key=order.__getitem__).prepend(node)
    # Discharge the fixture's readout guards before placement. Keep the unused pack exponents for lineage.
    with torch.no_grad():
        program.module()(*inputs)

    def keep(node):
        if node.target is torch.ops.aten._assert_async.msg and node.args[1] in (_READOUT, _RESTORE):
            return False
        return node.is_impure() or node.target is torch.ops.aten.full.default

    program.graph.eliminate_dead_code(keep)
    program.graph_module.recompile()
    torch.export.save(program, saved)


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


def capture(oot, design, source, output, *, fixture=0, selected=None):
    """Capture one authenticated fixture and record operand identities before placement."""
    bundle = load_export(source)
    case = bundle.fixtures[fixture]
    original, inputs = load_saved_program(replace(bundle, fixtures=(case,)))
    _require(set(selected or {}) <= set(bundle.metadata["quantized_sites"]), "unknown unit selection site")
    bindings = {}
    model, reports = rewrite(original, quantizer(design, original, bundle, bindings, selected))
    _require(bindings and Counter(b["site"] for b in bindings.values()) == Counter(bundle.metadata["quantized_sites"]),
             "missing or duplicated contraction policy site")
    units = {b["site"]: b["unit"] for b in bindings.values()}
    recipe = _recipe(design, units.values())
    check_recipe(oot, design, recipe, units.values())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    saved = output / "deployed.pt2"
    inputs = _input_panels(model, inputs)
    _save(model, inputs, saved)
    deployed = torch.export.load(saved)
    origins = lineage(original, deployed, reports, bindings, design)
    with torch.no_grad():
        outputs = torch.utils._pytree.tree_leaves(_Reference(deployed.module()).run(*inputs))
    expected = _hardware_outputs(bundle, case, output / "goldens", units)
    logical = outputs
    if len(expected) == 1 and len(outputs) > 1:
        terminal, = next(n for n in original.graph.nodes if n.op == "output").args[0]
        width = len(bindings[terminal.name]["shifts"])
        logical = [_join([_join(outputs[i:i + width], 1) for i in range(0, len(outputs), width)], 0)]
    _require([_bytes(value) for value in logical] == expected,
             f"fixture {fixture}: authored output differs from sealed reference")
    evidence = {}
    if set(units.values()) == {"mxu1"} and any(n.target is torch.ops.atlas.qconv2d.default for n in original.graph.nodes):
        reference, evidence = _mxu1_outputs(bundle, case)
        _require(expected == [t.read_bytes() for t in reference], "inconsistent MXU1 fixture replay")
    rules = {**vector_capture.decompositions(), "aten.mul.Tensor": _multiply}
    # Unchanged host spans are verified separately from authored and window operations.
    checked = {r["site"] for r in reports} | {n.name for n in original.graph.nodes if n.target in _WINDOWS}
    device = {site: calls for site, calls in origins.items() if site in checked}
    converted, occurrences = convert_checked(deployed, inputs, device, design, rules, recipe=recipe)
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
        "host_operations": _host_operations(original),
    })
    return root
