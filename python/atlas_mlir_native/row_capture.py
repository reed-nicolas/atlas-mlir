"""Authored Atlas row calls and the frozen embedding exponent rule for atlas-torchao."""

import hashlib
import json
import sys
from dataclasses import replace
from functools import lru_cache
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from operator import attrgetter
from pathlib import Path

import numpy as np
import torch
from m2m.ir.decompositions import DecompResult
from m2m.quantize.authored import AuthoredRule, rewrite
from merlin.compiler.quantization.rows import RowQuantizer, softmax_rules
from merlin.contracts import load_design
from merlin.oot import designs
from xdsl.dialects.builtin import ArrayAttr, FloatAttr, IntegerAttr, StringAttr, f64, i64

from . import model_import
from .export_capture import _bytes, _require, convert_checked
from .source_ops import RowOp, SpanOp
from .tile_abi import MAPPING

_UNSELECTED = "expected a selected residual add"


def _call(node, target, arity):
    return (isinstance(node, torch.fx.Node) and node.op == "call_function" and node.target == target
            and len(node.args) == arity and not node.kwargs)


def _exponents(node, low, high):
    aten = torch.ops.aten
    reason = "integral exp2 needs a frozen int32 embedding cast to float32"
    if not _call(node, aten.exp2.default, 1):
        return reason
    cast, = node.args
    if not _call(cast, aten.to.dtype, 2) or cast.args[1] != torch.float32:
        return reason
    lookup = cast.args[0]
    if not _call(lookup, aten.embedding.default, 2):
        return reason
    table = lookup.args[0]
    if not isinstance(table, torch.fx.Node) or table.op != "get_attr":
        return reason
    values = dict(node.graph.owning_module.named_buffers()).get(table.target)
    if (values is None or values.dtype != torch.int32 or values.device.type != "cpu"
            or values.ndim != 2 or not values.numel()):
        return reason
    if int(values.min()) < low or int(values.max()) > high:
        return "integral exp2 requires normal finite FP32 powers within the design scale range"


class _IntegralExp2(torch.nn.Module):
    def __init__(self, low, high):
        super().__init__()
        self.low, self.high = low, high

    def forward(self, x):
        exponent = x.to(torch.int32)
        valid = (x == exponent.float()) & (x >= self.low) & (x <= self.high)
        torch._assert_async(valid.all(), "invalid integral exp2 exponent")
        # A normal power of two has a biased exponent and zero fraction bits.
        return ((exponent + 127) * (1 << 23)).view(torch.float32)


def integral_exp2_rule(design):
    low, high = design.reduction_policy(MAPPING)["scale"]["exponent"]
    # Intersect the selected scale policy with the IEEE binary32 normal range.
    low, high = max(low, -126), min(high, 127)
    return AuthoredRule(torch.ops.aten.exp2.default, _IntegralExp2(low, high),
                        lambda node: _exponents(node, low, high), "integral_exp2")


_references = {}


@lru_cache
def design_rows():
    """Load the rows module from the folder of the Atlas design that Merlin finds. register_rows checks its digest."""
    path, looked = designs.find("atlas", "spec/rows.py")
    _require(path, f"no Atlas row programs at {', '.join(map(str, looked))}")
    source = spec_from_file_location("_atlas_design", path.with_name("__init__.py"),
                                     submodule_search_locations=[str(path.parent)])
    sys.modules[source.name] = package = module_from_spec(source)  # rows imports its siblings when called
    source.loader.exec_module(package)
    return import_module(f"{source.name}.rows")


def register_rows(design, reference):
    """Bind the selected Atlas spec's rows module for eager execution and PT2 replay."""
    digest = design.sha256
    _require(design.name == "atlas" and design.software.get("row_programs")
             and load_design(Path(reference.__file__).parent).sha256 == digest, "row reference design mismatch")
    _references[digest] = reference
    return digest


def _array(x):
    data = x.view(torch.uint16) if x.dtype == torch.bfloat16 else x
    return data.detach().numpy()


def _reference(program, design_sha256):
    reference = _references.get(design_sha256)
    if reference is None:
        raise ValueError(f"{program} design mismatch")
    return reference


def _run(program, x, design_sha256, epsilon=None, **operands):
    inputs = {k: _array(v) for k, v in operands.items()}
    if epsilon is not None:
        inputs["epsilon"] = epsilon
    words = _reference(program, design_sha256).evaluate(program, _array(x), **inputs)
    return torch.from_numpy(words).view(torch.bfloat16).to(x.dtype)


@lru_cache
def spelled(program, width, design_sha256):
    """The design's spelling of a row reduction over the tiles of one logical row."""
    return _reference(program, design_sha256).span(program, width)


def _program_record(program, width, spec, design_sha256):
    """Identify a generated row program by its base design, its width, and its stages and lane tile."""
    lanes = _reference(program, design_sha256).lanes().tobytes()
    return {"program": program, "width": width, "design_sha256": design_sha256,
            "stages_sha256": hashlib.sha256(json.dumps(spec, sort_keys=True).encode() + lanes).hexdigest()}


def row_programs(design, deployed):
    """Generate again, from the design on disk, each row program that a saved graph calls."""
    rows = design_rows()
    pin = register_rows(design, rows)
    calls = [n.args for n in deployed.graph.nodes if n.target == torch.ops.atlas_contract.row_span.default]
    _require(all(args[-1] == pin for args in calls), "row design mismatch")
    return [_program_record(program, width, rows.span(program, width), pin)
            for program, width in sorted({args[1:3] for args in calls})]


@torch.library.custom_op("atlas_contract::row_span", mutates_args=())
def row_span(tiles: list[torch.Tensor], program: str, width: int, eps: float | None, index: int,
             design_sha256: str) -> torch.Tensor:
    spec = spelled(program, width, design_sha256)
    names = [name for name in spec["inputs"] if name != "epsilon"]
    _require(len(tiles) == len(names) and all(t.dtype == torch.bfloat16 and t.shape == (32, 32) for t in tiles),
             "expected the BF16 tiles of a spelled row")
    first, *rest = (_array(t) for t in tiles)
    scalars = {} if eps is None else {"epsilon": eps}
    outputs = _reference(program, design_sha256).evaluate(spec, first, **scalars, **dict(zip(names[1:], rest)))
    words = np.ascontiguousarray(np.broadcast_to(outputs[index], (32, 32)))
    return torch.from_numpy(words).view(torch.bfloat16)


@row_span.register_fake
def _fake_span(tiles, *args):
    return torch.empty_like(tiles[0], memory_format=torch.contiguous_format)


@torch.library.custom_op("atlas_contract::softmax", mutates_args=())
def softmax(x: torch.Tensor, design_sha256: str) -> torch.Tensor:
    return _run("softmax", x, design_sha256)


@torch.library.custom_op("atlas_contract::rms_norm", mutates_args=())
def rms_norm(x: torch.Tensor, eps: float, design_sha256: str) -> torch.Tensor:
    return _run("rms_norm", x, design_sha256, eps)


@torch.library.custom_op("atlas_contract::layer_norm", mutates_args=())
def layer_norm(x: torch.Tensor, eps: float, design_sha256: str) -> torch.Tensor:
    return _run("layer_norm", x, design_sha256, eps)


@torch.library.custom_op("atlas_contract::residual_add", mutates_args=())
def residual_add(x: torch.Tensor, y: torch.Tensor, design_sha256: str) -> torch.Tensor:
    _require(x.dtype == y.dtype == torch.bfloat16 and x.ndim >= 2 and x.shape == y.shape,
             "expected matching BF16 residual tiles")
    return _run("residual_add", x, design_sha256, residual=y)


@torch.library.custom_op("atlas_contract::phase", mutates_args=())
def phase(steps: torch.Tensor, frequencies: torch.Tensor, design_sha256: str) -> torch.Tensor:
    _require(steps.dtype == torch.int64 and frequencies.dtype == torch.float32
             and steps.ndim == frequencies.ndim == 2 and steps.shape[1] == frequencies.shape[0] == 1,
             "expected a timestep column and frequency row")
    return _run("phase", steps.float(), design_sha256, frequencies=frequencies)


@phase.register_fake
def _fake_phase(steps, frequencies, design_sha256):
    return frequencies.new_empty((steps.shape[0], frequencies.shape[1]))


@torch.library.custom_op("atlas_contract::unary", mutates_args=())
def unary(x: torch.Tensor, program: str, design_sha256: str) -> torch.Tensor:
    return _run(program, x, design_sha256)


@unary.register_fake
@residual_add.register_fake
@softmax.register_fake
@rms_norm.register_fake
@layer_norm.register_fake
def _fake(x, *args):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _tensor(node, *dtypes):
    x = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    if (isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.dtype in dtypes
            and x.ndim and all(type(d) is int and d > 0 for d in x.shape)):
        return x


class _Binary(torch.nn.Module):
    def __init__(self, operation, digest):
        super().__init__()
        self.operation, self.digest = operation, digest

    def forward(self, x, y):
        return self.operation(x, y, self.digest)


def residual_rule(design, selected):
    """Only admit adds identified as residuals by the caller's site policy."""
    target = torch.ops.aten.add.Tensor

    def check(node):
        if not selected(node):
            return _UNSELECTED
        if not _call(node, target, 2):
            return "expected a residual add with unit alpha"
        x, y = (_tensor(arg, torch.bfloat16) for arg in node.args)
        if x is None or y is None or x.ndim < 2 or x.shape != y.shape:
            return "expected matching BF16 residual tiles"

    return AuthoredRule(target, _Binary(residual_add, design.sha256), check, "residual_add")


class _Unary(torch.nn.Module):
    def __init__(self, program, digest):
        super().__init__()
        self.program, self.digest = program, digest

    def forward(self, x, *, approximate="none"):
        if isinstance(x, tuple):
            return tuple(unary(panel, self.program, self.digest) for panel in x)
        return unary(x, self.program, self.digest)


def _activation(node):
    if len(node.args) != 1 or _tensor(node.args[0], torch.float32, torch.bfloat16) is None:
        return "expected static CPU FP32 or BF16 activation input"
    if node.target == torch.ops.aten.gelu.default:
        if set(node.kwargs) - {"approximate"} or node.kwargs.get("approximate", "none") not in ("none", "tanh"):
            return "expected erf or tanh GELU"
    elif node.kwargs:
        return "unexpected activation arguments"


def _phase(node):
    aten = torch.ops.aten
    reason = "expected a live timestep column times a frequency row feeding only sine and cosine"
    if not _call(node, aten.mul.Tensor, 2) or len(node.users) != 2:
        return reason
    steps, freq = node.args
    t, f = _tensor(steps, torch.int64), _tensor(freq, torch.float32)
    if t is None or f is None or t.ndim != 2 or f.ndim != 2 or t.shape[1] != 1 or f.shape[0] != 1:
        return reason
    if (not _call(steps, aten.unsqueeze.default, 2) or steps.args[0].op != "placeholder"
            or steps.args[1] not in (1, -1)):
        return reason
    if {user.target for user in node.users} != {aten.sin.default, aten.cos.default}:
        return reason
    if any(user.kwargs or len(user.args) != 1 for user in node.users):
        return reason
    # The second check sees the two annotations made by this quantizer.
    if any("quantization_annotation" in user.meta and
           user.meta.get("m2m_authored_annotation", {}).get("status") != "admitted" for user in node.users):
        return reason
    pending, seen = [freq], set()
    while pending:
        value = pending.pop()
        if value.op == "placeholder":
            return "frequency row depends on a live input"
        if value.op != "get_attr" and (value.op != "call_function" or value.is_impure()):
            return "frequency row must be a closed, deterministic expression"
        seen.add(value)
        pending.extend(arg for arg in value.all_input_nodes if arg not in seen)


def _trig(node):
    source = node.args[0].meta.get("m2m_authored_annotation", {})
    if source.get("rule") != "phase" or source.get("status") not in ("admitted", "replaced"):
        return "expected an authored phase product"


def timestep_rules(design):
    aten = torch.ops.aten
    digest = design.sha256
    return [AuthoredRule(aten.mul.Tensor, _Binary(phase, digest), _phase, "phase"),
            AuthoredRule(aten.sin.default, _Unary("sin", digest), _trig, "sin"),
            AuthoredRule(aten.cos.default, _Unary("cos", digest), _trig, "cos")]


class Spell(torch.nn.Module):
    """Spell a row reduction over the row-major padded panels of rows of one logical width."""

    def __init__(self, program, design_sha256, width):
        super().__init__()
        self.program, self.digest, self.width = program, design_sha256, width
        self.register_buffer("lanes", torch.from_numpy(_reference(program, design_sha256).lanes()).view(torch.bfloat16))

    def forward(self, tiles, eps=None):
        count = -(-self.width // 32)
        lanes = [self.lanes] if "lanes" in spelled(self.program, self.width, self.digest)["inputs"] else []
        return tuple(row_span([*tiles[i:i + count], *lanes], self.program, self.width, eps, index, self.digest)
                     for i in range(0, len(tiles), count) for index in range(count))


ACTIVATIONS = {torch.ops.aten.silu.default: "silu", torch.ops.aten.sigmoid.default: "sigmoid",
               torch.ops.aten.gelu.default: "gelu_tanh"}


def quantizer(design, reference, *, extra_rules=(), quantizer_type=RowQuantizer):
    digest = register_rows(design, reference)
    activations = [AuthoredRule(target, _Unary(name, digest), _activation, name)
                   for target, name in ACTIVATIONS.items()]
    return quantizer_type(
        lambda x, eps: rms_norm(x, eps, digest),
        lambda x, eps: layer_norm(x, eps, digest),
        extra_rules=[*softmax_rules(lambda x: softmax(x, digest)), *activations, *extra_rules],
    )


def claim_row(site, node, digest, claim):
    """Check the saved row call against the original overload and scalar arguments."""
    aten, contract = torch.ops.aten, torch.ops.atlas_contract
    if site.op == "call_module":  # The row-only replay starts at the rewritten graph.
        rule = site.meta["m2m_authored_annotation"]["rule"]
    elif site.target in ACTIVATIONS:
        rule = ACTIVATIONS[site.target]
    elif site.target in (aten.softmax.int, aten._softmax.default):
        rule = "softmax"
    else:
        _require(site.target in (aten.rms_norm.default, aten.layer_norm.default), "unknown authored row")
        rule = "rms_norm" if site.target == aten.rms_norm.default else "layer_norm"
    if rule in ("rms_norm", "layer_norm"):
        value, eps, pin = claim(node, getattr(contract, rule).default)
        _require(eps == _epsilon(site, rule == "rms_norm"), "changed normalization epsilon")
    elif rule == "softmax":
        value, pin = claim(node, contract.softmax.default)
    else:
        if isinstance(node, tuple):
            return site.args[0], tuple(claim_row(site, part, digest, claim)[1] for part in node)
        value, program, pin = claim(node, contract.unary.default)
        _require(program == rule, "changed activation")
    _require(pin == digest, "changed row design")
    return site.args[0], value


def _epsilon(site, rms):
    index = 3 if rms else 4
    eps = site.args[index] if len(site.args) > index else None
    if eps is None:
        return torch.finfo(torch.float32).eps if rms else 1e-5
    return eps


def expand_rows(converted, design):
    """Expand verified row calls before Merlin's ordinary elementwise discovery.

    Return the record of each generated row program.
    """
    from m2m.ir.text import module_to_text
    from merlin.compiler.interface.rows import emit_rows
    from xdsl.rewriter import Rewriter

    rows = [op for op in converted.module.walk() if isinstance(op, RowOp)]
    spans, records = {}, {}
    for op in converted.module.walk():
        if isinstance(op, SpanOp):
            _require(op.design_sha256.data == design.sha256, "row design mismatch")
            eps = () if op.epsilon is None else (torch.tensor(op.epsilon.value.data, dtype=torch.bfloat16)
                                                 .view(torch.uint16).item(),)
            spans.setdefault((op.program.data, op.width.value.data, eps, *op.tiles), []).append(op)
    for (program, width, eps, *_), group in spans.items():
        spec = spelled(program, width, design.sha256)
        records[program, width] = _program_record(program, width, spec, design.sha256)
        # The design checks the spelled program as it checks a declared one.
        view = replace(design, software={**design.software, "row_programs": {
            program: {part: spec[part] for part in ("inputs", "stages")}}})
        # Expanding an earlier row replaced its results, so read the operands now.
        stages = emit_rows(view, program, *group[0].tiles, *eps)
        values = {name: stage.results[0] for (name, *_), stage in zip(spec["stages"], stages[1::2], strict=True)}
        # Every stage serves all output tiles of the row.
        sites = dict.fromkeys(site for op in group for site in op.attributes.get("prov.original_sites", ()))
        for stage in stages[1::2]:
            stage.attributes.update({k: v for k, v in group[0].attributes.items() if k.startswith("prov.")})
            stage.attributes["prov.original_sites"] = ArrayAttr(sites)
        for op in group:
            Rewriter.replace_op(op, stages if op is group[0] else [], [values[spec["outputs"][op.index.value.data]]])
    for op in rows:
        _require(op.design_sha256.data == design.sha256, "row design mismatch")
        inputs = list(op.operands)
        if op.epsilon is not None:
            width = op.input.type.get_shape()[-1]
            inputs.extend(torch.tensor([1 / width, op.epsilon.value.data], dtype=torch.bfloat16)
                          .view(torch.uint16).tolist())
        stages = emit_rows(design, op.program.data, *inputs)
        for stage in stages[1::2]:
            stage.attributes.update({k: v for k, v in op.attributes.items() if k.startswith("prov.")})
        Rewriter.replace_op(op, stages)
    if rows or spans:
        converted.module.verify()
        converted.mlir_text = module_to_text(converted.module)
    return [records[key] for key in sorted(records)]


def lineage(model, deployed, reports, digest):
    """Match the rewritten FX operands to the saved calls, starting at the actual returns."""
    inputs = [n for n in model.graph.nodes if n.op == "placeholder"]
    live = dict(zip(inputs, deployed.graph_signature.user_inputs, strict=True))
    frozen = {s.arg.name: s.target for s in deployed.graph_signature.input_specs}
    claimed, seen, receipt = {}, {}, {}
    contract = torch.ops.atlas_contract
    aten = torch.ops.aten

    def authored(site, node):
        report = site.meta["m2m_authored_annotation"]
        rule = report["rule"]
        label = site.meta["custom"]["m2m_lineage"]
        _require(report["site"] in label, f"{site.name}: inconsistent source lineage")
        calls = []

        def claim(call, target):
            _require(call.op == "call_function" and call.target == target and not call.kwargs,
                     f"{site.name}: changed call for {rule}")
            _require((call.meta.get("custom") or {}).get("m2m_lineage") == label,
                     f"{site.name}: inconsistent lineage")
            calls.append(call.name)
            return call.args

        def literal(call, target, value):
            arg, pin = claim(call, target)
            _require(pin == value, "changed integral exp2 literal")
            return arg

        if rule == "integral_exp2":
            arg = literal(node, aten.view.dtype, torch.float32)
            arg = literal(arg, aten.mul.Tensor, 1 << 23)
            arg = literal(arg, aten.add.Tensor, 127)
            arg = literal(arg, aten.to.dtype, torch.int32)
        elif rule in ("phase", "residual_add"):
            arg, rhs, pin = claim(node, getattr(contract, rule).default)
            _require(pin == digest, "changed row design")
            match(site.args[1], rhs)
        else:
            _, arg = claim_row(site, node, digest, claim)
        match(site.args[0], arg)
        receipt[report["site"]] = calls[::-1]

    def match(site, node):
        _require(isinstance(node, torch.fx.Node) and claimed.setdefault(node, site) is site,
                 "changed operand edge")
        if site in seen:
            _require(seen[site] is node, "changed shared operand")
            return
        seen[site] = node
        if site.op == "placeholder":
            _require(node.op == "placeholder" and node.name == live[site], "changed input edge")
        elif site.op == "get_attr":
            key = site.target
            _require(node.op == "placeholder" and frozen[node.name] == key, "changed frozen operand")
            value = attrgetter(key)(model)
            actual = deployed.state_dict.get(key, deployed.constants.get(key))
            _require(actual is not None and actual.shape == value.shape and actual.dtype == value.dtype
                     and _bytes(actual) == _bytes(value), f"changed frozen bytes for {key}")
        elif site.op == "call_module":
            authored(site, node)
        else:
            _require(site.op == node.op and site.target == node.target, f"{site.name}: changed operation")
            args, spec = torch.utils._pytree.tree_flatten((site.args, site.kwargs))
            values, other = torch.utils._pytree.tree_flatten((node.args, node.kwargs))
            _require(spec == other, f"{site.name}: changed arguments")
            for a, b in zip(args, values, strict=True):
                if isinstance(a, torch.fx.Node):
                    match(a, b)
                else:
                    _require(a == b, f"{site.name}: changed literal")

    def output(graph):
        return next(n for n in graph.nodes if n.op == "output")

    match(output(model.graph), output(deployed.graph))
    selected = []
    for report in reports:
        if report["status"] == "replaced":
            selected.append(report["site"])
        else:
            # The phase and residual policies share overloads with ordinary arithmetic.
            _require(report["rule"] == "phase" or report["reason"] == _UNSELECTED,
                     f'{report["site"]}: refused authored site ({report["reason"]})')
    _require(len(selected) == len(receipt) and set(selected) == receipt.keys(), "missing or duplicate authored site")
    _require(all(n in claimed for n in deployed.graph.nodes if str(n.target).startswith("atlas_contract.")),
             "unclaimed authored call")
    return receipt


def decompositions(design):
    """Keep authored rows and the exporter's native operations typed through import."""
    def lower(operands, meta, name):
        args = meta["_fx_args"]
        program = meta["_fx_schema"].name.removeprefix("atlas_contract::")
        _require(args[-1] == design.sha256, f"{name}: row design mismatch")
        attrs = {"design_sha256": StringAttr(args[-1])}
        if program == "unary":
            program = args[1]
        elif program in ("rms_norm", "layer_norm"):
            attrs["epsilon"] = FloatAttr(args[1], f64)
        attrs["program"] = StringAttr(program)
        op = RowOp.create(operands=operands, result_types=meta["_fx_result_types"], attributes=attrs)
        return DecompResult(ops=[op], result=op.result, pattern_hint="row")

    def span(operands, meta, name):
        tiles, program, width, eps, index, digest = meta["_fx_args"]
        _require(digest == design.sha256 and len(operands) == len(tiles), f"{name}: row design mismatch")
        attrs = {"program": StringAttr(program), "design_sha256": StringAttr(digest),
                 **({} if eps is None else {"epsilon": FloatAttr(eps, f64)}),
                 "width": IntegerAttr(width, i64), "index": IntegerAttr(index, i64)}
        op = SpanOp.create(operands=operands, result_types=meta["_fx_result_types"], attributes=attrs)
        return DecompResult(ops=[op], result=op.result, pattern_hint="row")

    targets = ("unary", "softmax", "rms_norm", "layer_norm", "phase", "residual_add")
    return {**model_import.decompositions(), **{f"atlas_contract.{op}.default": lower for op in targets},
            "atlas_contract.row_span.default": span}


def capture(design, reference, source, inputs, expected, path, *, extra_rules=()):
    """Replay one sealed FX fixture and verify the imported MLIR operands."""
    model, reports = rewrite(source, quantizer(design, reference, extra_rules=extra_rules))
    program = torch.export.export(model, inputs)
    torch.export.save(program, path)
    deployed = torch.export.load(path)
    origins = lineage(model, deployed, reports, design.sha256)
    with torch.no_grad():
        outputs = torch.utils._pytree.tree_leaves(deployed.module()(*inputs))
    _require(len(outputs) == len(expected) and all(
        _bytes(value) == sealed for value, sealed in zip(outputs, expected, strict=True)
    ), "authored output differs from sealed reference")
    convert_checked(deployed, inputs, origins, design, decompositions(design))
    return deployed, origins
