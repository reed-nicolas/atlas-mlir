"""Bind the typed source operations of an authenticated Atlas capture."""

import json
from functools import cached_property
from math import prod

from xdsl.dialects.arith import ConstantOp, FastMathFlagsAttr
from xdsl.dialects.builtin import FloatAttr, NoneAttr, TensorType, bf16, f32
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.dialects.tensor import CollapseShapeOp, EmptyOp, ExpandShapeOp, SplatOp
from xdsl.ir import Block, BlockArgument
from xdsl.ir.affine import AffineExpr, AffineMap

from .authored_quantize import plan_for
from .exact_float_device import MAX_SOURCE_ELEMENTS
from .families import (
    DEVICE_OPS, LAYOUT_SOURCES, QK_SCALE, VPU_SOURCES, bf16_literal_word, bind_norm, family, source_families, source_family, standalone_operand_maps,
    vpu_implementation,
)
from .mixed_linalg import LinalgSource, _at
from .source_ops import Atlas, QKMatmulOp


def _literals(op):
    return {key.removeprefix("m2m.literal."): json.loads(value.data)
            for key, value in op.attributes.items() if key.startswith("m2m.literal.")}


def _flat_reshape(op):
    if not isinstance(op, ExpandShapeOp) or len(op.operands) != 1:
        return None
    flat = op.operands[0]
    collapse = flat.owner
    if (not isinstance(collapse, CollapseShapeOp) or not flat.has_one_use()
            or collapse.attributes.get("prov.original_sites") != op.attributes.get("prov.original_sites")):
        return None
    source, result = collapse.operands[0], op.results[0]
    if any(not isinstance(v.type, TensorType) or v.type.element_type != bf16
           or not isinstance(v.type.encoding, NoneAttr) for v in (source, flat, result)):
        return None
    before, after = source.type.get_shape(), result.type.get_shape()
    if (flat.type.get_shape() != (prod(before),) or prod(before) != prod(after)
            or tuple(op.static_output_shape.get_values()) != after):
        return None
    for reshape, shape in ((collapse, before), (op, after)):
        groups = tuple(tuple(i.value.data for i in group) for group in reshape.reassociation)
        if groups != (tuple(range(len(shape))),):
            return None
    return source, collapse


def _unary_body(generic):
    block = generic.body.block
    *computes, terminator = block.ops
    live = set(terminator.operands)
    for inner in reversed(computes):
        if len(inner.results) != 1 or inner.results[0] not in live:
            return False
        live.remove(inner.results[0])
        live.update(inner.operands)
    return live == {block.args[0]}


def vpu_operand_maps(row, op):
    """Derive the allowed source operand maps for the first stage of a VPU row."""
    return standalone_operand_maps(row, op.results[0].type.get_shape(),
                                   tuple(value.type.get_shape() for value in op.inputs))


def _stage(op, body, site, shape, operand_maps):
    """Check one parallel generic with the admitted operand maps and a fresh output."""
    if (op.name != "linalg.generic" or len(op.outputs) != 1 or len(op.results) != 1
            or not isinstance(op.results[0].type, TensorType)):
        return False
    block = op.body.block
    ops = tuple(block.ops)
    if tuple(inner.name for inner in ops) != body:
        return False
    if len(op.inputs) == 2:
        if len(ops) != 2:
            return False
        compute, terminator = ops
        if (tuple(compute.operands) != tuple(block.args[:2])
                or len(compute.results) != 1
                or tuple(terminator.operands) != tuple(compute.results)):
            return False
    rank = len(shape)
    maps = tuple(AffineMap(rank, 0, tuple(AffineExpr.constant(0) if axis is None else AffineExpr.dimension(axis)
                                         for axis in axes)) for axes in operand_maps)
    return (getattr(op.outputs[0].owner, "name", None) == "tensor.empty" and op.outputs[0].has_one_use()
            and op.attributes.get("prov.original_sites") == site
            and op.results[0].type == op.outputs[0].type and op.results[0].type.get_shape() == shape
            and len(op.inputs) == len(maps)
            and tuple(m.data for m in op.indexing_maps) == (*maps, AffineMap.identity(rank))
            and len(op.iterator_types) == rank
            and all(it.data.value == "parallel" for it in op.iterator_types))


def _literal_splat(value, result, site, literal):
    splat = value.owner
    if (not isinstance(splat, SplatOp) or value.type != result or splat.dynamicSizes
            or not value.has_one_use() or splat.attributes.get("prov.original_sites") != site):
        return False
    scalar = splat.input
    constant = scalar.owner
    return (isinstance(constant, ConstantOp) and scalar.type == bf16 and scalar.has_one_use()
            and constant.attributes.get("prov.original_sites") == site
            and isinstance(constant.value, FloatAttr)
            and constant.value.type == bf16 and literal["dtype"] == "bf16" and type(literal["bits"]) is int
            and literal["bits"] == bf16_literal_word(constant.value.value.data))


def _match(op, row, site, literal):
    if not row.lowered or row.literals and _literals(op) != dict(row.literals):
        return None
    chain = [op]
    while len(chain) < len(row.lowered):
        producer = chain[0].inputs[0].owner if len(chain[0].inputs) == 1 else None
        if getattr(producer, "name", None) != "linalg.generic" or not producer.results[0].has_one_use():
            return None
        chain.insert(0, producer)
    result = op.results[0].type
    input_dtype, result_dtype = row.cast[:2] if row.cast else ("bf16", "bf16")
    if not isinstance(result, TensorType) or str(result.element_type) != result_dtype:
        return None
    inputs = chain[0].inputs
    if (len(set(inputs)) != len(inputs) or any(not isinstance(v.type, TensorType)
            or str(v.type.element_type) != input_dtype or v.type.encoding != result.encoding for v in inputs)):
        return None
    maps = vpu_operand_maps(row, chain[0])
    shape = result.get_shape()
    identity = (tuple(range(len(shape))),)
    if maps is None or any(
        _at(generic, "prov.aten") != _at(op, "prov.aten")
        or not _stage(generic, body, site, shape, maps if index == 0 else identity)
        for index, (generic, body) in enumerate(zip(chain, row.lowered, strict=True))
    ):
        return None
    if row.cast and prod(shape) >= MAX_SOURCE_ELEMENTS:
        return None
    if (row.arithmetic_sha256 or row.cast) and any(not _unary_body(generic) for generic in chain):
        return None
    if row.cast:
        block = op.body.block
        cast, yielded = block.ops
        if (len(block.args) != 2 or str(block.args[0].type) != input_dtype or str(block.args[1].type) != result_dtype
                or str(cast.results[0].type) != result_dtype or tuple(yielded.operands) != tuple(cast.results)):
            return None
    if literal is not None:
        position = literal["operand"]
        if (not row.standalone_broadcast or type(position) is not int or position not in (0, 1)
                or inputs[1 - position].type != result
                or not _literal_splat(inputs[position], result, site, literal)):
            return None
        inputs = (inputs[1 - position],)
    if row.literals and chain[0].body.block.last_op.prev_op.name == "math.powf":
        compute = chain[0].body.block.last_op.prev_op
        base, exponent = compute.operands
        constant = exponent.owner
        if (base is not chain[0].body.block.args[0] or not isinstance(constant, ConstantOp)
                or not isinstance(constant.value, FloatAttr)
                or constant.value.value.data != dict(row.literals)["exponent"]):
            return None
    for value in inputs:
        producer = family(getattr(value.owner, "name", None))
        if ((producer is not None and producer.placement == "device"
             and producer.name not in row.standalone_device_producers)
                or getattr(value.owner, "attributes", {}).get("prov.original_sites") == site):
            return None
    return row, chain


def vpu_match(op, literal=None):
    """(row, chain) for a standalone elementwise source op ending at OP, or None."""
    site = op.attributes.get("prov.original_sites")
    if op.name != "linalg.generic" or site is None or len(site) != 1 or len(op.results) != 1:
        return None
    for row in source_families(_at(op, "prov.aten")):
        if (match := _match(op, row, site, literal)) is not None:
            return match
    return None


def vpu_row(op):
    match = vpu_match(op)
    return match and match[0]


def _qk_scale_match(op, source_sites):
    if (not source_sites or op.name != "linalg.generic" or op.library_call is not None
            or _at(op, "prov.aten") != QK_SCALE.source or len(op.inputs) != 2):
        return None
    site = op.attributes.get("prov.original_sites", ())
    if len(site) != 1 or (producer_site := source_sites.get(site.data[0].data)) is None:
        return None
    scores, literal = op.inputs
    producer, splat = scores.owner, literal.owner
    if (not isinstance(producer, QKMatmulOp) or not scores.has_one_use()
            or [name.data for name in producer.attributes.get("prov.original_sites", ())] != [producer_site]
            or getattr(splat, "name", None) != "tensor.splat" or not literal.has_one_use()):
        return None
    scalar, = splat.operands
    constant = scalar.owner
    if (not isinstance(constant, ConstantOp) or not scalar.has_one_use()
            or not isinstance(constant.value, FloatAttr) or scalar.type != f32
            or constant.value.value.data != QK_SCALE.literals[0][1]):
        return None
    result = scores.type
    if (not isinstance(result, TensorType) or result.element_type != f32 or literal.type != result
            or any(member.attributes.get("prov.original_sites") != site for member in (constant, splat))):
        return None
    shape = result.get_shape()
    identity = tuple(range(len(shape)))
    if (not _stage(op, ("arith.mulf", "linalg.yield"), site, shape, (identity, identity))
            or op.results[0].type != result):
        return None
    product = op.body.block.first_op
    if (tuple(arg.type for arg in op.body.block.args) != (f32, f32, f32)
            or product.results[0].type != f32 or product.fastmath != FastMathFlagsAttr("none")):
        return None
    return producer, constant, splat, op.outputs[0].owner


def _staged_bounds(row, members, root, literal):
    from m2m.ir.cpu_reduction import default_x86_bf16_layer_norm
    from m2m.ir.decompositions import build_layer_norm_body
    from .softmax_source import softmax_templates
    from .authored_rmsnorm import rms_norm_body

    shape = root[0].type.get_shape()
    if not shape or any(size <= 0 for size in shape):
        return None
    args = Block(arg_types=[value.type for value in root]).args
    if row.name == "softmax":
        marked = [member for member in members if _at(member, "prov.atlas_precision") == "chip_bf16"]
        if len(marked) != 1 or len(args) != 1:
            return None
        axis = int(_at(marked[0], "prov.atlas_axis") or "-1")
        if not 0 <= axis < len(shape) or shape[axis] > 1024:
            return None
        templates = softmax_templates(args[0], axis)
        return row, args, templates, shape[axis], prod(shape[axis + 1:])
    if not literal or not literal["primary_only"]:
        return None
    suffix = tuple(literal["shape"])
    limit = 2048 if row.name == "rms_norm" else 1024
    if not suffix or shape[-len(suffix):] != suffix or prod(suffix) > limit:
        return None
    names = ("x", *({"weight": "w", "bias": "b"}[name] for name in literal["affine"]))
    if len(args) != len(names) or any(value.type.get_shape() != suffix for value in root[1:]):
        return None
    epsilon = literal["epsilon"]
    try:
        row = bind_norm(row, epsilon, literal["affine"])
    except ValueError:
        return None
    if row.inputs != names:
        return None
    operands = dict(zip(names, args, strict=True))
    x, w, b = operands["x"], operands.get("w"), operands.get("b")
    if row.name == "rms_norm":
        templates = [rms_norm_body(x, w, suffix, epsilon)]
        if len(suffix) == 1 and suffix[0] >= 8:
            templates.append(rms_norm_body(x, w, suffix, epsilon, inner_sum=True))
    else:
        templates = [build_layer_norm_body(x, w, b, eps=epsilon, k=len(suffix))]
        if len(suffix) == 1 and str(x.type.element_type) == "bf16":
            templates.append(default_x86_bf16_layer_norm(x, w, b, epsilon))
    return row, args, templates, prod(suffix), 1


def staged_match(op, precision, literals, source_sites):
    from .authored_capture import _external_tensors, _matches_computation

    if precision != "chip_bf16":
        return None
    site = op.attributes.get("prov.original_sites")
    if site is None or len(site) != 1 or len(op.results) != 1:
        return None
    result_type = op.results[0].type
    if not isinstance(result_type, TensorType) or result_type.element_type != bf16:
        return None
    name = site.data[0].data
    literal = literals.get(name)
    fused_rms = literal and literal["target"] == "aten.rms_norm.default"
    target = literal["target"] if fused_rms else _at(op, "prov.aten")
    row = source_family(target)
    if row is None or row.plan != "staged_row" or source_sites.get(name) != row.name:
        return None
    if op.next_op is not None and op.next_op.attributes.get("prov.original_sites") == site:
        return None
    members = [op]
    previous = op.prev_op
    while (previous is not None and previous.attributes.get("prov.original_sites") == site
           and (fused_rms or _at(previous, "prov.aten") == target)):
        members.append(previous)
        previous = previous.prev_op
    members.reverse()
    internal = {nested for member in members for nested in member.walk()}
    if any(use.operation not in internal for member in members[:-1]
           for result in member.results for use in result.uses):
        return None
    root = list(_external_tensors(members))
    if not root or any(value.type.element_type != bf16 for value in root):
        return None
    bounds = _staged_bounds(row, members, root, literal)
    if bounds is None:
        return None
    row, args, templates, width, stride = bounds
    for template in templates:
        if (template is not None and template[1].type == result_type
                and _matches_computation(members, template[0], root, args)):
            return row, members, root, width, stride
    return None


class TypedSource(LinalgSource):
    dialects = (Atlas,)
    device_operations = (*DEVICE_OPS, *VPU_SOURCES)
    vpu_literals = {}

    def __init__(self, path, *, arguments, values, image_selection=None):
        self.image_selection = image_selection
        self.unproved_contraction = False
        self.vpu_matches = {}
        super().__init__(path, arguments=arguments, values=values)

    def vpu_literal(self, op):
        sites = op.attributes.get("prov.original_sites", ())
        if self.vpu_literals and len(sites) == 1:
            site, = sites
            return self.vpu_literals.get(site.data)

    def target(self, op, implementation):
        from .authored_application import _DEVICE_BUILDERS

        row = family(implementation)
        if row is not None and row.kwargs:
            literals = _literals(op)
            if any(literals.get(name, default) != expected for name, expected, default in row.kwargs):
                return "host"
            if row.name == "quantize_act":
                plan = plan_for(op, literals)
                if plan is None or not (plan.batches() or plan.split()):
                    return "host"
        target = super().target(op, implementation)
        if self.image_selection is not None and target == "device" and row is not None and row.name in _DEVICE_BUILDERS:
            # Typed contractions already use MXU1. A refusal leaves the mixed route
            # intact, and application publication still requires proved image bytes.
            if not self.image_selection.allows(_DEVICE_BUILDERS[row.name], self, op, "proof"):
                self.unproved_contraction = True
        return target

    def covers(self, op):
        literal = self.vpu_literal(op)
        match = self._vpu_match(op, literal)
        if match is None:
            return ()
        chain = match[1]
        covered = (*chain[:-1], *(generic.outputs[0].owner for generic in chain))
        if literal is not None:
            splat = chain[0].inputs[literal["operand"]].owner
            covered += (splat.input.owner, splat)
        return covered

    def _vpu_match(self, op, literal):
        from .authored_application import _cast_phase, _vpu_phase

        selection = self.image_selection
        if selection is not None and op in selection.excluded:
            return None
        if op not in self.vpu_matches:
            match = vpu_match(op, literal)
            if match is not None:
                row, chain = match
                if row.cast:
                    shape = op.results[0].type.get_shape()
                    if selection is None or not selection.allows(_cast_phase, row, shape, "proof", operation=op):
                        match = None
                elif selection is not None and not selection.allows(
                        _vpu_phase, row, op, "proof", operation=op,
                        operand_maps=vpu_operand_maps(row, chain[0]), literal=literal):
                    match = None
            self.vpu_matches[op] = match
        return self.vpu_matches[op]

    def implementation(self, op, decls):
        if family(op.name) is not None:
            return op.name
        if op.name.startswith("atlas."):
            raise ValueError(f"unsupported authored mixed operation {op.name}")
        if (match := self._vpu_match(op, self.vpu_literal(op))) is not None:
            return vpu_implementation(match[0])
        return super().implementation(op, decls)


class AuthoredSource(TypedSource):
    """Check prepared typed operations against the authenticated export binding."""

    device_operations = (*TypedSource.device_operations, *LAYOUT_SOURCES)

    def __init__(self, path, *, arguments, values, receipt, image_selection):
        self.reduction_precision = receipt["atlas"].get("reduction_precision")
        self.norm_literals = receipt["atlas"].get("norm_literals", {})
        self.staged_source_sites = receipt["atlas"].get("staged_source_sites", {})
        self.vpu_literals = receipt["atlas"].get("vpu_literals", {})
        self.qk_scale_sites = receipt["atlas"].get("qk_scale_sites", {})
        self.staged = {}
        self.permutation_sites = receipt["atlas"].get("permutation_sites", {})
        self.concat_sites = receipt["atlas"].get("concat_sites", {})
        self.repeat_reshape_sites = receipt["atlas"].get("repeat_reshape_sites", {})
        self.layouts = {}
        self.layout_inputs = {}
        self.vpu_matches = {}
        self.qk_scales = {}
        super().__init__(path, arguments=arguments, values=values, image_selection=image_selection)
        self.quantizer_reference_sites = receipt["atlas"].get("quantizer_reference_sites", {})
        calls = receipt["atlas"]["calls"]
        typed = [op for op in self.block.ops if family(op.name) is not None]
        if len(calls) != len(typed):
            raise ValueError("typed Atlas operation count differs from authenticated source")
        producers = self._source_results.copy()
        for op, call in zip(typed, calls, strict=True):
            if (f"{op.name}.default" != call["target"]
                    or op.attributes["m2m.schema"].data != call["schema"]
                    or [site.data for site in op.attributes["prov.original_sites"]] != [call["node_id"]]
                    or _literals(op) != call["literals"]):
                raise ValueError("typed Atlas operation differs from authenticated source")
            for value, operand in zip(op.operands, call["operands"], strict=True):
                if operand["input_index"] is not None:
                    # Capture can reorder lifted state. Verify the admitted
                    # argument identity instead of its index in the saved FX.
                    if not isinstance(value, BlockArgument):
                        raise ValueError("Atlas operand must be an authenticated argument")
                    argument = arguments[value.index]
                    if argument.name != operand["node_id"] or argument.target != operand["buffer"]:
                        raise ValueError("Atlas operand differs from its authenticated argument")
                else:
                    node, result = operand["node_id"], operand["result_index"]
                    expected = producers.get((node, result))
                    if value is not expected:
                        raise ValueError("Atlas operand differs from its authenticated producer result")
            producers.update({(call["node_id"], i): value for i, value in enumerate(op.results)})

        # Sizing the full window requires the contraction images that publication will use.
        if self.image_selection.onchip and self.image_selection.optional and not self.unproved_contraction:
            from .authored_application import qualify_onchip

            qualify_onchip(self)

    @cached_property
    def _source_results(self):
        producers = {}
        block = self.block
        for op in (block.parent_op(), *block.ops):
            results = block.args if op is block.parent_op() else op.results
            for binding in op.attributes.get("prov.source_results", ()):
                fields = binding.data
                key = (fields["site"].data, fields["index"].value.data)
                position = fields["position"].value.data
                if key in producers or not 0 <= position < len(results):
                    raise ValueError("ambiguous or invalid imported source result")
                producers[key] = results[position]
        return producers

    @cached_property
    def _live_results(self):
        # Prepared authored tensors use SSA. Trace real consumers, including
        # region captures, independently of the retained source bindings.
        live = set()
        for op in reversed(self.block.ops):
            if not op.results or any(value in live for value in op.results):
                live.update(value for inner in op.walk() for value in inner.operands)
        return live

    def _permutation_match(self, op):
        if (getattr(op, "name", None) != "linalg.transpose" or (len(op.inputs), len(op.outputs), len(op.results)) != (1, 1, 1)
                or not op.results[0].uses):
            return None
        sites = op.attributes.get("prov.original_sites", ())
        if len(sites) != 1:
            return None
        site = sites.data[0].data
        binding = self.permutation_sites.get(site)
        if binding is None or op.results[0] not in self._live_results:
            return None
        row = source_family(binding["target"])
        operand, init, result = op.inputs[0], op.outputs[0], op.results[0]
        dtype = binding.get("dtype", "bf16")
        elements = {"bf16": ("bf16",), "u8": ("i8", "ui8")}.get(dtype, ())
        if (row is None or row.transport != "aligned_dma"
                or source_family(_at(op, "prov.aten")) != row
                or self._source_results.get((binding["operand"], 0)) is not operand
                or self._source_results.get((site, 0)) is not result
                or getattr(init.owner, "name", None) != "tensor.empty" or init.owner.operands
                or init.type != result.type or not init.has_one_use()
                or any(not isinstance(typ, TensorType) or str(typ.element_type) not in elements
                       or not isinstance(typ.encoding, NoneAttr) for typ in (operand.type, result.type))):
            return None
        block = op.body.block
        body = tuple(block.ops)
        if (len(block.args) != 2 or len(body) != 1 or body[0].name != "linalg.yield"
                or tuple(body[0].operands) != (block.args[0],)):
            return None
        axes = tuple(op.permutation.iter_values())
        input_shape, output_shape = operand.type.get_shape(), result.type.get_shape()
        if (list(axes) != binding["axes"] or list(input_shape) != binding["input_shape"]
                or list(output_shape) != binding["output_shape"]):
            return None
        from .layout_transport import aligned_byte_swap_segment, aligned_permutation_segment

        try:
            planner = aligned_byte_swap_segment if dtype == "u8" else aligned_permutation_segment
            segment = planner(input_shape, output_shape, axes)
        except ValueError:
            return None
        return row, {"permutation": list(axes)}, (segment,)

    def _concat_match(self, op):
        if op.name != "tensor.concat" or len(op.results) != 1 or not op.results[0].uses:
            return None
        sites = op.attributes.get("prov.original_sites", ())
        if len(sites) != 1:
            return None
        site = sites.data[0].data
        binding = self.concat_sites.get(site)
        row = source_family(_at(op, "prov.aten"))
        if binding is None or row is None or row.name != "concat" or op.results[0] not in self._live_results:
            return None
        result = op.results[0]
        operands = tuple(op.operands)
        width = binding["width"]
        dtype = {2: bf16, 4: f32}.get(width)
        if (dtype is None or len(set(operands)) != len(operands)
                or self._source_results.get((site, 0)) is not result
                or tuple(self._source_results.get((name, 0)) for name in binding["operands"]) != operands
                or any(not isinstance(value.type, TensorType) or value.type.element_type != dtype
                       or not isinstance(value.type.encoding, NoneAttr) for value in (*operands, result))):
            return None
        axis = op.dim.value.data
        input_shapes = tuple(value.type.get_shape() for value in operands)
        output_shape = result.type.get_shape()
        if (axis != binding["axis"] or [list(shape) for shape in input_shapes] != binding["input_shapes"]
                or list(output_shape) != binding["output_shape"]):
            return None
        from .layout_transport import aligned_concat_segments

        try:
            segments = aligned_concat_segments(input_shapes, output_shape, axis, width)
        except ValueError:
            return None
        return row, {"concat_axis": axis}, segments

    def _repeat_reshape_match(self, op):
        flattened = _flat_reshape(op)
        if flattened is None:
            return None
        expanded, collapse = flattened
        sites = op.attributes.get("prov.original_sites", ())
        if len(sites) != 1:
            return None
        site = sites.data[0].data
        binding = self.repeat_reshape_sites.get(site)
        result = op.results[0]
        if (binding is None or result not in self._live_results
                or self._source_results.get((site, 0)) is not result):
            return None

        expand = expanded.owner
        if (not isinstance(expand, GenericOp) or not expanded.has_one_use()
                or _at(expand, "prov.aten") != "aten.expand.default"
                or self._source_results.get((binding["expand"], 0)) is not expanded
                or (len(expand.inputs), len(expand.outputs), len(expand.results)) != (1, 1, 1)
                or expand.library_call is not None):
            return None
        operand, init = expand.inputs[0], expand.outputs[0]
        if (self._source_results.get((binding["operand"], 0)) is not operand
                or not isinstance(init.owner, EmptyOp) or init.owner.operands
                or init.type != expanded.type or not init.has_one_use()
                or not isinstance(operand.type, TensorType) or operand.type.element_type != bf16
                or not isinstance(operand.type.encoding, NoneAttr)):
            return None
        input_shape, expanded_shape, output_shape = (value.type.get_shape() for value in (operand, expanded, result))
        if [list(shape) for shape in (input_shape, expanded_shape, output_shape)] != binding["shapes"]:
            return None
        from .layout_transport import repeat_reshape_segment

        try:
            segment = repeat_reshape_segment(input_shape, expanded_shape, output_shape)
        except ValueError:
            return None
        rank = len(expanded_shape)
        source = AffineMap(rank, 0, tuple(AffineExpr.constant(0) if before != after else AffineExpr.dimension(i)
                                          for i, (before, after) in enumerate(zip(input_shape, expanded_shape))))
        body = expand.body.block
        if (tuple(m.data for m in expand.indexing_maps) != (source, AffineMap.identity(rank))
                or len(expand.iterator_types) != rank
                or any(it.data.value != "parallel" for it in expand.iterator_types)
                or len(body.args) != 2 or body.first_op is None or body.first_op is not body.last_op
                or body.first_op.name != "linalg.yield" or tuple(body.first_op.operands) != (body.args[0],)):
            return None
        match = source_family("aten.reshape.default"), {"repeat_input_shape": list(input_shape)}, (segment,)
        return match, (operand,), (init.owner, expand, collapse)

    def _fold_repeat_permutation(self, op, repeat):
        from .layout_transport import repeat_reshape_segment

        match, (operand,), covered = repeat
        singleton = operand.owner
        if not operand.has_one_use() or (flattened := _flat_reshape(singleton)) is None:
            return None
        permuted, flatten = flattened
        permutation = permuted.owner
        if not permuted.has_one_use() or (producer := self._permutation_match(permutation)) is None:
            return None
        row, claim, _ = match
        input_shape = operand.type.get_shape()
        expanded_shape = covered[1].results[0].type.get_shape()
        original = permutation.inputs[0]
        axes = producer[1]["permutation"]
        try:
            segment = repeat_reshape_segment(input_shape, expanded_shape, op.results[0].type.get_shape(),
                                             permutation=(original.type.get_shape(), tuple(axes)))
        except ValueError:
            return None
        (site,) = permutation.attributes["prov.original_sites"]
        fused = row, dict(claim, repeated_permutation=dict(site=site.data, axes=axes)), (segment,)
        return fused, (original,), (*covered, singleton, flatten, permutation, permutation.outputs[0].owner)

    def _place(self):
        self.qk_scales.clear()
        super()._place()

    def covers(self, op):
        from .authored_application import _attention_phase, _layout_parts, _layout_phase, _staged_phase

        if (repeat := self._repeat_reshape_match(op)) is not None:
            for candidate in (self._fold_repeat_permutation(op, repeat), repeat):
                if candidate is None:
                    continue
                layout, operands, covered = candidate
                if self.image_selection.allows(_layout_phase, layout, op, "proof", operation=op):
                    self.layouts[op] = (layout, 1)
                    self.layout_inputs[op] = operands
                    return covered

        layout = self._permutation_match(op) or self._concat_match(op)
        if layout is not None:
            for parts in _layout_parts(layout[2]):
                if self.image_selection.allows(_layout_phase, layout, op, "proof", parts=parts, operation=op):
                    self.layouts[op] = (layout, parts)
                    self.layout_inputs[op] = tuple(op.inputs)
                    return (op.outputs[0].owner,) if op.name == "linalg.transpose" else ()

        if (match := _qk_scale_match(op, self.qk_scale_sites)) is not None:
            producer = match[0]
            if self.image_selection.allows(_attention_phase, self, producer, "proof", operation=op, score_scale=True):
                self.qk_scales[op] = producer
                return match
        if (match := staged_match(op, self.reduction_precision, self.norm_literals, self.staged_source_sites)) is not None:
            if self.image_selection.allows(_staged_phase, match, op, "proof", operation=op):
                self.staged[op] = match
                return match[1][:-1]
        return super().covers(op)

    def covered_inputs(self, op):
        if op in self.qk_scales:
            return self.qk_scales[op].operands
        if op in self.layout_inputs:
            return self.layout_inputs[op]
        return self.staged[op][2] if op in self.staged else None

    def implementation(self, op, decls):
        if op in self.layouts:
            match, _ = self.layouts[op]
            return match[0].source
        if op in self.qk_scales:
            return vpu_implementation(QK_SCALE)
        return self.staged[op][0].source if op in self.staged else super().implementation(op, decls)

    def target(self, op, implementation):
        from .authored_application import _device_quantize_phase

        target = super().target(op, implementation)
        row = family(implementation)
        if target == "device" and row is not None and row.name == "quantize_act":
            if not self.image_selection.allows(_device_quantize_phase, op, "proof", list(op.results), operation=op):
                return "host"
        return target

    def bind(self, region):
        return self._require_deployment

    @staticmethod
    def _require_deployment(args, runtime):
        raise ValueError("execute authored Atlas tile programs through the deployment runtime")
