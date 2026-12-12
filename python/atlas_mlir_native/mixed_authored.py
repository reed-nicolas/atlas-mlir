"""Bind the typed source operations of an authenticated Atlas capture."""

import json
from math import prod

from xdsl.dialects.arith import ConstantOp, FastMathFlagsAttr
from xdsl.dialects.builtin import FloatAttr, TensorType, bf16, f32
from xdsl.dialects.tensor import SplatOp
from xdsl.ir import Block, BlockArgument
from xdsl.ir.affine import AffineExpr, AffineMap

from .authored_quantize import plan_for
from .exact_float_device import MAX_SOURCE_ELEMENTS
from .authored_rotary import match_rotary, match_split
from .families import (
    DEVICE_OPS, FP32_MUL_ONE, FP32_ROTARY, QK_SCALE, VPU_SOURCES, bf16_literal_word, bind_norm, family, source_families, source_family, standalone_operand_maps,
    vpu_implementation,
)
from .mixed_linalg import LinalgSource, _at
from .source_ops import Atlas, QKMatmulOp


def _literals(op):
    return {key.removeprefix("m2m.literal."): json.loads(value.data)
            for key, value in op.attributes.items() if key.startswith("m2m.literal.")}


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


def _stage(op, body, site, shape, operand_maps, *, direct_binary=True):
    """Check one parallel generic with the admitted operand maps and a fresh output."""
    if (op.name != "linalg.generic" or len(op.outputs) != 1 or len(op.results) != 1
            or not isinstance(op.results[0].type, TensorType)):
        return False
    block = op.body.block
    ops = tuple(block.ops)
    if tuple(inner.name for inner in ops) != body:
        return False
    if direct_binary and len(op.inputs) == 2:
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


def _site(op):
    sites = op.attributes.get("prov.original_sites", ())
    return sites.data[0].data if len(sites) == 1 else None


def _fp32_binary_match(op, sites, producers):
    if (op.name != "linalg.generic" or op.library_call is not None
            or len(op.inputs) != 2 or len(set(op.inputs)) != 2 or len(op.results) != 1):
        return None
    site = op.attributes.get("prov.original_sites", ())
    if len(site) != 1 or (binding := sites.get(site.data[0].data)) is None:
        return None
    result = op.results[0].type
    if (not isinstance(result, TensorType) or result.element_type != f32
            or any(not isinstance(value.type, TensorType) or value.type.element_type not in (f32, bf16)
                   or value.type.encoding != result.encoding for value in op.inputs)
            or any(value is not producers.get((name, 0))
                   for value, name in zip(op.inputs, binding["operands"], strict=True))):
        return None
    types = tuple(value.type.element_type for value in op.inputs)
    if f32 not in types or list(map(str, types)) != binding["types"]:
        return None
    row = next((row for row in source_families(_at(op, "prov.aten"))
                if row.fp32_binary and row.name == binding["family"]), None)
    if row is None:
        return None
    shape = result.get_shape()
    maps = vpu_operand_maps(row, op)
    body = ("arith.extf",) * types.count(bf16) + (f"arith.{row.fp32_binary}f", "linalg.yield")
    if (maps is None or [list(axes) for axes in maps] != binding["maps"]
            or not _stage(op, body, site, shape, maps, direct_binary=False)):
        return None
    block = op.body.block
    operands = list(block.args[:2])
    *promotions, compute, terminator = block.ops
    for cast, index in zip(promotions, (i for i, dtype in enumerate(types) if dtype == bf16), strict=True):
        if tuple(cast.operands) != (operands[index],) or cast.results[0].type != f32:
            return None
        operands[index] = cast.results[0]
    if (tuple(arg.type for arg in block.args) != (*types, f32)
            or tuple(compute.operands) != tuple(operands) or compute.results[0].type != f32
            or tuple(terminator.operands) != tuple(compute.results)
            or compute.fastmath != FastMathFlagsAttr("none")):
        return None
    return row, maps


def _fp32_literal_match(op, row, source_sites, producers=None):
    if (not source_sites or op.name != "linalg.generic" or op.library_call is not None
            or _at(op, "prov.aten") != row.source or len(op.inputs) != 2):
        return None
    site = op.attributes.get("prov.original_sites", ())
    if len(site) != 1 or (producer_site := source_sites.get(site.data[0].data)) is None:
        return None
    scores, literal = op.inputs
    producer, splat = scores.owner, literal.owner
    if row is QK_SCALE:
        if (not isinstance(producer, QKMatmulOp) or not scores.has_one_use()
                or [name.data for name in producer.attributes.get("prov.original_sites", ())] != [producer_site]):
            return None
    elif scores is not producers.get((producer_site, 0)):
        return None
    if not isinstance(splat, SplatOp) or splat.dynamicSizes or not literal.has_one_use():
        return None
    scalar, = splat.operands
    constant = scalar.owner
    if (not isinstance(constant, ConstantOp) or not scalar.has_one_use()
            or not isinstance(constant.value, FloatAttr) or constant.value.type != f32 or scalar.type != f32
            or constant.value.value.data != row.literals[0][1]):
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


def _qk_scale_match(op, source_sites):
    return _fp32_literal_match(op, QK_SCALE, source_sites)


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
    image_selection = None

    def vpu_literal(self, op):
        sites = op.attributes.get("prov.original_sites", ())
        if self.vpu_literals and len(sites) == 1:
            site, = sites
            return self.vpu_literals.get(site.data)

    def target(self, op, implementation):
        row = family(implementation)
        if row is not None and row.kwargs:
            literals = _literals(op)
            if any(literals.get(name, default) != expected for name, expected, default in row.kwargs):
                return "host"
            if row.name == "quantize_act":
                plan = plan_for(op, literals)
                if plan is None or not plan.batches():
                    return "host"
        return super().target(op, implementation)

    def covers(self, op):
        literal = self.vpu_literal(op)
        match = vpu_match(op, literal)
        if match is None:
            return ()
        chain = match[1]
        covered = (*chain[:-1], *(generic.outputs[0].owner for generic in chain))
        if literal is not None:
            splat = chain[0].inputs[literal["operand"]].owner
            covered += (splat.input.owner, splat)
        return covered

    def implementation(self, op, decls):
        if family(op.name) is not None:
            return op.name
        if op.name.startswith("atlas."):
            raise ValueError(f"unsupported authored mixed operation {op.name}")
        if (match := vpu_match(op, self.vpu_literal(op))) is not None:
            return vpu_implementation(match[0])
        return super().implementation(op, decls)


class AuthoredSource(TypedSource):
    """Check prepared typed operations against the authenticated export binding."""

    def __init__(self, path, *, arguments, values, receipt, image_selection=None):
        self.image_selection = image_selection
        self.reduction_precision = receipt["atlas"].get("reduction_precision")
        self.norm_literals = receipt["atlas"].get("norm_literals", {})
        self.staged_source_sites = receipt["atlas"].get("staged_source_sites", {})
        self.vpu_literals = receipt["atlas"].get("vpu_literals", {})
        self.qk_scale_sites = receipt["atlas"].get("qk_scale_sites", {})
        self.staged = {}
        self.qk_scales = {}
        self.fp32_binaries = {}
        self.fp32_mul_one_sites = receipt["atlas"].get("fp32_mul_one_sites", {})
        self.fp32_rotaries = {}
        self.fp32_split_offsets = {}
        self.fp32_split_sites = {}
        self._rotary_cover = {}
        self._rotary_members = set()
        self.fp32_binary_sites = receipt["atlas"].get("fp32_binary_sites", {})
        self.fp32_cast_sites = receipt["atlas"].get("fp32_cast_sites", {})
        self.fp32_casts = {}
        self.fp32_cast_producers = {}
        self._fp32_cast_cover = {}
        self._fp32_cast_inputs = {}
        self._fp32_cast_members = set()
        self.source_results = {}
        super().__init__(path, arguments=arguments, values=values)
        self.quantizer_reference_sites = receipt["atlas"].get("quantizer_reference_sites", {})
        calls = receipt["atlas"]["calls"]
        typed = [op for op in self.block.ops if family(op.name) is not None]
        if len(calls) != len(typed):
            raise ValueError("typed Atlas operation count differs from authenticated source")
        producers = self.source_results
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

    def bind_source(self, block):
        producers = self.source_results
        for op, results in [(block.parent_op(), block.args), *((op, op.results) for op in block.ops)]:
            for binding in op.attributes.get("prov.source_results", ()):
                fields = binding.data
                key = (fields["site"].data, fields["index"].value.data)
                position = fields["position"].value.data
                if key in producers or not 0 <= position < len(results):
                    raise ValueError("ambiguous or invalid imported source result")
                producers[key] = results[position]
            if family(op.name) is not None:
                site, = op.attributes["prov.original_sites"]
                for index, value in enumerate(results):
                    producers[(site.data, index)] = value
        self._bind_rotaries(block)
        self._bind_fp32_casts(block)

    def _bind_rotaries(self, block):
        from functools import partial

        binary = partial(_fp32_binary_match, sites=self.fp32_binary_sites, producers=self.source_results)
        match = FP32_ROTARY, ((0, 1, 2, 3),) * 2
        for op in block.ops:
            checked = match_rotary(op, binary, _stage)
            if checked is None:
                continue
            arithmetic, members = checked
            if not self._allows_fp32(match, op, rotary=arithmetic):
                continue
            self.fp32_rotaries[op] = arithmetic
            self.fp32_binaries[op] = match
            self._rotary_cover[op] = members
            self._rotary_members.update(members)
            split = match_split(arithmetic, binary)
            if split is None:
                continue
            views, bindings = split
            if not all(self._allows_fp32(binary(product), product, split_offsets=offsets)
                       for product, offsets in bindings.items()):
                continue
            first = next(product for product in block.ops if product in bindings)
            self.fp32_split_offsets.update(bindings)
            self.fp32_split_sites[first] = views
            self._rotary_members.update(views)

    def _fp32_candidate(self, op):
        if op in self.fp32_rotaries:
            return self.fp32_binaries[op], self._rotary_cover[op]
        if op in self._rotary_members:
            return None
        match = _fp32_binary_match(op, self.fp32_binary_sites, self.source_results)
        if match is not None:
            return match, (op.outputs[0].owner, *self.fp32_split_sites.get(op, ()))
        literal = _fp32_literal_match(op, FP32_MUL_ONE, self.fp32_mul_one_sites, self.source_results)
        if literal is not None:
            identity = tuple(range(len(op.results[0].type.get_shape())))
            return (FP32_MUL_ONE, (identity,)), literal[1:]
        return None

    def _checked_cast(self, op, kind):
        if getattr(op, "name", None) != "linalg.generic" or op.library_call is not None:
            return None
        site = _site(op)
        binding = self.fp32_cast_sites.get(site)
        if (binding is None or binding["family"] != kind
                or (match := vpu_match(op)) is None or match[0].name != kind
                or op.results[0] is not self.source_results.get((site, 0))
                or tuple(binding["shape"]) != op.results[0].type.get_shape()):
            return None
        return binding

    def _bind_fp32_casts(self, block):
        if not self.fp32_cast_sites:
            return
        for op in block.ops:
            if (candidate := self._fp32_candidate(op)) is None:
                continue
            match, members = candidate
            rotary = self.fp32_rotaries.get(op, ())
            offsets = self.fp32_split_offsets.get(op, ())
            values = (tuple(value for arithmetic in rotary for value in arithmetic.inputs)
                      if rotary else tuple(op.inputs[:len(match[1])]))
            inputs, widened = list(values), []
            readers = tuple(arithmetic for arithmetic in rotary for _ in arithmetic.inputs) if rotary else (op,) * len(values)
            for index, (value, reader) in enumerate(zip(values, readers, strict=True)):
                cast = value.owner
                binding = self._checked_cast(cast, "bf16_to_f32")
                if (binding is not None and value.has_one_use() and binding["sole_reader"] == _site(reader)
                        and cast.inputs[0] is self.source_results.get((binding["operand"], 0))):
                    inputs[index] = cast.inputs[0]
                    widened.append(cast)
                elif offsets and offsets[index] is not None:
                    inputs[index] = cast.operands[0]
            # The paired rotary packer alternates between identically typed halves.
            if rotary and any(left.type != right.type for left, right in zip(inputs[:2], inputs[2:], strict=True)):
                inputs, widened = list(values), []
            uses = tuple(op.results[0].uses)
            consumer = uses[0].operation if len(uses) == 1 else None
            binding = self._checked_cast(consumer, "f32_to_bf16")
            narrowed = binding is not None and consumer.inputs[0] is op.results[0] and (
                (rotary and binding["operand"] == _site(members[0]))
                or (binding["operand_single_use"] and self.source_results.get((binding["operand"], 0)) is op.results[0]))
            if not widened and not narrowed:
                continue
            root = consumer if narrowed else op
            if not self._allows_fp32(match, root, rotary=rotary, split_offsets=offsets, inputs=tuple(inputs)):
                continue
            covered = (*members, *widened, *(cast.outputs[0].owner for cast in widened))
            if narrowed:
                covered += (op, root.outputs[0].owner)
            self.fp32_binaries[root] = match
            self.fp32_casts[root] = (*widened, *((root,) if narrowed else ()))
            self.fp32_cast_producers[root] = op
            self._fp32_cast_cover[root] = covered
            self._fp32_cast_inputs[root] = tuple(inputs)
            self._fp32_cast_members.update(covered)

    def _allows_qk_scale(self, producer):
        from .authored_application import _attention_contract, _qk_scale_phase

        selection = self.image_selection
        return selection is not None and selection.allows(
            ("qk_scale", _attention_contract(producer)), _qk_scale_phase, self, producer, onchip=selection.onchip)

    def _allows_fp32(self, match, op, **layout):
        from atlas_mlir.toolchain import bin_dir
        from .authored_application import _fp32_phase

        selection = self.image_selection
        inputs = layout.get("inputs", tuple(op.operands))
        return selection is not None and selection.allows(
            (match, op.results[0].type, tuple(value.type for value in inputs)),
            _fp32_phase, bin_dir(), match, op, **layout)

    def covers(self, op):
        if op in self._fp32_cast_cover:
            return self._fp32_cast_cover[op]
        if op in self._fp32_cast_members:
            return ()
        if op in self._rotary_cover:
            return self._rotary_cover[op]
        if op in self._rotary_members:
            return ()
        if (match := _qk_scale_match(op, self.qk_scale_sites)) is not None and self._allows_qk_scale(match[0]):
            self.qk_scales[op] = match[0]
            return match
        candidate = self._fp32_candidate(op)
        if candidate is not None:
            match, members = candidate
            if self._allows_fp32(match, op):
                self.fp32_binaries[op] = match
                return members
        match = staged_match(op, self.reduction_precision, self.norm_literals, self.staged_source_sites)
        if match is not None:
            self.staged[op] = match
            return match[1][:-1]
        return super().covers(op)

    def covered_inputs(self, op):
        if op in self._fp32_cast_inputs:
            return self._fp32_cast_inputs[op]
        if op in self.qk_scales:
            return self.qk_scales[op].operands
        if op in self.fp32_rotaries:
            return tuple(value for arithmetic in self.fp32_rotaries[op] for value in arithmetic.inputs)
        if op in self.fp32_split_offsets:
            return tuple(value if offset is None else value.owner.operands[0]
                         for value, offset in zip(op.inputs, self.fp32_split_offsets[op], strict=True))
        if (match := self.fp32_binaries.get(op)) is not None:
            return list(op.inputs[:len(match[1])])
        return self.staged[op][2] if op in self.staged else None

    def fp32_layout(self, op):
        producer = self.fp32_cast_producers.get(op, op)
        return dict(rotary=self.fp32_rotaries.get(producer, ()),
                    split_offsets=self.fp32_split_offsets.get(producer, ()),
                    inputs=self._fp32_cast_inputs.get(op))

    def implementation(self, op, decls):
        if op in self.qk_scales:
            return vpu_implementation(QK_SCALE)
        if op in self.fp32_binaries:
            return vpu_implementation(self.fp32_binaries[op][0])
        return self.staged[op][0].source if op in self.staged else super().implementation(op, decls)

    def bind(self, region):
        return self._require_deployment

    @staticmethod
    def _require_deployment(args, runtime):
        raise ValueError("execute authored Atlas tile programs through the deployment runtime")
