"""Absorb a private dense read into exact-float input byte packing.

Check the Merlin affine maps before emitting the Atlas staging callback.
"""
from dataclasses import dataclass, replace
import json
from pathlib import Path

from math import prod

from merlin.compiler.semantic.model import pointwise_identity_maps
from merlin.compiler.analysis.programs.storage_encoding import _element_bytes

from .layout_device import _flatten, _validate_gather


def _packed_map(physical, view):
    shape = view.type.shape
    if (not shape or view.op not in ('gather', 'transpose') or view.attrs or view.inputs != (physical.id,)
            or view.type != replace(physical.type, shape=shape) or len(view.index_maps) != 2
            or view.index_maps[1] != pointwise_identity_maps(len(shape), 1)[0]):
        raise ValueError('expected an unchanged affine float read')
    mapping = view.index_maps[0]
    _validate_gather(physical.type.shape, shape, mapping)
    width = _element_bytes(view.type.dtype)
    if max(prod(shape), prod(physical.type.shape)) * width >= 1 << 32:
        raise ValueError('float transport exceeds the Atlas address window')
    return _flatten(mapping, physical.type.shape, width)


def repeated_dense_read_period(physical, view):
    _, strides = _packed_map(physical, view)
    for axis, stride in enumerate(strides):
        if stride:
            return prod(view.type.shape[axis:]) if axis else None
    return 1


def render_indexed_slice_copy(physical, view, name):
    offset, strides = _packed_map(physical, view)
    shape = view.type.shape
    width = _element_bytes(view.type.dtype)
    terms = [f'{offset}LL']
    for axis, (size, stride) in enumerate(zip(shape, strides, strict=True)):
        if size > 1 and stride:
            divisor = prod(shape[axis+1:])
            terms.append(f'((int64_t)((first+i)/{divisor}u%{size}u)*({stride}LL))')
    return f"""
static int {name}(void *out,const void *in,size_t first,size_t count) {{
  if (first>{prod(shape)}u || count>{prod(shape)}u-first) return 1;
  for (size_t i=0;i<count;i++) {{
    size_t at=(size_t)({' + '.join(terms)});
    __builtin_memcpy((uint8_t *)out+i*{width}u,(const uint8_t *)in+at,{width}u);
  }}
  return 0;
}}
"""


@dataclass(frozen=True)
class InputLayout:
    source: object
    arithmetic: object
    physical: object
    logical: object


def prepare_source(source):
    from .exact_float_application import prepare_plan

    if source.physical_extents or source.boundary_layouts or source.output_layouts:
        raise ValueError('float input layout requires dense logical boundaries')
    pure = [node for node in source.nodes if node.effect == 'pure']
    views = [node for node in pure if node.op in {'gather', 'transpose'}]
    if len(views) != 1 or len(pure) != 2:
        raise ValueError('float input layout needs one view and one exact operation')
    view = views[0]
    if len(view.inputs) != 1 or view.id in source.outputs:
        raise ValueError('float input layout must remain private')
    physical = source.node(view.inputs[0])
    if (physical.effect != 'input' or physical.op != 'input' or physical.inputs
            or physical.attrs or physical.index_maps):
        raise ValueError('float input layout requires an external dense operand')
    # Includes the signed affine-index and host size_t overflow checks.
    _packed_map(physical, view)
    arithmetic = replace(source,
        nodes=tuple(replace(physical, id=view.id, type=view.type) if node == physical else node
                    for node in source.nodes if node != view),
        input_storages=tuple((view.id if key == physical.id else key, storage)
                             for key, storage in source.input_storages))
    plan = prepare_plan(arithmetic).plan
    operand_ids = tuple(node.id for node in plan.operands)
    if view.id not in operand_ids or physical.id in operand_ids:
        raise ValueError('float input layout requires one distinct packed input port')
    inputs = tuple(physical.id if key == view.id else key for key in operand_ids)
    if (source.outputs != arithmetic.outputs or source.output_storages != arithmetic.output_storages or source.constants
            or {node.id for node in source.nodes if node.effect != 'pure'} != set(inputs)
            or dict(source.input_storages) != dict.fromkeys(inputs, 'external')):
        raise ValueError('float input layout has an unrelated or escaping boundary')
    return InputLayout(source, arithmetic, physical, view)


def compile_group(group, snapshot, *, target_source, destination, limits, cache_input=True):
    from .exact_float_application import compile_source

    group = prepare_source(group.source)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'source-request.json').write_text(json.dumps(group.source.record(), sort_keys=True, indent=2) + '\n')
    compile_source(snapshot, group.arithmetic, target_source=target_source,
                   destination=destination / 'float', limits=limits,
                   input_layout=(group.physical,group.logical),cache_input=cache_input)


def export_group(group, compiled, name, *, target_source):
    from .exact_float_application import prepare_c_package

    group = prepare_source(group.source)
    compiled = Path(compiled)
    if (compiled.is_symlink() or {path.name for path in compiled.iterdir()} != {'source-request.json', 'float'}
            or (compiled / 'source-request.json').is_symlink()
            or json.loads((compiled / 'source-request.json').read_text()) != group.source.record()):
        raise ValueError('float input layout publication differs from its source')
    result = prepare_c_package(group.arithmetic, compiled / 'float', name,
        target_source=target_source, input_layout=(group.physical, group.logical))
    inputs = tuple(group.physical.id if key == group.logical.id else key for key in result.inputs)
    description = dict(result.description, kind='float_input_layout',
        input_node_ids=list(inputs), source_request_digest=group.source.digest(),
        input_layout=dict(source=group.physical.id, logical=group.logical.id,
            source_shape=list(group.physical.type.shape), logical_shape=list(group.logical.type.shape),
            read_map=group.logical.index_maps[0].record(),
            transport=('byte-preserving dense slices or proved repeated input cycles'
                       if 'repeated_input' in result.description['float_schedule']
                       else 'byte-preserving slices in original exact-float input packing')))
    return replace(result, inputs=inputs, description=description,
        programs=tuple(f'segments/{name}/float/segments/body_{index:03d}'
                       for index, _ in enumerate(description['float_schedule']['bodies'])))
