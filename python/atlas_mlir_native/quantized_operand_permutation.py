"""Read a private matrix transpose during the existing FP8 tile packing.

Only an exact last-two-axis swap is legal for this packer.
"""
from dataclasses import replace

from merlin.compiler.semantic.model import IndexMap, pointwise_identity_maps
from merlin.compiler.semantic.target_binding import NativeCompilationError


def prepare_source(source):
    from .already_quantized import prepare_source as prepare_contraction

    pure = [node for node in source.nodes if node.effect == 'pure']
    views = [node for node in pure if node.op in {'gather', 'transpose'}]
    if len(views) != 1:
        raise ValueError('quantized operand permutation needs one private matrix transpose')
    view = views[0]
    if len(view.inputs) != 1 or view.id in source.outputs:
        raise ValueError('quantized operand permutation must have one input and remain private')
    base = source.node(view.inputs[0])
    rank = len(view.type.shape)
    axes = (*range(rank - 2), rank - 1, rank - 2)
    if (rank < 2 or view.attrs or base.effect not in {'input', 'constant'}
            or source.physical_extents or source.boundary_layouts or source.output_layouts
            or base.type != replace(view.type, shape=tuple(view.type.shape[i] for i in axes))
            or sum(node.inputs.count(base.id) for node in pure) != 1 or base.id in source.outputs):
        raise ValueError('quantized operand permutation must preserve every batch axis')
    identity = pointwise_identity_maps(rank, 1)[0]
    transpose = IndexMap(rank, tuple(identity.coefficients[i] for i in axes), (0,) * rank)
    if view.index_maps != (transpose, identity):
        raise ValueError('quantized operand permutation must preserve every batch axis')
    operand = replace(base, id=view.id, type=view.type, op='input', effect='input')
    logical = replace(source,
        nodes=tuple(operand if node == base else node for node in source.nodes if node != view),
        input_storages=tuple((view.id if key == base.id else key, storage)
                             for key, storage in source.input_storages),
        constants=tuple(item for item in source.constants if item.node_id != base.id))
    plan = prepare_contraction(logical)
    if (plan.operand_ids.count(view.id) != 1
            or sum(node.inputs.count(view.id) for node in pure) != 1):
        raise ValueError('quantized operand permutation must feed exactly one code operand')
    inputs = tuple(node.id for node in source.nodes if node.effect in {'input', 'constant'})
    expected = {base.id if key == view.id else key for key in plan.input_ids}
    if set(inputs) != expected or len(inputs) != len(plan.input_ids):
        raise ValueError('quantized operand permutation needs distinct unchanged boundary ports')
    return replace(plan, source=source, input_ids=inputs,
                   operand_permutation=(view.id, base.id, axes))


def alternatives(adapter, source, choices):
    from merlin.compiler.transforms.operand_permutations import private_operand_permutations
    from merlin.compiler.partition.global_plan import CycleInterval
    from .quantized_loop_sizing import size_counted

    groups = {}
    adapter._quantized_operand_permutation_groups = groups
    result = list(choices)
    for candidate in private_operand_permutations(source, choices):
        consumer = candidate.consumer
        if (consumer.placement != 'accelerator' or dict(consumer.metadata).get('kind') not in
                {'already_quantized', 'quantized_narrowing', 'quantized_epilogue'}):
            continue
        try:
            plan = prepare_source(candidate.region)
        except (ValueError, NativeCompilationError):
            continue
        sizing = size_counted(plan).record()
        if sizing['route'] != 'counted':
            continue
        groups[plan.source.digest()] = plan
        nodes = tuple(sorted((*candidate.producer.nodes, *consumer.nodes)))
        result.append(replace(consumer, id='quantized_operand_permutation_' + '_'.join(map(str, nodes)),
            nodes=nodes, implementation='source_quantized_operand_permutation',
            cycles=CycleInterval.unknown('counted MXU with folded operand permutation; unmeasured'),
            inputs=candidate.inputs, outputs=candidate.outputs, scratch_bytes=sizing['counted_frame_bytes'],
            metadata=(('kind', 'quantized_operand_permutation'),)))
    return tuple(result)


def compile_group(group, snapshot, *, target_source, destination, limits):
    from .quantized_loop import compile_source

    compile_source(snapshot, group.source, target_source=target_source, destination=destination, limits=limits)


def export_group(group, compiled, name, *, target_source):
    from .quantized_epilogue import export_group as export_counted

    return export_counted(group, compiled, name, target_source=target_source,
                          kind='quantized_operand_permutation')
