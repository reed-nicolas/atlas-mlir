"""Fold identical K-panel continuations in a lowered column stream."""

from itertools import batched
import json
from subprocess import CalledProcessError

from xdsl.dialects import arith, builtin, cf
from xdsl.ir import Block

from . import device_image, vpu_image
from .authored_weights import _is, _parser


def _constant(value):
    return arith.ConstantOp.from_int_and_width(value, 32, truncate_bits=True)


def _strides(groups, carries):
    """Match each continuation under renaming of the incoming state and BF16 rows."""
    strides = {}
    template = groups[0]
    block = template[0].parent
    for index, group in enumerate(groups[1:], 1):
        context = {block: block, **dict(zip(carries[0], carries[index], strict=True))}
        if len(group) != len(template):
            return None
        for op, other in zip(template, group, strict=True):
            if op.result_types != other.result_types:
                return None
            if isinstance(op, arith.ConstantOp) and isinstance(other, arith.ConstantOp) and op.result.type == builtin.i32:
                delta = (other.value.value.data - op.value.value.data) % (1 << 32)
                if index == 1 and delta:
                    strides[op] = delta
                if delta != strides.get(op, 0) * index:
                    return None
                context[op.result] = other.result
            elif not op.is_structurally_equivalent(other, context):
                return None
    return strides


def compact_columns(source, panels, rows):
    """Keep the reset panel, then loop over the repeated K32 steps before the epilogue."""
    if panels < 4:
        return None
    module = _parser(source)
    reads = [op for op in module.walk() if _is(op, "atlas.virtual_mxu_readout_bf16")]
    if len(reads) != rows * panels or len({op.parent for op in reads}) != 1:
        return None
    block = reads[0].parent
    carries = [[batch[-1].results[0], *(read.results[1] for read in batch)]
               for batch in batched(reads, rows)]
    groups = []
    op = reads[rows - 1].next_op
    for last in reads[2 * rows - 1::rows]:
        group = []
        while op is not last.next_op:
            group.append(op)
            op = op.next_op
        groups.append(group)
    removed = {item for group in groups for item in group}
    for item in removed:
        for result in item.results:
            if result not in carries[-1] and any(use.operation not in removed for use in result.uses):
                return None
    strides = _strides(groups, carries)
    if not strides:
        return None

    state, *partials = carries[0]
    steps = sorted(set(strides.values()))
    header = Block(arg_types=[state.type, *([builtin.i32] * (1 + len(steps))), *(v.type for v in partials)])
    body = Block(arg_types=[state.type])
    exit_block = block.split_before(op, arg_types=[v.type for v in carries[-1]])
    block.parent.insert_block_before([header, body], exit_block)
    for result, arg in zip(carries[-1], exit_block.args, strict=True):
        result.replace_all_uses_with(arg)
    zero, one, stop = _constant(0), _constant(1), _constant(panels - 1)
    block.insert_ops_before([zero, one, stop, cf.BranchOp(header, state, zero, *([zero] * len(steps)), *partials)],
                            groups[0][0])
    token, index, *args = header.args
    offsets = dict(zip(steps, args[:len(steps)], strict=True))
    values = args[len(steps):]
    more = arith.CmpiOp(index, stop, "ult")
    header.add_ops([more, cf.ConditionalBranchOp(more, body, [token], exit_block, [token, *values])])

    mapping = dict(zip(carries[0], [body.args[0], *values], strict=True))
    for op in groups[0]:
        clone = op.clone(mapping)
        body.add_op(clone)
        if op in strides:
            shifted = arith.AddiOp(clone, offsets[strides[op]])
            body.add_op(shifted)
            mapping[op.result] = shifted.result
    advance = arith.AddiOp(index, one)
    body.add_op(advance)
    updates = []
    for stride, offset in offsets.items():
        step = _constant(stride)
        updates.append(arith.AddiOp(offset, step))
        body.add_ops([step, updates[-1]])
    token, *values = (mapping[v] for v in carries[1])
    body.add_op(cf.BranchOp(header, token, advance, *updates, *values))
    for group in reversed(groups):
        for op in reversed(group):
            block.erase_op(op)
    return str(module).removeprefix("builtin.")


def column_program(selection, root, panels, rows, bias):
    original = (root / "program.bin").read_bytes()
    if panels < 4:
        return original, root
    record = json.loads((root / "compile.json").read_text())
    if record["physical_weight_residency"] or record["physical_partial_residency"]:
        return original, root
    try:
        source = compact_columns((root / "virtual.mlir").read_text(), panels, rows)
        if source is not None:
            loop = root.parent / "loop"
            stages = selection.design.software["mappings"][selection.mapping]["stages"]
            roles = {stage["role"]: stage["instruction"] for stage in stages}
            products = {roles["first_product"]: rows, roles["next_product"]: rows,
                        roles["load_seed"]: rows, roles["readout"]: 2 * rows,
                        "VMUL_BF16": rows, "VADD_BF16": rows if bias else 0}
            if selection.mapping == "mxu0_matmul":
                products[roles["load_weights"]] = 2 * rows
            image, _, _ = vpu_image.compile_virtual(source, selection.design, selection.geometry, selection.binaries,
                                                    loop, mapping=selection.mapping, products=products)
            if len(image) < len(original):
                device_image.prove_instruction_budget(loop, selection.binaries)
                return image, loop
    except (ValueError, CalledProcessError):
        pass
    return original, root
