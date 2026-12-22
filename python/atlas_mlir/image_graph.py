"""Link Atlas group images with compiled host regions, as Merlin tutorial 08 does.

By default the placed dispatches are cut into images that fit the
image capacity declared in the Atlas spec, and an image with a PACK keeps its
BF16 rows below the native compiler's PACK scratch. A caller can pass its own selection.
Merlin checks either one, and the OOT compiler still refuses an emitted image
that exceeds instruction memory. Each host span is compiled twice. The RV64
object from this repository's host profile is the deployed build. Merlin's
native loader builds the verification library.
"""

import json
import math
from pathlib import Path
import subprocess

import numpy as np
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.common.placed_ir import PLACEMENT
from merlin.compiler.frontend import ir
from merlin.oot.grading.probe import compile as compile_oot
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository.dispatch_checks import verify_image_graph
from merlin.runtime.device_image import link_runtime_calls
from merlin.runtime.host_phase import HostProfile
from merlin.verification import native
from merlin.verification.reference import storage_dtype
from xdsl.dialects import func

from atlas_mlir_native.authored_host import compile_static_host
from .toolchain import bin_dir, data_root

ROOT = data_root()


class CapacityError(ValueError):
    """One placed dispatch needs more than an Atlas image holds."""


def image_capacity(design):
    """The design's image capacity and separate port types, and the input slots below the native PACK scratch."""
    programming = design.software["programming"]
    capacity = programming["image_capacity"]
    abi = json.loads(subprocess.check_output([bin_dir() / "atlas-emit", "--tile-abi"], text=True))
    return {**capacity, "pack_input_slots": abi["pack_input_window_bytes"] // capacity["slot_bytes"],
            "separate_port_types": programming["separate_port_types"]}


def _slots(types, capacity):
    # Each port takes whole slots, and an FP8 port reserves the slot of a BF16 tile.
    return sum(-(-math.prod(t.get_shape()) * max(t.element_type.bitwidth, 16) // 8 // capacity["slot_bytes"])
               for t in types)


def _fits(program, rows, capacity):
    inputs, outputs = program.image_ports(rows)
    incoming = _slots((v.type for v in inputs), capacity)
    outgoing = _slots((v.type for v in outputs), capacity)
    frame = (incoming + outgoing) * capacity["slot_bytes"] + capacity["frame_guard_bytes"]
    # Tiles load through DMA staging. Only a BF16 row stays in the input window, which the PACK scratch splits.
    if any(row.mapping == "pack_fp8" for row in rows) and any(
            len(v.type.get_shape()) == 1 for v in inputs[capacity["pack_input_slots"]:]):
        return False
    return (incoming <= capacity["input_slots"] and outgoing <= capacity["output_slots"]
            and frame <= capacity["frame_bytes"])


def _cuts(program, rows, capacity):
    """Prefer complete chains and equal slices for binary reuse."""
    calls = {row.call for row in rows}
    sinks = {i + 1 for i, row in enumerate(rows)
             if not any(use.operation in calls for v in row.call.results for use in v.uses)}
    cuts = [0]
    while (first := cuts[-1]) < len(rows):
        end = complete = first
        while end < len(rows) and _fits(program, rows[first:end + 1], capacity):
            end += 1
            if end in sinks:
                complete = end
        if end == first:
            raise CapacityError(f"placed dispatch {rows[first].function.sym_name.data} exceeds image capacity, "
                                "so placement must split it")
        cuts.append(complete if complete > first else end)

    # Equal slices can also reuse the same binary. Keep the greedy launch count.
    width, tail = divmod(len(rows), len(cuts) - 1)
    if not tail and len(cuts) > 2:
        equal = range(0, len(rows) + 1, width)
        if all(b in sinks and _fits(program, rows[a:b], capacity) for a, b in zip(equal, equal[1:])):
            return equal
    return cuts


def _separate(row, capacity):
    """Whether a dispatch has a port of a type whose lanes the design gives images of their own."""
    signature = row.function.function_type
    return any(str(t.element_type) in capacity["separate_port_types"] for t in (*signature.inputs, *signature.outputs))


def plan_images(program, capacity):
    """Pack adjacent dispatches up to each host or unit boundary."""
    rows = program.dispatches
    selection, first = {}, 0
    for end, row in enumerate(rows, 1):
        if (end < len(rows) and rows[end].unit == row.unit and rows[end].call.prev_op is row.call
                and (row.mapping == rows[end].mapping
                     or not (_separate(row, capacity) or _separate(rows[end], capacity)))):
            continue
        cuts = _cuts(program, rows[first:end], capacity)
        for a, b in zip(cuts, cuts[1:]):
            selection[tuple(range(first + a, first + b))] = f"atlas_image_{len(selection)}"
        first = end
    return selection


def sink_allocations(text):
    """Give each host consumer of an operand-free tensor.empty an allocation in its own host span.

    CSE can share one empty between operations that a placed dispatch separates.
    Left in place it becomes a host region of its own, or one region hands the
    uninitialized buffer to another as an extra port. A consumer that a placed
    call separates from the allocation gets a copy just before it. Contiguous
    host spans stay as they are.
    """
    module = ir.parse(text)
    block = ir.entry_function(module).body.block
    ops = list(block.ops)
    order = {op: n for n, op in enumerate(ops)}
    placed = {op.sym_name.data for op in module.ops if isinstance(op, func.FuncOp) and PLACEMENT in op.attributes}

    def top(op):
        while op.parent_block() is not block:
            op = op.parent_op()
        return op

    cuts = {op for op in ops if ir.op_name(op) == "func.call" and op.callee.string_value() in placed}

    changed = False
    for empty in ops:
        if ir.op_name(empty) != "tensor.empty" or empty.operands or not empty.results[0].uses:
            continue
        current, position = empty, order[empty] + 1
        hosts = {top(use.operation) for use in empty.results[0].uses} - cuts
        for user in sorted(hosts, key=order.__getitem__):
            if not cuts.isdisjoint(ops[position:order[user]]):
                copy = empty.clone()
                block.insert_op_before(copy, user)
                current.results[0].replace_uses_with_if(
                    copy.results[0], lambda use: top(use.operation) in hosts)
                current, changed = copy, True
            hosts.remove(user)
            position = order[user] + 1
        if not empty.results[0].uses:
            block.erase_op(empty)
    return ir.print_generic(module) if changed else text


def localize_splats(text):
    """Keep shared padding constants out of the tensor-only host call ABI."""
    module = ir.parse(text)
    block = ir.entry_function(module).body.block
    region, constants, changed = 0, {}, False
    for op in list(block.ops):
        if ir.op_name(op) == "func.call":
            region += 1
        elif ir.op_name(op) == "arith.constant":
            constants[op.results[0]] = region
        elif ir.op_name(op) == "tensor.splat" and constants.get(op.operands[0], region) != region:
            value = op.operands[0]
            local = value.owner.clone()
            block.insert_op_before(local, op)
            op.operands[0] = local.results[0]
            if not value.uses:
                block.erase_op(value.owner)
            changed = True
    return ir.print_generic(module) if changed else text


def link(source, out, *, design, design_path, context, selection=None, timeout=600):
    """Compile every image and host region of a placed program and check the linked graph."""
    text, out = sink_allocations(Path(source).read_text()), Path(out).resolve()
    text = localize_splats(text)
    program = PlacedProgram(text, design)
    capacity = image_capacity(design)
    if selection is None:
        selection = plan_images(program, capacity)
    if not selection:
        raise ValueError("an Atlas deploy requires at least one placed image")
    graph, slices, hosts = program.image_graph(selection)
    for indices in selection:
        if not _fits(program, [program.dispatches[i] for i in indices], capacity):
            raise CapacityError(f"selected image {selection[indices]} exceeds image capacity")
    images, regions = {}, {}
    for symbol, sliced in slices.items():
        path = out / symbol / "slice.mlir"
        path.parent.mkdir(parents=True)
        path.write_text(sliced)
        compile_oot(ROOT, path, path.parent / "compiled", context=context, design=design_path)
        images[symbol] = path, path.parent / "compiled/compile.json"
    profile = HostProfile.load(ROOT)
    for symbol, region in hosts.items():
        path = out / symbol / "host.mlir"
        (path.parent / "rv64").mkdir(parents=True)
        path.write_text(region)
        deployed, _, temporary = compile_static_host(path, path.parent / "rv64", profile, timeout)
        verifier = native.compile_program(region, path.parent / "native", name=symbol)
        # An allocation computes nothing; after CSE its provenance may name another site.
        sites = sorted({site.data for op in ir.parse(region).walk() if ir.op_name(op) != "tensor.empty"
                        for site in op.attributes.get("prov.original_sites", ())})
        regions[symbol] = {"rv64_object": deployed.relative_to(out).as_posix(), "rv64_sha256": sha256_file(deployed),
                           "target_triple": profile.target_triple, "temporary_bytes": temporary, "sites": sites,
                           "native_library": verifier["library"].relative_to(out).as_posix(),
                           "native_sha256": sha256_file(verifier["library"]),
                           "arguments": verifier["arguments"], "results": verifier["results"]}
    link_runtime_calls(ir.parse(graph), images, out / "linked.mlir", design=design)
    record = verify_image_graph(text, selection, out / "linked.mlir", design=design)
    record.update(groups=[{"indices": list(indices), "symbol": symbol} for indices, symbol in sorted(selection.items())],
                  host_regions=regions)
    write_pretty_json(out / "image-graph.json", record)
    return record


def verify_host_execution(out, calls):
    """Check every host region including layout inside a multi-panel row program."""
    from merlin.verification import reference

    for symbol, args, results in calls:
        module = reference.parse((out / symbol / "host.mlir").read_text())
        params = ir.entry_function(module).function_type.inputs
        arrays = [np.frombuffer(value, dtype=storage_dtype(str(typ.element_type))).reshape(typ.get_shape())
                  for value, typ in zip(args, params, strict=True)]
        expected = reference.evaluate(module, arrays)
        if [v.tobytes() for v in expected] != list(results):
            raise ValueError(f"native host region @{symbol} differs from its tensor program")


def native_host_binder(out, record):
    """Bind each host declaration to its natively compiled region for verification."""
    def bind(symbol, signature):
        region = record["host_regions"][symbol]
        compiled = {"library": Path(out) / region["native_library"], "arguments": region["arguments"],
                    "results": [(element, tuple(shape)) for element, shape in region["results"]]}
        if sha256_file(compiled["library"]) != region["native_sha256"]:
            raise ValueError(f"the native build of @{symbol} differs from the link record")
        shapes = [tuple(t.get_shape()) for t in signature.inputs]

        def run(arguments, _context=None):
            arrays = [np.frombuffer(value, dtype=storage_dtype(element)).reshape(shape) for value, element, shape
                      in zip(arguments, compiled["arguments"], shapes, strict=True)]
            outputs, _ = native.execute(compiled, arrays, repeats=1)
            return [output.tobytes() for output in outputs]

        return run

    return bind
