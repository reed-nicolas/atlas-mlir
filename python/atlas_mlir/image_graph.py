"""Link Atlas group images with compiled host regions, as Merlin tutorial 08 does.

By default the placed dispatches are cut into images that fit the
image capacity declared in the Atlas spec. A caller can pass its own selection.
Merlin checks either one, and the OOT compiler still refuses an emitted image
that exceeds instruction memory. Each host span is compiled twice. The RV64
object from this repository's host profile is the deployed build. Merlin's
native loader builds the verification library.
"""

import math
from pathlib import Path

import numpy as np
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.oot.grading.probe import compile as compile_oot
from merlin.oot.placement import PlacedProgram, image_ports
from merlin.oot.repository.dispatch_checks import verify_image_graph
from merlin.runtime.device_image import link_runtime_calls
from merlin.runtime.host_phase import HostProfile
from merlin.verification import native
from merlin.verification.reference import storage_dtype

from atlas_mlir_native.authored_host import compile_static_host
from .toolchain import data_root

ROOT = data_root()


class CapacityError(ValueError):
    """One placed dispatch needs more than an Atlas image holds."""


def _slots(types, capacity):
    # Each port takes whole slots, and an FP8 port reserves the slot of a BF16 tile.
    return sum(-(-math.prod(t.get_shape()) * max(t.element_type.bitwidth, 16) // 8 // capacity["slot_bytes"])
               for t in types)


def _fits(rows, capacity):
    inputs, outputs = image_ports(rows, independent=True)
    incoming = _slots((v.type for v in inputs), capacity)
    outgoing = _slots((v.type for v in outputs), capacity)
    frame = (incoming + outgoing) * capacity["slot_bytes"] + capacity["frame_guard_bytes"]
    return (incoming <= capacity["input_slots"] and outgoing <= capacity["output_slots"]
            and frame <= capacity["frame_bytes"])


def _cuts(rows, capacity):
    """Prefer complete chains and balance equal slices to reduce register pressure."""
    calls = {row.call for row in rows}
    sinks = {i + 1 for i, row in enumerate(rows)
             if not any(use.operation in calls for v in row.call.results for use in v.uses)}
    cuts = [0]
    while (first := cuts[-1]) < len(rows):
        end = complete = first
        while end < len(rows) and _fits(rows[first:end + 1], capacity):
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
        if all(b in sinks and _fits(rows[a:b], capacity) for a, b in zip(equal, equal[1:])):
            return equal
    return cuts


def plan_images(program, capacity):
    """Pack adjacent dispatches up to each host or unit boundary."""
    rows = program.dispatches
    selection, first = {}, 0
    for end, row in enumerate(rows, 1):
        if end < len(rows) and rows[end].unit == row.unit and rows[end].call.prev_op is row.call:
            continue
        cuts = _cuts(rows[first:end], capacity)
        for a, b in zip(cuts, cuts[1:]):
            selection[tuple(range(first + a, first + b))] = f"atlas_image_{len(selection)}"
        first = end
    return selection


def sink_allocations(text):
    """Move each operand-free tensor.empty in the entry block to just before its first user.

    CSE can share one empty between a device restore and a host operation. Left in
    place it becomes a host region of its own, so its consumer's region gains an
    extra argument. Next to its user it joins that user's region.
    """
    module = ir.parse(text)
    block = ir.entry_function(module).body.block
    order = {op: n for n, op in enumerate(block.ops)}

    def top(op):
        while op.parent_block() is not block:
            op = op.parent_op()
        return op

    moved = False
    for op in list(block.ops):
        if ir.op_name(op) == "tensor.empty" and not op.operands and op.results[0].uses:
            first = min((top(use.operation) for use in op.results[0].uses), key=order.__getitem__)
            if order[first] > order[op] + 1:
                op.detach()
                block.insert_op_before(op, first)
                moved = True
    return ir.print_generic(module) if moved else text


def link(source, out, *, design, design_path, context, selection=None, timeout=600):
    """Compile every image and host region of a placed program and check the linked graph."""
    text, out = sink_allocations(Path(source).read_text()), Path(out).resolve()
    program = PlacedProgram(text, design)
    capacity = design.software["programming"]["image_capacity"]
    if selection is None:
        selection = plan_images(program, capacity)
    if not selection:
        raise ValueError("an Atlas deploy requires at least one placed image")
    graph, slices, hosts = program.image_graph(selection, independent=True)
    for indices in selection:
        if not _fits([program.dispatches[i] for i in indices], capacity):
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
    record = verify_image_graph(text, selection, out / "linked.mlir", design=design, independent=True)
    record.update(groups=[{"indices": list(indices), "symbol": symbol} for indices, symbol in sorted(selection.items())],
                  host_regions=regions)
    write_pretty_json(out / "image-graph.json", record)
    return record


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
