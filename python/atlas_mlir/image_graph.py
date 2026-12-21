"""Link Atlas group images with compiled host regions, as Merlin tutorial 08 does.

By default the placed dispatches are cut into connected images that fit the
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
from merlin.oot.placement import PlacedProgram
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


def plan_images(program, capacity):
    """Cut the dispatch sequence into the longest connected runs that each fit one image.

    A run stops at a host operation. A cut inside a K chain exports the BF16
    partial, which the next image takes as its seed. Cuts between chains split
    the output by rows or columns.
    """
    rows = program.dispatches
    position = {op: n for n, op in enumerate(ir.entry_function(program.module).body.block.ops)}

    def ports(members):
        calls = {row.call for row in members}
        local = {value for row in members for value in row.call.results}
        inputs = [value.type for row in members for value in row.call.operands if value not in local]
        outputs = [value.type for value in local if not value.uses or any(use.operation not in calls
                                                                           for use in value.uses)]
        return _slots(inputs, capacity), _slots(outputs, capacity)

    def fits(inputs, outputs):
        frame = (inputs + outputs) * capacity["slot_bytes"] + capacity["frame_guard_bytes"]
        return (inputs <= capacity["input_slots"] and outputs <= capacity["output_slots"]
                and frame <= capacity["frame_bytes"])

    selection, first = {}, 0
    while first < len(rows):
        if not fits(*(needed := ports(rows[first:first + 1]))):
            raise CapacityError(
                f"placed dispatch {first} needs {needed[0]} input and {needed[1]} output slots, more than one "
                f"Atlas image holds ({capacity['input_slots']} and {capacity['output_slots']} slots of "
                f"{capacity['slot_bytes']} bytes in a {capacity['frame_bytes']}-byte frame), "
                "so placement must split it")
        end, component = first + 1, {}
        for stop in range(first + 1, len(rows) + 1):
            row = rows[stop - 1]
            if stop > first + 1 and (row.unit != rows[first].unit
                                     or position[row.call] != position[rows[stop - 2].call] + 1):
                break
            joined = {component[value] for value in row.call.operands if value in component}
            component = {value: stop if label in joined else label for value, label in component.items()}
            component.update(dict.fromkeys(row.call.results, stop))
            inputs, outputs = ports(rows[first:stop])
            if inputs > capacity["input_slots"]:
                break
            if len(set(component.values())) == 1 and fits(inputs, outputs):
                end = stop
        selection[tuple(range(first, end))] = f"atlas_image_{len(selection)}"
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
    if selection is None:
        selection = plan_images(program, design.software["programming"]["image_capacity"])
    if not selection:
        raise ValueError("an Atlas deploy requires at least one placed image")
    graph, slices, hosts = program.image_graph(selection)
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
