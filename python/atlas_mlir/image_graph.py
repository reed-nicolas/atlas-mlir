"""Link Atlas group images with compiled host regions, as Merlin tutorial 08 does.

By default each maximal group that Merlin's group search admits becomes one
Atlas image. A caller can pass its own selection, which Merlin checks. The OOT
compiler refuses any image that exceeds Atlas capacity. Each host
span is compiled twice. The RV64 object from this repository's host profile is
the deployed build. Merlin's native loader builds the verification library.
"""

from pathlib import Path

import numpy as np
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.schedule.program import group, group_candidates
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


def select_groups(program):
    """Map each maximal admitted group, and each ungrouped dispatch, to one image symbol."""
    # Check a complete chain directly before the bounded subgroup search.
    indices = tuple(range(len(program.dispatches)))
    if len(indices) > 1:
        try:
            group(program.schedule, indices)
        except ValueError:
            pass
        else:
            return {indices: "atlas_image_0"}
    # Independent output tiles can each have a long chain of private producers.
    # Cut after each sink and let Merlin check every resulting connected group.
    calls = {row.call for row in program.dispatches}
    cuts = [0] + [i + 1 for i, row in enumerate(program.dispatches)
                  if not any(use.operation in calls for v in row.call.results for use in v.uses)]
    if len(cuts) > 2:
        chains = [tuple(range(a, b)) for a, b in zip(cuts, cuts[1:])]
        try:
            for chain in chains:
                if len(chain) > 1:
                    group(program.schedule, chain)
        except ValueError:
            pass
        else:
            return {chain: f"atlas_image_{i}" for i, chain in enumerate(chains)}
    found = group_candidates(program.schedule)
    if found["limit_reached"]:
        raise ValueError("the group search stopped at its candidate limit, so pass a selection")
    spans = [set(group.indices) for group in found["groups"]]
    maximal = sorted({tuple(sorted(s)) for s in spans if not any(s < other for other in spans)})
    covered = [i for indices in maximal for i in indices]
    if len(covered) != len(set(covered)):
        raise ValueError(f"a connected run is longer than the {found['max_members']}-member group search, "
                         "so pass a selection")
    rows = maximal + [(i,) for i in range(len(program.dispatches)) if i not in covered]
    return {indices: f"atlas_image_{n}" for n, indices in enumerate(sorted(rows))}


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
        selection = select_groups(program)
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
