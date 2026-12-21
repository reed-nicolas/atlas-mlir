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
from merlin.compiler.schedule.program import group_candidates
from merlin.oot.grading.probe import compile as compile_oot
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository.dispatch_checks import verify_image_graph
from merlin.runtime.device_image import link_runtime_calls
from merlin.runtime.host_phase import HostProfile, compile_host
from merlin.verification import native
from merlin.verification.reference import storage_dtype

ROOT = Path(__file__).resolve().parents[2]


def select_groups(program):
    """Map each maximal admitted group, and each ungrouped dispatch, to one image symbol."""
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


def link(source, out, *, design, design_path, context, selection=None, timeout=600):
    """Compile every image and host region of a placed program and check the linked graph."""
    text, out = Path(source).read_text(), Path(out).resolve()
    if selection is None:
        selection = select_groups(PlacedProgram(text, design))
    if not selection:
        raise ValueError("an Atlas deploy requires at least one placed image")
    graph, slices, hosts = PlacedProgram(text, design).image_graph(selection)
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
        kind = ir.entry_function(ir.parse(region)).function_type
        deployed = compile_host(path, path.parent / "rv64", len(kind.inputs) + len(kind.outputs), timeout,
                                profile=profile)
        verifier = native.compile_program(region, path.parent / "native", name=symbol)
        regions[symbol] = {"rv64_object": deployed.relative_to(out).as_posix(), "rv64_sha256": sha256_file(deployed),
                           "target_triple": profile.target_triple,
                           "native_library": verifier["library"].relative_to(out).as_posix(),
                           "native_sha256": sha256_file(verifier["library"]),
                           "arguments": verifier["arguments"], "results": verifier["results"]}
    link_runtime_calls(ir.parse(graph), images, out / "linked.mlir", design=design)
    record = verify_image_graph(text, selection, out / "linked.mlir", design=design)
    record.update(groups=[{"indices": list(indices), "symbol": symbol} for indices, symbol in selection.items()],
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
