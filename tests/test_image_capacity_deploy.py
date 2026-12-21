"""Deploy a linear larger than one Atlas image as planned images and grade it on Penguin.

ATLAS_CAPACITY_EXPORT selects a sealed export, such as the roster's qlinear kit.
Without it, the test exports a bias-free linear with TinyLlama q_proj's depth.
"""

from hashlib import sha256
import json
import os
from pathlib import Path

import pytest
import torch
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.oot.placement import PlacedProgram
from merlin.verification.numerical import load_program
from safetensors.torch import load_file
from xdsl.dialects.func import CallOp, FuncOp

from test_hardware_goldens import goldens
from test_mixed_matrix_image import ROOT

SPEC = Path(os.environ["MERLIN_OOT_DESIGN"])
FLIP = 1  # The sign byte of the first activation.


def _bytes(value):
    return value.contiguous().view(torch.uint8).numpy().tobytes()


def _panels(matrix):
    """Row-major 32 by 32 panels of a matrix with any leading unit dimensions."""
    matrix = matrix.reshape(matrix.shape[-2:])
    return [_bytes(part) for row in matrix.split(32, 0) for part in row.split(32, 1)]


def _geometry(linear):
    """Row, K, and column panel counts of the export's one linear."""
    site, = linear.metadata["policy"]["sites"].values()
    n, k = site["weight"]["codes_shape"]
    shape = tuple(linear.fixtures[0].inputs[0].shape)
    return shape[-2] // 32, k // 32, n // 32, shape


@pytest.fixture(scope="module")
def linear(tmp_path_factory):
    from atlas_mlir.torchao import activate
    from atlas_mlir_native.export_loader import load_export

    activate()
    if path := os.environ.get("ATLAS_CAPACITY_EXPORT"):
        return load_export(path)
    K, N = 2048, 256  # TinyLlama q_proj's depth, and 8 of its 64 column panels
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    class QProjSlice(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(K, N, bias=False)

        def forward(self, x):
            return self.q_proj(x)

    def build():
        module = QProjSlice().to(torch.bfloat16)
        generator = torch.Generator().manual_seed(23)
        with torch.no_grad():
            # Three panel magnitudes, as the sealed qlinear kit has, give distinct per-panel exponents.
            panels = (2.0 ** (torch.arange(N) // 32 % 3 - 1)).unsqueeze(1)
            module.q_proj.weight.copy_(torch.randn(N, K, generator=generator, dtype=torch.float64) * K ** -0.5 * panels)
        return module

    path = tmp_path_factory.mktemp("qproj_slice") / "source"
    samples = [(torch.randn(32, K, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
                .to(torch.bfloat16),) for seed in (51, 52)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        assert export_module(build, samples, samples, algo="atlas_v1_awq_tile_static", out_dir=path)["ok"]
    make_bundle_manifest(path)
    return load_export(path)


def boundary(linear, x):
    """Replay the sealed FX graph on hardware numerics and keep the packed activation and the output."""
    graph = torch.export.load(linear.graph_path).module()
    engine = goldens.replay(goldens.hardware(), graph)
    node, = (n for n in graph.graph.nodes if n.target is torch.ops.atlas.qlinear.default)
    values, step = {}, engine.run_node

    def run_node(n):
        values[n.name] = step(n)
        return values[n.name]

    engine.run_node = run_node
    rows, depth, _, shape = _geometry(linear)
    panels = torch.frombuffer(bytearray(b"".join(x)), dtype=torch.bfloat16).reshape(rows, depth, 32, 32)
    output = engine.run(panels.permute(0, 2, 1, 3).reshape(shape))
    return _panels(values[node.args[0].name]), _panels(output)


def flipped(panels):
    changed = bytearray(panels[0])
    changed[FLIP] ^= 0x80
    return [bytes(changed), *panels[1:]]


@pytest.fixture(scope="module")
def deployed(linear, tmp_path_factory):
    from atlas_mlir.image_graph import link
    from atlas_mlir_native.export_capture import capture
    from merlin.oot.repository import hooks

    design = load_design(SPEC)
    root = tmp_path_factory.mktemp("qproj")
    cases, sources = {}, set()
    for case in linear.fixtures:
        out = root / f"case_{case.index}"
        capture(ROOT, design, linear.root, out, fixture=case.index)
        report = hooks.lower(ROOT, out / "bundle", [design], out / "lowered", check_level="final",
                             elements=frozenset({"bf16", "f8E4M3FN"}))
        assert report["ok"] and report["programs"]["forward"]["check"]
        source = out / "lowered/forward/interface.mlir"
        sources.add(source.read_text())
        manifest, = json.loads((out / "bundle/bundle.json").read_text())["programs"]
        live = [r["index"] for r in manifest["arguments"] if r["kind"] == "input"]
        arguments = tuple(a.tobytes() for a in load_program(out / "bundle", "forward", io_only=True).arguments)
        key = f"case_{case.index}.output_0"
        expected = load_file(out / "goldens/goldens.safetensors")[key]
        seal = json.loads((out / "goldens/seal.json").read_text())
        assert sha256(_bytes(expected)).hexdigest() == seal["cases"][case.index]["outputs"][key]
        x = [arguments[i] for i in live]
        captured = {"fixture": boundary(linear, x), "flipped": boundary(linear, flipped(x))}
        assert captured["fixture"][1] == _panels(expected) and captured["flipped"][1] != captured["fixture"][1]
        cases[case.index] = dict(arguments=arguments, live=live, captured=captured, source=source)
    # Weights are live arguments, so both fixtures place one program and share its images.
    rows, depth, _, _ = _geometry(linear)
    assert len(sources) == 1 and len(live) == rows * depth
    record = link(source, root / "linked", design=design, design_path=SPEC, context=source.with_name("context.json"))
    return design, root, record, cases, _geometry(linear)


@pytest.fixture(scope="module")
def placed(deployed):
    design, _, _, cases, _ = deployed
    return PlacedProgram(cases[0]["source"].read_text(), design)


def test_planned_images_fit_and_link(deployed):
    from merlin.runtime.device_image import load_image

    design, root, record, _, (rows, depth, width, _) = deployed
    capacity = design.software["programming"]["image_capacity"]
    # One row needs rows * depth activation panels and depth * width weight tiles, more than one image holds.
    assert depth + depth * width > capacity["input_slots"]
    covered = [i for group in record["groups"] for i in group["indices"]]
    assert covered == list(range(len(covered))) and len(record["groups"]) > rows and record["hosts"] == []
    for group in record["groups"]:
        image = load_image(root / "linked" / group["symbol"] / "compiled/compile.json", design)
        ports = [len(image.abi[role]) for role in ("inputs", "outputs")]
        assert ports[0] <= capacity["input_slots"] and ports[1] <= capacity["output_slots"]
    (root / "plan.json").write_text(json.dumps([len(group["indices"]) for group in record["groups"]]))


@pytest.mark.parametrize("case", [0, 1])
def test_planned_images_are_exact_and_fail_wrong_results(deployed, case):
    from atlas_mlir.exactness.penguin_model import verify_runner
    from merlin.runtime.device_image import image_binder, link_image_calls, load_image
    from tools.check_penguin_image import check

    design, root, record, cases, (rows, depth, width, _) = deployed
    row, out = cases[case], root / "linked"
    module = ir.parse((out / "linked.mlir").read_text())
    entry = ir.entry_function(module).body.block
    calls = [op for op in entry.ops if isinstance(op, CallOp)]
    symbols = [call.callee.root_reference.data for call in calls]
    declarations = {op.sym_name.data: op for op in module.ops if isinstance(op, FuncOp) and not op.body.blocks}
    runner = Path(os.environ["MERLIN_PENGUIN_PERFMODEL"])
    runner_digest = verify_runner(runner)
    images = {s: load_image(out / s / "compiled/compile.json", design) for s in symbols}
    invoke = link_image_calls(out / "linked.mlir", design=design, bind=image_binder(
        ROOT, design=design, penguin=runner, max_cycles=2_000_000, timeout=600))

    def execute(name, arguments):
        timings = []
        actual = list(invoke(list(arguments), timings.append))
        assert [t["image_sha256"] for t in timings] == [sha256(images[s].code).hexdigest() for s in symbols]
        assert all(t["halt"] == "ecall" and t["numerics"] == "rtl" and t["executable_sha256"] == runner_digest
                   for t in timings)
        launches = [dict(image=s, cycles=t["cycles"], dma_bytes=sum(d["bytes"] for d in t["dma"]))
                    for s, t in zip(symbols, timings, strict=True)]
        (root / f"case_{case}" / f"{name}.json").write_text(json.dumps(dict(
            launches=launches, cycles=sum(r["cycles"] for r in launches),
            dma_bytes=sum(r["dma_bytes"] for r in launches),
            output_sha256=sha256(b"".join(actual)).hexdigest()), indent=2))
        return actual

    # A pack image turns its live panels, in order, into its FP8 results, which later images read.
    live = [entry.args[i] for i in row["live"]]
    packs = {}
    for call in calls:
        codes = [r for r in call.results if str(r.type).endswith("f8E4M3FN>")]
        panels = [live.index(a) for a in call.arguments if a in live]
        assert len(codes) == len(panels)
        packs.update(zip(codes, panels))
    assert sorted(packs.values()) == list(range(rows * depth))
    columns = list(entry.last_op.operands)
    assert len(columns) == rows * width and all(c.owner in calls for c in columns)

    def values(packed, outputs, *, x):
        """Every boundary value of one replay: the arguments, the packed panels, and the output columns."""
        known = dict(zip(entry.args, row["arguments"], strict=True))
        known.update({entry.args[i]: v for i, v in zip(row["live"], x, strict=True)})
        known.update({code: packed[panel] for code, panel in packs.items()})
        known.update(zip(columns, outputs, strict=True))
        return known

    def grade(name, x, given, expected, *, interlocked=True):
        """Grade each image on Penguin's whole frame, reading one replay's boundary values and expecting another's."""
        inputs, goldens = values(*given, x=x), values(*expected, x=x)
        results = []
        for call, symbol in zip(calls, symbols, strict=True):
            result = check(images[symbol], [inputs[v] for v in call.arguments], [goldens[v] for v in call.results],
                           root / f"case_{case}" / name / symbol, runner=runner, runner_sha256=runner_digest,
                           interlocked=interlocked, design=design, signature=declarations[symbol].function_type)
            assert result["completed"] and result["model"]["numerics"] == "rtl" and result["model"]["cycles"] > 0
            assert result["passed"] == result["memory_exact"]
            results.append(result)
        return results

    arguments, live = row["arguments"], row["live"]
    fixture, flip = row["captured"]["fixture"], row["captured"]["flipped"]
    x = [arguments[i] for i in live]
    assert execute("invoke", arguments) == fixture[1]
    exact = grade("exact", x, fixture, fixture)
    assert all(r["passed"] for r in exact)
    assert all(r["passed"] for r in grade("strict", x, fixture, fixture, interlocked=False))

    changed = list(arguments)
    for i, value in zip(live, flipped(x), strict=True):
        changed[i] = value
    negative = execute("invoke-flip", changed)
    assert negative == flip[1] and negative != fixture[1]
    replayed = grade("replay", flipped(x), flip, flip)
    mismatch = grade("mismatch", flipped(x), flip, fixture)
    assert all(r["passed"] for r in replayed)
    # The flipped byte changes the first packed panel, and through it every column of the first row.
    # An image fails exactly when one of its results differs between the two replays.
    before, after = values(*fixture, x=x), values(*flip, x=flipped(x))
    moved = {v for v in before if after[v] != before[v]}
    assert [r["passed"] for r in mismatch] == [not moved & set(call.results) for call in calls]
    assert not all(r["passed"] for r in mismatch)
    assert [r["actual_memory_sha256"] for r in mismatch] == [r["expected_memory_sha256"] for r in replayed]

    wrong = [*fixture[1][:-1], bytes([fixture[1][-1][0] ^ 1]) + fixture[1][-1][1:]]
    corrupt = grade("corrupt", x, fixture, (fixture[0], wrong))
    assert [r["passed"] for r in corrupt] == [True] * (len(calls) - 1) + [False]
    assert corrupt[-1]["actual_memory_sha256"] == exact[-1]["expected_memory_sha256"]


def test_a_k_cut_carries_its_bf16_partial_as_a_seed(deployed, placed, tmp_path):
    from atlas_mlir.image_graph import link, plan_images
    from merlin.runtime.device_image import image_binder, link_image_calls

    design, root, planned, cases, (rows, depth, width, _) = deployed
    source = cases[0]["source"]
    # With 100 input slots, no column chain fits one image, so a cut falls inside K.
    capacity = dict(design.software["programming"]["image_capacity"], input_slots=100)
    assert 2 * depth > capacity["input_slots"]
    selection = plan_images(placed, capacity)
    record = link(source, tmp_path / "linked", design=design, design_path=SPEC,
                  context=source.with_name("context.json"), selection=selection)
    module = ir.parse((tmp_path / "linked/linked.mlir").read_text())
    entry = ir.entry_function(module).body.block
    calls = [op for op in entry.ops if isinstance(op, CallOp)]
    seeds = [r for c in calls for r in c.results
             if str(r.type) == "tensor<32x32xbf16>" and r.uses and all(isinstance(u.operation, CallOp) for u in r.uses)]
    # Each column chain is cut at least once, and each cut carries its BF16 partial to a later image.
    assert len(record["images"]) > len(planned["images"]) and len(seeds) >= rows * width
    (root / "k-cut-plan.json").write_text(json.dumps(dict(images=len(record["images"]), seeds=len(seeds))))
    invoke = link_image_calls(tmp_path / "linked/linked.mlir", design=design, bind=image_binder(
        ROOT, design=design, penguin=Path(os.environ["MERLIN_PENGUIN_PERFMODEL"]), max_cycles=2_000_000, timeout=600))
    for index, row in cases.items():
        x = [row["arguments"][i] for i in row["live"]]
        changed = list(row["arguments"])
        for i, value in zip(row["live"], flipped(x), strict=True):
            changed[i] = value
        for name, arguments, (_, expected) in (("invoke", row["arguments"], row["captured"]["fixture"]),
                                               ("invoke-flip", changed, row["captured"]["flipped"])):
            timings = []
            assert list(invoke(list(arguments), timings.append)) == expected
            assert len(timings) == len(calls) and all(t["halt"] == "ecall" and t["numerics"] == "rtl" for t in timings)
            (root / f"case_{index}" / f"k-cut-{name}.json").write_text(json.dumps(dict(
                launches=len(timings), cycles=sum(t["cycles"] for t in timings),
                dma_bytes=sum(d["bytes"] for t in timings for d in t["dma"])), indent=2))
        assert row["captured"]["flipped"][1] != row["captured"]["fixture"][1]


def test_one_image_does_not_fit(deployed, tmp_path):
    from atlas_mlir.image_graph import link

    design, _, record, cases, (rows, *_) = deployed
    source = cases[0]["source"]
    groups = [tuple(group["indices"]) for group in record["groups"]]
    everything = tuple(i for group in groups for i in group)
    # Rows share no SSA value, so the largest connected run is one row's dispatches. The later rows keep their plan.
    row = everything[:len(everything) // rows]
    later = (group for group in groups if group[0] >= len(row))
    selection = {row: "atlas_image_0"} | {group: f"atlas_image_{n + 1}" for n, group in enumerate(later)}
    # Either link checks the declared capacity first, or the compiler refuses the image's tile boundary.
    with pytest.raises((ValueError, RuntimeError), match="exceeds image capacity|tile boundary exceeds the selected design"):
        link(source, tmp_path / "one", design=design, design_path=SPEC, context=source.with_name("context.json"),
             selection=selection)


def test_a_dispatch_over_capacity_is_refused(deployed, placed):
    from atlas_mlir.image_graph import CapacityError, plan_images

    design = deployed[0]
    # Atlas mappings keep every placed port to one tile, so a smaller declared capacity stands in for a larger op.
    capacity = dict(design.software["programming"]["image_capacity"], input_slots=2)
    with pytest.raises(CapacityError, match=r"placed dispatch \S+ .*so placement must split it"):
        plan_images(placed, capacity)
