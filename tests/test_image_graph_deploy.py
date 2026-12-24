"""Deploy two MLP images around a host cumsum over the columns and grade the linked program on Penguin."""

from collections import Counter, OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
from itertools import accumulate
import json
from math import prod
from multiprocessing import active_children
import os
import re
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from atlas_mlir.deploy_placed import PlacedStages, moves_its_ports
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository.dispatch_checks import verify_image_graph
from merlin.verification import native
from merlin.verification.numerical import load_program
from merlin.verification.reference import storage_dtype
from safetensors.torch import load_file, save_file
from xdsl.dialects import arith
from xdsl.dialects.builtin import DenseIntOrFPElementsAttr, StringAttr, SymbolRefAttr, UnitAttr
from xdsl.dialects.func import CallOp, FuncOp

from test_hardware_goldens import goldens
from test_mixed_matrix_image import ROOT

SPEC = Path(os.environ["MERLIN_OOT_DESIGN"])
FLIP = 1  # The sign byte of the first activation.
CUMSUM = {"site": "cumsum", "target": "aten.cumsum.default",
          "reason": "requires a sum along the last dimension, not 0 of 2"}


def _bytes(value):
    return value.contiguous().view(torch.uint8).numpy().tobytes()


def _cumsum(path, dim):
    from atlas_mlir.torchao import activate
    from atlas_mlir_native.export_loader import load_export

    activate()
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    class MLPCumsumMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(32, 32)
            self.fc2 = torch.nn.Linear(32, 32)

        def forward(self, x):
            return torch.relu(self.fc2(torch.cumsum(torch.relu(self.fc1(x)), dim=dim)))

    def build():
        module = MLPCumsumMLP().to(torch.bfloat16)
        generator = torch.Generator().manual_seed(17)
        for linear in (module.fc1, module.fc2):
            with torch.no_grad():
                linear.weight.copy_(torch.randn(32, 32, generator=generator, dtype=torch.float64) * 32 ** -0.5)
                linear.bias.copy_(torch.randn(32, generator=generator, dtype=torch.float64) * 32 ** -0.5)
        return module

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        samples = [(torch.randn(32, 32, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
                    .to(torch.bfloat16),) for seed in (41, 42)]
        assert export_module(build, samples, samples, algo="atlas_v1_awq_tile_static", out_dir=path)["ok"]
        make_bundle_manifest(path)
    return load_export(path)


@pytest.fixture(scope="module")
def cumsum(tmp_path_factory):
    """Atlas sums only along rows, so this sum stays on the host."""
    return _cumsum(tmp_path_factory.mktemp("mlp_cumsum_mlp") / "source", 0)


def test_a_cumsum_along_the_rows_joins_both_images(tmp_path):
    from atlas_mlir.deploy import deploy

    out = deploy(_cumsum(tmp_path / "source", -1).root, out=tmp_path / "deployment")
    for root in (out, out / "fixtures/1"):
        record = json.loads((root / "kit/qualification/check.json").read_text())
        assert not record["placed"]["host_ops"] and record["positive"]["launch_count"] == 1
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"


@pytest.mark.parametrize("fault", (None, "overwritten"))
def test_a_later_launch_reads_a_tensor_that_the_host_never_copies(tmp_path, monkeypatch, apart, fault):
    from atlas_mlir.deploy import Refusal, deploy, verify_placed_kit

    check, launches = PlacedStages._check_placed, []

    def checked(self, context, gate):
        first, second = self.launches
        launches.append((first, second))
        if fault:  # The host writes this place between the two launches.
            self.launches[1] = replace(second, inputs=(*second.inputs, *second.relayed))
        return check(self, context, gate)

    monkeypatch.setattr(PlacedStages, "_check_placed", checked)
    source = _cumsum(tmp_path / "source", -1).root
    if fault:
        with pytest.raises(Refusal, match="reads a place where no earlier launch stored this tensor"):
            deploy(source, out=tmp_path / "deployment")
        return
    out = deploy(source, out=tmp_path / "deployment")
    for root, (first, second) in zip((out, out / "fixtures/1"), launches, strict=True):
        assert second.relayed and not first.outputs
        stored = {port["address"] for port in first.stored}
        assert {port["address"] for _, port in second.relayed} <= stored
        assert not stored & {port["address"] for port in second.stored}
        record = json.loads((root / "kit/qualification/check.json").read_text())
        assert record["positive"]["launch_count"] == 2
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
        verify_placed_kit(root / "kit", json.loads((root / "deploy-status.json").read_text()))


@pytest.mark.parametrize("fault", (None, "stray"))
def test_a_tile_between_two_images_of_a_launch_stays_in_vmem(tmp_path, monkeypatch, straight, fault):
    from atlas_mlir import image_graph
    from atlas_mlir.deploy import Refusal, deploy
    from atlas_mlir.exactness import penguin_model

    capacity, run_at, launches = image_graph.image_capacity, penguin_model.run_at, []
    monkeypatch.setattr(image_graph, "image_capacity", lambda *args: _framed(capacity(*args), 5))

    class Stages(PlacedStages):
        def _check_placed(self, context, gate):
            launches.extend(self.launches)
            return super()._check_placed(context, gate)

    def stray(*args, **options):
        """One more bit in the part of banks 3 to 5 that holds no tile."""
        run, memory = run_at(*args, **options)
        if options.get("dump_vmem"):
            run.vmem[0] = run.vmem[0][:-1] + bytes([run.vmem[0][-1] ^ 1])
        return run, memory

    source = _cumsum(tmp_path / "source", -1)
    stages = Stages(load_design(SPEC), replace(source, fixtures=source.fixtures[:1]), False)
    if fault:
        monkeypatch.setattr(penguin_model, "run_at", stray)
        with pytest.raises(Refusal, match="launch differs from its images run alone"):
            deploy(source.root, out=tmp_path / "deployment", stages=stages)
        return
    out = deploy(source.root, out=tmp_path / "deployment", stages=stages)
    launch, = launches
    assert len(launch.symbols) == 2 and len(launch.kept) == 1
    record = json.loads((out / "kit/qualification/check.json").read_text())
    assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"


def test_a_deploy_with_its_ports_on_chip_keeps_no_tile_and_passes_the_placed_check(tmp_path):
    from atlas_mlir.deploy import Refusal, deploy

    launches = []

    class Stages(PlacedStages):
        def _check_placed(self, context, gate):
            launches.extend(self.launches)
            return super()._check_placed(context, gate)

    source = _cumsum(tmp_path / "source", -1)
    stages = Stages(load_design(SPEC), replace(source, fixtures=source.fixtures[:1]), True)
    # Every check is through when the kit asks for the tools of the board, which this repository does not have.
    with pytest.raises(Refusal, match="JTAG requires runner tools from atlascc"):
        deploy(source.root, out=tmp_path / "deployment", stages=stages, jtag=True)
    launch, = launches
    assert not launch.kept and launch.stored == launch.ports[0]["outputs"]
    assert "PASS positive EXACT; negative executed output MISMATCH" in (tmp_path / "deployment/exact.log").read_text()


def boundary(cumsum, x):
    """Replay the sealed FX graph on hardware numerics and keep the values around the host cumsum."""
    graph = torch.export.load(cumsum.graph_path).module()
    engine = goldens.replay(goldens.hardware(), graph)
    node, = (n for n in graph.graph.nodes if n.target is torch.ops.aten.cumsum.default)
    values, step = {}, engine.run_node

    def run_node(n):
        values[n.name] = step(n)
        return values[n.name]

    engine.run_node = run_node
    x = torch.frombuffer(bytearray(x), dtype=torch.bfloat16).reshape(32, 32)
    output = engine.run(x)
    return _bytes(values[node.args[0].name]), _bytes(values[node.name]), _bytes(output)


def flipped(value):
    changed = bytearray(value)
    changed[FLIP] ^= 0x80
    return bytes(changed)


@pytest.fixture
def straight(monkeypatch):
    """A planner that holds no line, so that it plans no loop."""
    from atlas_mlir import image_graph

    monkeypatch.setattr(image_graph, "HELD_LINES", 0)


@pytest.fixture
def apart(monkeypatch, straight):
    """A frame of 5 tiles, and a launch for each image.

    Deploy starts a process for the second fixture, where these limits do not hold, so it runs in this one, after the
    first.
    """
    from atlas_mlir import image_graph
    from atlas_mlir_native import authored_application

    capacity, groups = image_graph.image_capacity, authored_application.launch_groups
    pool = SimpleNamespace(submit=lambda *args, **kwargs: SimpleNamespace(result=partial(*args, **kwargs)), shutdown=int)
    monkeypatch.setattr("atlas_mlir.deployment_link.worker_pool", lambda workers: pool)
    monkeypatch.setattr(image_graph, "image_capacity", lambda *args: _framed(capacity(*args), 5))
    monkeypatch.setattr(authored_application, "launch_groups",
                        lambda calls, images, capacity, *rest: groups(calls, images, 0, *rest))


@pytest.fixture(scope="module")
def deployed(cumsum, tmp_path_factory):
    from atlas_mlir.image_graph import image_capacity, link, plan_images
    from atlas_mlir_native.export_capture import capture
    from merlin.oot.repository import hooks

    design = load_design(SPEC)
    cases = {}
    for case in cumsum.fixtures:
        root = tmp_path_factory.mktemp(f"cumsum_{case.index}") / "case"
        capture(ROOT, design, cumsum.root, root, fixture=case.index)
        report = hooks.lower(ROOT, root / "bundle", [design], root / "lowered", check_level="final",
                             elements=frozenset({"bf16", "f8E4M3FN"}))
        assert report["ok"] and report["programs"]["forward"]["check"]
        hosts = json.loads((root / "source.json").read_text())["host_operations"]
        assert hosts == [CUMSUM]
        source = root / "lowered/forward/interface.mlir"
        data = load_program(root / "bundle", "forward", io_only=True)
        manifest, = json.loads((root / "bundle/bundle.json").read_text())["programs"]
        live, = (r["index"] for r in manifest["arguments"] if r["kind"] == "input")
        arguments = tuple(a.tobytes() for a in data.arguments)
        key = f"case_{case.index}.output_0"
        expected = load_file(root / "goldens/goldens.safetensors")[key].view(torch.uint8).numpy().tobytes()
        seal = json.loads((root / "goldens/seal.json").read_text())
        assert sha256(expected).hexdigest() == seal["cases"][case.index]["outputs"][key]
        # Before linking, check the host region natively on independently captured boundary values.
        program = PlacedProgram(source.read_text(), design)
        selection = plan_images(program, image_capacity(design))
        source = source.with_name("planned.mlir")
        source.write_text(ir.print_generic(program.module))
        _, _, hosts = program.image_graph(selection)
        (symbol, region), = hosts.items()
        compiled = native.compile_program(region, root / "boundary", name=symbol)
        captured = {"fixture": boundary(cumsum, arguments[live]), "flipped": boundary(cumsum, flipped(arguments[live]))}
        assert captured["fixture"][2] == expected and captured["flipped"][2] != expected
        element, = compiled["arguments"]
        for relu, total, _ in captured.values():
            words = np.frombuffer(relu, dtype=np.uint16).copy()
            words[np.argmax(words & 0x7FFF)] ^= 0x8000
            for value, agrees in ((relu, True), (words.tobytes(), False)):
                (host,), _ = native.execute(compiled, [np.frombuffer(value, dtype=storage_dtype(element))
                                                       .reshape(32, 32)], repeats=1)
                assert (host.tobytes() == total) is agrees  # A wrong boundary value changes the result.
        record = link(source, root / "linked", design=design, design_path=SPEC, selection=selection,
                      context=source.with_name("context.json"))
        cases[case.index] = dict(root=root, record=record, arguments=arguments, live=live, expected=expected,
                                 captured=captured, selection=selection, source=source)
    return design, cases


@pytest.mark.parametrize("case", [0, 1])
def test_cumsum_graph_is_exact_and_fails_wrong_results(deployed, case):
    from atlas_mlir.exactness.penguin_model import verify_runner
    from atlas_mlir.image_graph import native_host_binder
    from merlin.runtime.device_image import image_binder, link_image_calls, load_image
    from tools.check_penguin_image import check

    design, cases = deployed
    row = cases[case]
    root, record, out = row["root"], row["record"], row["root"] / "linked"
    assert [g["indices"] for g in record["groups"]] == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
    assert len(record["images"]) == 2 and record["hosts"] == ["__merlin_host_0"]
    host = record["host_regions"]["__merlin_host_0"]
    assert host["target_triple"] == "riscv64-unknown-elf"
    assert (out / host["rv64_object"]).read_bytes()[:4] == b"\x7fELF" and host["native_sha256"] != host["rv64_sha256"]
    module = ir.parse((out / "linked.mlir").read_text())
    calls = [op for op in ir.entry_function(module).body.block.ops if isinstance(op, CallOp)]
    assert [c.callee.root_reference.data for c in calls] == ["atlas_image_0", "__merlin_host_0", "atlas_image_1"]
    declarations = {op.sym_name.data: op for op in module.ops if isinstance(op, FuncOp) and not op.body.blocks}

    runner = Path(os.environ["MERLIN_PENGUIN_PERFMODEL"])
    runner_digest = verify_runner(runner)
    images = {s: load_image(out / f"{s}/compiled/compile.json", design) for s in ("atlas_image_0", "atlas_image_1")}
    digests = [sha256(images[s].code).hexdigest() for s in ("atlas_image_0", "atlas_image_1")]
    seen = []
    bind_native = native_host_binder(out, record)

    def bind_host(symbol, signature):
        run = bind_native(symbol, signature)
        return lambda arguments, context=None: seen.append(arguments[0]) or run(arguments, context)

    invoke = link_image_calls(out / "linked.mlir", design=design, bind=image_binder(ROOT, design=design, penguin=runner),
                              bind_host=bind_host)

    def execute(name, arguments, reference):
        timings = []
        actual, = invoke(list(arguments), timings.append)
        assert [t["image_sha256"] for t in timings] == digests
        for timing in timings:
            assert timing["halt"] == "ecall" and timing["numerics"] == "rtl"
            assert timing["executable_sha256"] == runner_digest
        outcome = {"launches": timings, "dma_bytes": sum(d["bytes"] for t in timings for d in t["dma"]),
                   "golden_sha256": [sha256(reference).hexdigest()], "output_sha256": [sha256(actual).hexdigest()]}
        (root / f"{name}.json").write_text(json.dumps(outcome, indent=2))
        return actual

    entry = list(ir.entry_function(module).body.block.args)
    assert calls[0].arguments[0] is entry[row["live"]] and calls[2].arguments[0] is calls[1].results[0]
    assert all(v in entry for c in (calls[0], calls[2]) for v in c.arguments[1:])

    def grade(name, x, relu, total, final, *, interlocked=True):
        """Grade each image call with the whole-frame grader on independently replayed boundary values."""
        results = []
        for call, first, golden in ((calls[0], x, relu), (calls[2], total, final)):
            symbol = call.callee.root_reference.data
            arguments = [first, *(row["arguments"][entry.index(v)] for v in call.arguments[1:])]
            result = check(images[symbol], arguments, (golden,), root / name / symbol, runner=runner,
                           runner_sha256=runner_digest, interlocked=interlocked, design=design,
                           signature=declarations[symbol].function_type)
            assert result["completed"] and result["model"]["numerics"] == "rtl" and result["model"]["cycles"] > 0
            assert result["passed"] == result["memory_exact"]
            results.append(result)
        return results

    arguments, expected, live = row["arguments"], row["expected"], row["live"]
    fixture, flip = row["captured"]["fixture"], row["captured"]["flipped"]
    assert execute("invoke", arguments, expected) == expected
    assert seen.pop() == fixture[0]
    exact = grade("exact", arguments[live], *fixture)
    assert all(r["passed"] for r in exact)
    assert all(r["passed"] for r in grade("strict", arguments[live], *fixture, interlocked=False))

    changed = (*arguments[:live], flipped(arguments[live]), *arguments[live + 1:])
    negative = execute("invoke-flip", changed, flip[2])
    assert negative == flip[2] and negative != expected
    assert seen.pop() == flip[0]
    assert all(a != b for a, b in zip(flip, fixture, strict=True))
    replayed = grade("replay", changed[live], *flip)
    mismatch = grade("mismatch", changed[live], fixture[0], flip[1], fixture[2])
    assert all(r["passed"] for r in replayed) and not any(r["passed"] for r in mismatch)
    assert [r["actual_memory_sha256"] for r in mismatch] == [r["expected_memory_sha256"] for r in replayed]

    wrong = bytes([expected[0] ^ 1]) + expected[1:]
    corrupt = grade("corrupt", arguments[live], *fixture[:2], wrong)
    assert corrupt[0]["passed"] and not corrupt[1]["passed"]
    assert corrupt[1]["actual_memory_sha256"] == exact[1]["expected_memory_sha256"]


@pytest.mark.parametrize("half", [False, True])
def test_deploy_refuses_a_launch_that_reads_a_place_which_nothing_wrote(cumsum, tmp_path, monkeypatch, half):
    from atlas_mlir.deploy import Refusal, deploy

    check = PlacedStages._check_placed

    def unwritten(self, context, gate):
        (value, port), *others = self.launches[0].inputs
        written = [(value, dict(port, bytes=port["bytes"] // 2))] if half else []
        self.launches[0] = replace(self.launches[0], inputs=(*written, *others))
        return check(self, context, gate)

    monkeypatch.setattr(PlacedStages, "_check_placed", unwritten)
    with pytest.raises(Refusal, match="reads a place that neither the host nor an earlier image wrote"):
        deploy(cumsum.root, out=tmp_path / "deployment")


def test_deploy_packages_linked_images_and_host(cumsum, tmp_path, monkeypatch):
    from atlas_mlir.deploy import deploy, digest, Refusal, verify_placed_kit

    loaded, load = [], torch.export.load
    monkeypatch.setattr(torch.export, "load", lambda path, **options: loaded.append(Path(path).name) or load(path, **options))
    with _limit(300):
        out = deploy(cumsum.root, out=tmp_path / "deployment")
    monkeypatch.undo()
    assert loaded.count("deployed.pt2") == 2  # The capture reads its file back, and all checks after it share one read.
    # A copy keeps the time of its source, so the second fixture took the seal of the first.
    seals = [root / "capture/goldens/seal.json" for root in (out, out / "fixtures/1")]
    assert seals[0].stat().st_mtime_ns == seals[1].stat().st_mtime_ns
    taken = {name: digest(out / name / "build.json") for name in ("lowered", "compiled")}
    for fixture, root in enumerate((out, out / "fixtures/1")):
        status = json.loads((root / "deploy-status.json").read_text())
        assert status["status"] == "PACKAGED" and status["provider"] == "placed"
        assert status.get("shared_build") == ({"fixture": 0, **taken} if fixture else None)
        kit = root / "kit"
        record = json.loads((kit / "qualification/check.json").read_text())
        placed = record["placed"]
        graph = kit / "application/image-graph.json"
        assert digest(graph) == status["placed_compile_sha256"] == placed["compile_sha256"]
        assert placed["fixture"] == fixture and placed["launch_ceiling"] == 2
        assert placed["host_ops"] == [CUMSUM]
        assert len(placed["sites_on_atlas"]) == 6 and len(json.loads(graph.read_text())["hosts"]) == 1
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
        assert record["byte_flip"]["changed_byte_count"] == 1
        for label in ("positive", "negative"):
            assert record[label]["launch_count"] == len(placed["checks"][label]) == 2
        assert list(placed["checks"]) == ["positive", "strict", "corrupt", "negative", "mismatch"]
        for label, frames in placed["checks"].items():
            assert frames == [digest(root / "placed" / label / str(i) / "verification.json") for i in range(2)]
        verify_placed_kit(kit, status)
        program = kit / "application/tiles/1/program.bin"
        words = program.read_bytes()
        program.write_bytes(words[:-4])
        with pytest.raises(Refusal, match="launch differs from its images"):
            verify_placed_kit(kit, status)
        program.write_bytes(words)
        second = kit / "application/tiles/1/0/compile.json"
        second.write_bytes(second.read_bytes() + b" ")
        with pytest.raises(Refusal, match="image changed"):
            verify_placed_kit(kit, status)
        second.write_bytes(second.read_bytes()[:-1])
        # The record names the inputs that Atlas reads in place, here the host's result, with the bytes from row to row.
        differs = "launch differs from its images"
        for steps, message in ([[]], differs), ([[[0, 128]]], differs), (None, "image changed"):
            changed = json.loads(json.dumps(record))
            assert changed["placed"]["launches"][1].pop("in_place") == [[[0, 64]]]
            if steps:
                changed["placed"]["launches"][1]["in_place"] = steps
            check = kit / "qualification/check.json"
            check.write_text(json.dumps(changed))
            with pytest.raises(Refusal, match=message):
                verify_placed_kit(kit, dict(status, placed_check_sha256=digest(check)))


@pytest.mark.parametrize("spare", [0, 1])
def test_a_launch_needs_fewer_cycles_than_the_limit(cumsum, tmp_path, monkeypatch, spare):
    from atlas_mlir.deploy import deploy, Refusal
    from atlas_mlir.exactness import penguin_model

    limit = penguin_model.IMAGE_MAX_CYCLES
    run_at = penguin_model.run_at

    def slow(*args, **kwargs):
        run, memory = run_at(*args, **kwargs)
        return replace(run, cycles=limit - spare), memory

    monkeypatch.setattr(penguin_model, "run_at", slow)
    # One cycle below the bound passes this check, and then differs from the cycles of the application.
    reason = ("launch took other cycles than in the application" if spare else
              rf"launch of \w+ ran for {limit} cycles, and a launch may take fewer than {limit}")
    with pytest.raises(Refusal, match=reason):
        deploy(cumsum.root, out=tmp_path / "deployment")


def test_deploy_refuses_a_launch_that_reads_a_bit_of_vmem_which_nothing_wrote(cumsum, tmp_path, monkeypatch):
    """The bit is 0 where each image runs alone and in the application's launches, so only the joined launch shows it."""
    from atlas_mlir.deploy import deploy, Refusal
    from atlas_mlir.exactness import penguin_model

    run_at = penguin_model.run_at

    def unwritten(*args, vmem_fill=penguin_model.VMEM_FILL, **kwargs):
        run, memory = run_at(*args, vmem_fill=vmem_fill, **kwargs)
        return run, bytes([memory[0] ^ vmem_fill & 2]) + memory[1:]

    assert not penguin_model.VMEM_FILL & 2
    monkeypatch.setattr(penguin_model, "run_at", unwritten)
    with pytest.raises(Refusal, match="launch differs from its images run alone"):
        deploy(cumsum.root, out=tmp_path / "deployment")


@pytest.mark.parametrize("fault", ("layout", "reads", "writes"))
def test_deploy_refuses_a_copy_that_only_the_board_would_get_wrong(cumsum, tmp_path, monkeypatch, fault):
    """The layout is wrong with direct access alone, or the host copies the operands or the results while the device runs."""
    from atlas_mlir.deploy import deploy, Refusal
    from atlas_mlir_native import authored_application

    layout, write = "  size_t half = rows * bytes, row = whole", authored_application._placed_source
    wait = "  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);\n"

    def while_it_runs(*args, **more):
        text = write(*args, **more)
        copy, = (line for line in text.splitlines(True) if line.startswith(f"  if (move(ctx, ports, {fault}, "))
        assert text.count(wait) == 1
        return text.replace(copy, "").replace(wait, copy + wait)

    if fault == "layout":
        assert authored_application._TRANSFER.count(layout) == 1
        monkeypatch.setattr(authored_application, "_TRANSFER",
                            authored_application._TRANSFER.replace(layout, "  whole |= direct;\n" + layout))
    else:
        monkeypatch.setattr(authored_application, "_placed_source", while_it_runs)
    with pytest.raises(Refusal, match="bound model execution refused" + (" by a memory fault" if fault != "layout" else "; see")):
        deploy(cumsum.root, out=tmp_path / "deployment")
    log = (tmp_path / "deployment/exact.log").read_text()
    assert fault != "layout" or "positive execution differs from frozen expected output" in log


class _Sum(torch.nn.Module):
    """The rows of y stand 80 bytes apart, so Atlas cannot read them in place and the host copies them."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 32, bias=False)

    def forward(self, x, y):
        return self.linear(x) + y[:, :32]


@pytest.mark.parametrize("skip", (False, True))
def test_deploy_refuses_a_host_that_leaves_out_an_operand_of_zeros(tmp_path, monkeypatch, skip):
    """The zeros of the checked inputs would hide it, since the loader clears the ports."""
    from atlas_mlir.deploy import Refusal
    from atlas_mlir_native import authored_application

    copy = "    if (transfer(ctx, ports[operand->port].address,"
    assert authored_application._MOVE.count(copy) == 1
    if skip:
        monkeypatch.setattr(authored_application, "_MOVE", authored_application._MOVE.replace(copy, """
    const uint8_t *tile = (const uint8_t *)tiles[operand->tile] + operand->first;
    if (write && !tile[0] && !memcmp(tile, tile + 1, unit * operand->used - 1)) continue;
""" + copy))
    cases = [(torch.randn(32, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)),
              torch.zeros(32, 40, dtype=torch.bfloat16)) for seed in (41, 42)]
    if not skip:
        _deploy_first(tmp_path, module=_Sum, cases=cases)
        return
    with pytest.raises(Refusal, match="bound model execution refused"):
        _deploy_first(tmp_path, module=_Sum, cases=cases)
    assert "positive execution differs from frozen expected output" in (tmp_path / "deployment/exact.log").read_text()


class _Again(torch.nn.Module):
    """Both launches give the same tile if only the last row of the input is not zero, since the sum then changes nothing.

    The output never uses the result of the first launch.
    """

    def __init__(self):
        super().__init__()
        self.linear, self.second = (torch.nn.Linear(32, 32, bias=False) for _ in range(2))
        self.second.weight.data = self.linear.weight.data.clone()

    def forward(self, x):
        return self.second(torch.cumsum(torch.cat((x, self.linear(x))), -2)[:32])


@pytest.mark.parametrize("fault", (None, "unused", "early", "late", "unwaited"))
def test_deploy_refuses_a_copy_while_a_launch_runs_even_if_its_bytes_are_right(tmp_path, monkeypatch, fault):
    """A result copied before its wait, which no output uses or which equals the last one, or an equal operand after its start."""
    from atlas_mlir.deploy import Refusal
    from atlas_mlir_native import authored_application

    write, launches = authored_application._placed_source, []
    wait = "  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);\n"

    def last(*args, **more):
        text = write(*args, **more)
        launches.append(args[1])
        ports = "reads" if fault == "late" else "writes"
        copy, = (line for line in text.splitlines(True) if line.startswith(f"  if (move(ctx, ports, {ports}, "))
        assert text.count(wait) == 1
        if not fault or len(launches) != (1 if fault == "unused" else 2):
            return text
        return text.replace(wait, "") if fault == "unwaited" else text.replace(copy, "").replace(wait, copy + wait)

    monkeypatch.setattr(authored_application, "_placed_source", last)
    cases = [(torch.zeros(32, 32, dtype=torch.bfloat16),) for _ in range(2)]
    for seed, (x,) in enumerate(cases):
        x[31] = torch.randn(32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed))
    if fault:
        with pytest.raises(Refusal, match="bound model execution refused by a memory fault"):
            _deploy_first(tmp_path, module=_Again, cases=cases)
        assert "RUN negative" not in (tmp_path / "deployment/exact.log").read_text()
    else:
        _deploy_first(tmp_path, module=_Again, cases=cases)
    first, second = (launch.outputs for launch in launches)
    assert [port["address"] for _, port in first] == [port["address"] for _, port in second]


class _Planes(torch.nn.Module):
    """Each column of the product is a row of the output."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 64, bias=False)

    def forward(self, x):
        return self.linear(x).transpose(-1, -2)


@pytest.mark.parametrize("module, name", [(lambda: _Apart(False), "_join_source"), (_Planes, "_turn_source")])
def test_deploy_refuses_an_output_that_reads_the_port_of_another_tile(tmp_path, monkeypatch, module, name):
    from atlas_mlir.deploy import Refusal
    from atlas_mlir_native import authored_application

    source, seen = getattr(authored_application, name), []

    def exchanged(tiles, *parts):
        ports = [port for port, _ in tiles]
        seen.append(ports)
        return source([(port, tile) for port, (_, tile) in zip(ports[::-1], tiles, strict=True)], *parts)

    monkeypatch.setattr(authored_application, name, exchanged)
    with pytest.raises(Refusal, match="bound model execution refused"):
        _deploy_first(tmp_path, module=module, shapes=[(32, 32)])
    assert "positive execution differs from frozen expected output" in (tmp_path / "deployment/exact.log").read_text()
    assert len(seen[0]) == 2 and any(seen[0])


def test_deployed_host_rounds_an_fp32_operand_that_bf16_cannot_hold(tmp_path):
    from atlas_mlir.deploy import deploy
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from test_frozen_units import _export, _Fp32Head

    source = _export(tmp_path / "source", module=_Fp32Head, shapes=[(1, 5, 40)], dtype=torch.float32)
    bias = torch.export.load(source.graph_path).state_dict["bias"]
    words = bias.contiguous().view(torch.int32)
    # Some words round up, so a host that truncates them fails the comparison below.
    assert (bias.bfloat16().view(torch.int16) != words >> 16).any() and (words & 0xffff).any()
    make_bundle_manifest(source.root)
    out = deploy(source.root, out=tmp_path / "deployment")
    for root in (out, out / "fixtures/1"):
        record = json.loads((root / "kit/qualification/check.json").read_text())
        assert "add" in record["placed"]["sites_on_atlas"]
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"


class _GatedSteps(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(80, 50)

    def forward(self, x, steps):
        angles = steps[:, None] * torch.exp(torch.arange(40) * -0.2)[None]
        return self.linear(torch.cat([angles.sin(), angles.cos()], -1).to(torch.bfloat16)) * x


def test_a_run_takes_step_99_and_refuses_step_100(tmp_path):
    from atlas_mlir.deploy import Refusal, deploy
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from test_frozen_units import _export

    source = _export(tmp_path / "source", module=_GatedSteps, cases=[
        (torch.full((3, 50), 1.5, dtype=torch.bfloat16), torch.tensor([99, 1, last])) for last in (0, 100)])
    make_bundle_manifest(source.root)
    with pytest.raises(Refusal, match="bound model execution refused"):
        deploy(source.root, out=tmp_path / "deployment")
    assert "positive: generated application failed: bind=0, run=-4" in (
        tmp_path / "deployment/fixtures/1/exact.log").read_text()
    record = json.loads((tmp_path / "deployment/kit/qualification/check.json").read_text())
    assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"


class _LargeLimits(torch.nn.Module):
    """FP32 limits that xDSL prints as hex words."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 32)

    def forward(self, x):
        limits = torch.arange(1234567., 1234599., dtype=torch.float32)
        return (torch.minimum(x.float() * 3, limits) * .5).to(x.dtype) + self.linear(x)


def test_large_fp32_constants_keep_their_words(tmp_path):
    from atlas_mlir.deploy import deploy
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from test_frozen_units import _export

    # Only the second fixture reaches the limits, so only its saved outputs show a wrong one.
    cases = [(torch.randn(32, 32, generator=torch.Generator().manual_seed(41)).bfloat16(),),
             (torch.full((32, 32), 1e6, dtype=torch.bfloat16),)]
    source = _export(tmp_path / "source", module=_LargeLimits, cases=cases)
    make_bundle_manifest(source.root)
    out = deploy(source.root, out=tmp_path / "deployment")
    for root in (out, out / "fixtures/1"):
        record = json.loads((root / "kit/qualification/check.json").read_text())
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"


class _Buffers(torch.nn.Module):
    """Two buffers of one shape, each filled slice by slice."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 40, bias=False)

    def forward(self, x):
        x = self.linear(x)
        for _ in range(2):
            whole = torch.empty_like(x)
            whole[..., :8] = x[..., 32:]
            whole[..., 8:] = x[..., :32]
            x = x + whole
        return x


def test_buffers_of_one_shape_are_one_constant(tmp_path):
    from atlas_mlir.deploy import deploy
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from test_frozen_units import _export

    source = _export(tmp_path / "source", module=_Buffers, shapes=[(1, 5, 40)])
    make_bundle_manifest(source.root)
    out = deploy(source.root, out=tmp_path / "deployment")
    for root in (out, out / "fixtures/1"):
        record = json.loads((root / "kit/qualification/check.json").read_text())
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"


class _Turned(torch.nn.Module):
    """The host turns the columns of one product, and Atlas multiplies them again."""

    def __init__(self):
        super().__init__()
        self.linear, self.second = (torch.nn.Linear(40, 40, bias=False) for _ in range(2))

    def forward(self, x):
        x = self.linear(x)
        return self.second(torch.cat((x[..., 32:], x[..., :32]), -1))


@pytest.mark.parametrize("short", (0, 1))
def test_the_host_reads_the_rows_of_a_result_that_a_later_step_needs(tmp_path, monkeypatch, short):
    from atlas_mlir.deploy import Refusal, deploy
    from atlas_mlir_native import authored_application
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from test_frozen_units import _export

    write, left = authored_application._placed_source, []

    def shorter(entry, launch, rows, cleared, unread, *sources, **more):
        left.append(unread)
        return write(entry, launch, rows, cleared, [n + 64 * short for n in unread], *sources, **more)

    monkeypatch.setattr(authored_application, "_placed_source", shorter)
    source = _export(tmp_path / "source", module=_Turned, shapes=[(1, 5, 40)])
    make_bundle_manifest(source.root)
    if short:
        with pytest.raises(Refusal, match="bound model execution refused"):
            deploy(source.root, out=tmp_path / "deployment")
        assert "differs from frozen expected output" in (tmp_path / "deployment/exact.log").read_text()
    else:
        out = deploy(source.root, out=tmp_path / "deployment")
        record = json.loads((out / "kit/qualification/check.json").read_text())
        assert "-DATLAS_FILL_UNREAD" in record["build"]["command"]
    # Each tile has 5 rows of the model and 27 rows of padding, and the host region and the output read only the first.
    assert left == [[27 * 64] * 2] * 2


class _TurnedAndRead(_Turned):
    """A later launch reads the product that the host turns."""

    def __init__(self):
        super().__init__()
        self.third = torch.nn.Linear(40, 40, bias=False)

    def forward(self, x):
        x = self.linear(x)
        return self.second(torch.cat((x[..., 32:], x[..., :32]), -1)) + self.third(x)


@pytest.mark.parametrize("hidden", (False, True))
def test_the_host_reads_its_rows_of_a_result_that_a_later_launch_reads_in_place(tmp_path, monkeypatch, apart, hidden):
    from atlas_mlir.deploy import Refusal, deploy
    from atlas_mlir_native import authored_application, launch_link
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from test_frozen_units import _export

    count, both = authored_application._result_rows, []

    def rows(value, *args):
        used, table = count(value, *args), args[-1]
        if any(table.get((use.operation, use.index), (0, None))[1] == launch_link.RELAYED for use in value.uses):
            both.append(used)
            return 0 if hidden else used
        return used

    monkeypatch.setattr(authored_application, "_result_rows", rows)
    source = _export(tmp_path / "source", module=_TurnedAndRead, shapes=[(1, 5, 40)])
    make_bundle_manifest(source.root)
    if hidden:
        with pytest.raises(Refusal, match="bound model execution refused"):
            deploy(source.root, out=tmp_path / "deployment")
        assert "differs from frozen expected output" in (tmp_path / "deployment/exact.log").read_text()
    else:
        out = deploy(source.root, out=tmp_path / "deployment")
        for root in (out, out / "fixtures/1"):
            record = json.loads((root / "kit/qualification/check.json").read_text())
            assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
    assert both and set(both) == {5}


class _Products(torch.nn.Module):
    """A host region cuts the two inputs into the tiles of the products."""

    def __init__(self, width):
        super().__init__()
        self.linear, self.second = (torch.nn.Linear(width, 32, bias=False) for _ in range(2))

    def forward(self, x, y):
        return self.linear(x) + self.second(y)


@pytest.mark.parametrize("width", (64, 72))
def test_a_launch_reads_the_tiles_of_a_host_region_from_the_inputs(tmp_path, monkeypatch, width):
    from atlas_mlir.deploy import deploy
    from atlas_mlir_native import authored_application
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from test_frozen_units import _export

    write, read = authored_application._placed_source, []

    def kept(entry, launch, rows, cleared, unread, sources, **more):
        read.extend((first, step) for pieces in sources for _, first, step, _ in pieces if step)
        return write(entry, launch, rows, cleared, unread, sources, **more)

    monkeypatch.setattr(authored_application, "_placed_source", kept)
    source = _export(tmp_path / "source", module=lambda: _Products(width), shapes=[(1, 5, width)] * 2)
    make_bundle_manifest(source.root)
    out = deploy(source.root, out=tmp_path / "deployment")
    # The last 8 columns of 72 are no whole rows of a tile, so the region still makes their tiles, and else it has no work.
    assert sorted(set(read)) == [(0, 2 * width), (64, 2 * width)]
    driver = (out / "kit/application/handoff/capsule_combined.c").read_text()
    assert ("atlas_phase_0(" in driver) == (width == 72)


class _Joined(torch.nn.Module):
    """A product reads 20 rows of an input and after them 24 rows that a launch made."""

    def __init__(self):
        super().__init__()
        self.linear, self.second = (torch.nn.Linear(32, 32, bias=False) for _ in range(2))

    def forward(self, x, y):
        return self.second(torch.cat((x, self.linear(y)), -2))


@pytest.mark.parametrize("fault", (None, "offset", "tensor", "count"))
def test_a_launch_reads_the_rows_of_a_joined_tile_from_both_tensors(tmp_path, monkeypatch, fault):
    """The check of the kit runs the driver with its tables, so it sees each fault in a piece whose rows the output needs."""
    from atlas_mlir.deploy import Refusal
    from atlas_mlir_native import authored_application

    write, joined = authored_application._placed_source, []

    def kept(entry, launch, rows, cleared, unread, sources, **more):
        for pieces in sources:
            if len(pieces) > 1:
                joined.append([piece[1:] for piece in pieces])
                (own, *place, count), (other, first, step, rest) = pieces
                pieces[:] = dict(offset=[pieces[0], (other, first + step, step, rest)], tensor=[pieces[0], (own, first, step, rest)],
                                 count=[pieces[0], (other, first, step, rest - 1)]).get(fault, pieces)
        return write(entry, launch, rows, cleared, unread, sources, **more)

    monkeypatch.setattr(authored_application, "_placed_source", kept)
    case = dict(module=_Joined, shapes=[(1, 20, 32), (1, 24, 32)])
    if fault:
        with pytest.raises(Refusal, match="bound model execution refused"):
            _deploy_first(tmp_path, **case)
        assert "differs from frozen expected output" in (tmp_path / "deployment/exact.log").read_text()
    else:
        out = _deploy_first(tmp_path, **case)
        record = json.loads((out / "kit/qualification/check.json").read_text())
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
        assert not list((out / "kit/application/handoff").glob("*.rv64.o"))  # The host has no region left.
    assert joined == [[(0, 64, 20), (0, 64, 12)]]


class _Apart(torch.nn.Module):
    """The output reads one tile of the first launch, and the host needs the other one between the two launches."""

    def __init__(self, again):
        super().__init__()
        self.linear, self.second, self.third = (torch.nn.Linear(32, 32, bias=False) for _ in range(3))
        self.fourth = torch.nn.Linear(32, 32, bias=False) if again else None

    def forward(self, x):
        kept, last = self.third(x), self.second(torch.cumsum(self.linear(x), -2))
        return torch.cat((kept, last + self.fourth(kept) if self.fourth else last), -2)[None]


@pytest.mark.parametrize("again", (False, True))
def test_the_output_is_joined_from_the_ports_of_both_launches(tmp_path, monkeypatch, again):
    """AGAIN lets the last launch also read the tile of the first one, so the host copies that tile."""
    from atlas_mlir.deploy import deploy
    from atlas_mlir_native import authored_application
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from test_frozen_units import _export

    write, launches = authored_application._placed_source, []

    def kept(entry, launch, *args, left):
        launches.append((left, *([port["address"] for _, port in ports] for ports in (launch.relayed, launch.outputs))))
        return write(entry, launch, *args, left=left)

    monkeypatch.setattr(authored_application, "_placed_source", kept)
    source = _export(tmp_path / "source", module=lambda: _Apart(again), shapes=[(32, 32)])
    make_bundle_manifest(source.root)
    out = deploy(source.root, out=tmp_path / "deployment")
    driver = (out / "kit/application/handoff/capsule_combined.c").read_text()
    parts = driver.split("atlas_joined parts[] = {{")[1].split("}};")[0].split("}, {")
    (first, _, made), (last, relayed, ports) = launches
    assert (first, last, len(made), len(relayed)) == ([] if again else [0], [0], 2, again) and set(relayed) <= set(made)
    kept, *others = [int(part.split(", ")[0]) for part in parts]
    # Only a tile that no launch reads waits in the port of the first one, and the last one writes elsewhere.
    assert others == ports and (kept == 0 if again else kept in {*made} - {*ports})
    # The kit names every port of a launch, also one that the host does not write.
    named = json.loads((out / "kit/application/deployment.json").read_text())["provider"]["reservations"]
    assert set(relayed) <= {row["address"] for row in named if row["name"].startswith("tiles/1/")}


class _Line(torch.nn.Module):
    """One row is added to all 40 rows of a product. It is an input, or the result of another launch beside a host made tile."""

    def __init__(self, made):
        super().__init__()
        self.linear, self.second, self.made = torch.nn.Linear(64, 32, bias=False), torch.nn.Linear(64, 32, bias=False), made

    def forward(self, x, y):
        return self.linear(x) + self.second(y)[:, 39:] + x[..., :1] if self.made else self.linear(x) + y[:, 39:, 32:]


@pytest.mark.parametrize("made", (False, True))
def test_a_launch_reads_a_row_that_a_host_region_repeats_where_it_stands(tmp_path, monkeypatch, made):
    from atlas_mlir.deploy import deploy
    from atlas_mlir_native import authored_application
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from test_frozen_units import _export

    write, read = authored_application._placed_source, []

    def kept(entry, launch, rows, cleared, unread, sources, **more):
        read.extend(piece for pieces in sources for piece in pieces)
        return write(entry, launch, rows, cleared, unread, sources, **more)

    monkeypatch.setattr(authored_application, "_placed_source", kept)
    source = _export(tmp_path / "source", module=lambda: _Line(made), shapes=[(1, 40, 64)] * 2)
    make_bundle_manifest(source.root)
    out = deploy(source.root, out=tmp_path / "deployment")
    # The second tile has 8 rows, and the region that repeated the row has no work left. A region makes the two tiles that
    # repeat one element of each row.
    assert [piece[1:] for piece in read if piece[2] == 0] == [(7 * 64 if made else 39 * 128 + 64, 0, rows) for rows in (32, 8)]
    assert sum(step is None for _, _, step, _ in read) >= 2 * made
    assert bool(list((out / "kit/application/handoff").glob("*.rv64.o"))) == made


class _Merged(torch.nn.Module):
    """Add one repeated row to a product in a launch, and sum it on the host, which flattens it for both."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 32, bias=False)
        self.second = torch.nn.Linear(32, 32, bias=False)

    def forward(self, x, y):
        row = y[..., 32:].expand(1, 40, 32)
        added = self.linear(x) + row
        return self.second(torch.cumsum(row, -2)) + added


def test_deploy_accepts_a_call_that_two_host_regions_share(tmp_path):
    from atlas_mlir.deploy import deploy
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from test_frozen_units import _export

    source = _export(tmp_path / "source", module=_Merged, shapes=[(1, 40, 32), (1, 1, 64)])
    make_bundle_manifest(source.root)
    out = deploy(source.root, out=tmp_path / "deployment")
    regions = json.loads((out / "kit/application/image-graph.json").read_text())["host_regions"].values()
    assert sum("cumsum" in region["sites"] for region in regions) == 2


class _Kept(torch.nn.Module):
    """A loop makes both columns of a product, and the lanes and the last sum read its tiles."""

    def __init__(self):
        super().__init__()
        self.linear, self.second = torch.nn.Linear(33 * 32, 64, bias=False), torch.nn.Linear(64, 32, bias=False)

    def forward(self, x):
        x = self.linear(x)
        return self.second(torch.nn.functional.silu(x) * x) + x[..., :32]


def _deploy_first(path, **export):
    """Deploy the first fixture of an export alone."""
    from atlas_mlir.deploy import deploy
    from atlas_mlir_native.export_loader import load_export
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from test_frozen_units import _export

    root = _export(path / "source", **export).root
    make_bundle_manifest(root)
    source = load_export(root)
    return deploy(root, out=path / "deployment", stages=PlacedStages(
        load_design(SPEC), replace(source, fixtures=source.fixtures[:1]), False))


def _launched_alone(monkeypatch):
    """Give each image a launch of its own and straight code ports for 5 tiles. Return the list that deploy fills with each
    launch and the stored ports whose tiles the output joins."""
    from atlas_mlir import image_graph
    from atlas_mlir_native import authored_application

    capacity, groups = image_graph.image_capacity, authored_application.launch_groups
    write, launches = authored_application._placed_source, []

    def kept(entry, launch, *args, left):
        launches.append((launch, left))
        return write(entry, launch, *args, left=left)

    monkeypatch.setattr(image_graph, "image_capacity", lambda *args: dict(
        capacity(*args), frame_bytes=_framed(capacity(*args), 5)["frame_bytes"]))
    monkeypatch.setattr(authored_application, "launch_groups",
                        lambda calls, images, capacity, *rest: groups(calls, images, 0, *rest))
    monkeypatch.setattr(authored_application, "_placed_source", kept)
    return launches


def test_launches_read_what_a_loop_with_line_loads_stored_until_the_last_one_is_through(tmp_path, monkeypatch):
    launches = _launched_alone(monkeypatch)
    out = _deploy_first(tmp_path, module=_Kept, shapes=[(33, 33 * 32)])
    record = json.loads((out / "kit/qualification/check.json").read_text())
    assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
    loop = json.loads((out / "kit/application/tiles/0/0/abi.json").read_text())["loop"]
    assert loop["streamed_transfer_bytes"] == 32
    (first, _), *between, (last, left) = launches
    places = lambda ports: {port["address"] for port in ports}
    waiting = places(first.stored) & places(port for _, port in last.relayed)
    assert between and waiting and not any(waiting & places(launch.stored) for launch, _ in between)
    assert left == [0, 1]  # The output joins both tiles from the ports of the last launch.


class _Shared(torch.nn.Module):
    """A loop makes six sums, the lanes read two of them at a time, and a later loop adds all six to its own."""

    def __init__(self):
        super().__init__()
        self.linear, self.second = (torch.nn.Linear(33 * 32, 64, bias=False) for _ in range(2))

    def forward(self, x, z):
        x = self.linear(x)
        return torch.nn.functional.silu(x) * (self.second(z) + x)


def test_a_loop_reads_the_range_of_an_earlier_loop_whose_tiles_the_lanes_read_too(tmp_path, monkeypatch):
    launches = _launched_alone(monkeypatch)
    out = _deploy_first(tmp_path, module=_Shared, shapes=[(65, 33 * 32)] * 2)
    record = json.loads((out / "kit/qualification/check.json").read_text())
    assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
    places = lambda ports: {port["address"] for port in ports}
    (first, _), *others = launches
    reads = [len(places(first.stored) & places(port for _, port in launch.relayed)) for launch, _ in others]
    assert [count for count in reads if count] == [2, 2, 2, 6]


class _Skips(torch.nn.Module):
    """Each product reads the row before it, so a tile waits while the next image runs."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 32, bias=False)
        self.more = torch.nn.ModuleList(torch.nn.Linear(32, 32, bias=False) for _ in range(6))

    def forward(self, x):
        before, x = x, self.linear(x)
        for layer in self.more:
            before, x = x, layer(x) * before + before
        return x * before


@pytest.mark.parametrize("early", (False, True))
def test_a_tile_in_vmem_waits_for_a_later_launch_and_a_wrong_window_is_refused(tmp_path, monkeypatch, apart, early):
    from atlas_mlir.deploy import Refusal
    from atlas_mlir.exactness import penguin_model
    from atlas_mlir_native import authored_application, launch_link

    place, run_at, check = launch_link.place_launches, penguin_model.run_at, PlacedStages._check_placed

    def placed(groups, *args):
        """If EARLY, one tile takes the place of another that the next image still reads."""
        (table, base), kept = place(groups, *args), {}
        calls = [call for group in groups for call in group]
        for number, call in enumerate(calls):
            for i, value in enumerate(call.results, len(call.arguments)):
                if table[call, i][1] == launch_link.KEPT:  # By the images that store it and that read it last.
                    ports = [(call, i), *((use.operation, use.index) for use in value.uses)]
                    kept[number, max(calls.index(user) for user, _ in ports)] = ports
        at = {tile: table[ports[0]][0] for tile, ports in kept.items()}
        assert any(at[one] == at[two] and one[1] < two[0] for one in kept for two in kept)
        users = lambda tile: {call for call, _ in kept[tile]}  # The linker refuses two tiles of one image at one place.
        one, two = next((one, two) for one in kept for two in kept
                        if one[0] < two[0] == one[1] - 1 and not users(one) & users(two))
        return table | (dict.fromkeys(kept[two], (at[one], launch_link.KEPT)) if early else {}), base

    def checked(self, context, gate):
        with monkeypatch.context() as patch:  # Each launch finds banks 3 to 5 as if none had run before it.
            patch.setattr(penguin_model, "run_at", lambda *args, vmem=(), **options: run_at(*args, **options))
            with pytest.raises(Refusal, match="launch differs from its images run alone"):
                check(self, context, gate)
        shutil.rmtree(context["out"] / "placed")
        return check(self, context, gate)

    monkeypatch.setattr(authored_application, "place_launches", placed)
    monkeypatch.setattr(PlacedStages, "_check_placed", check if early else checked)
    if early:
        with pytest.raises(Refusal, match="bound model execution refused"):
            _deploy_first(tmp_path, module=_Skips, shapes=[(32, 32)])
        assert "positive execution differs from frozen expected output" in (tmp_path / "deployment/exact.log").read_text()
        return
    out = _deploy_first(tmp_path, module=_Skips, shapes=[(32, 32)])
    record = json.loads((out / "kit/qualification/check.json").read_text())
    assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"


class _Modulate(torch.nn.Module):
    """The graph and the sizes of the modulate case of the roster."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(512, 512)

    def forward(self, x, shift, scale):
        return self.linear(x) * (scale + 1) + shift


def test_a_case_of_the_roster_loads_its_tiles_line_by_line(tmp_path):
    """A build that keeps the transfers of whole tiles or blocks is right but slower, so nothing else would show it."""
    image = _deploy_first(tmp_path, module=_Modulate, shapes=[(1, 24, 512), (1, 1, 512), (1, 1, 512)]) / "kit/application/tiles/0/0"
    record, abi = (json.loads((image / name).read_text()) for name in ("compile.json", "abi.json"))
    assert "loop_fallback" not in record and (abi["loop"]["steps"], abi["loop"]["streamed_transfer_bytes"]) == (16, 32)
    assert "transfer_calls_kept" not in record and record["transfer_calls"]["calls"]


class _CutAttention(torch.nn.Module):
    """The keys and values are 12 rows from the middle of a tile, and the rows after them hold larger numbers."""

    def __init__(self):
        super().__init__()
        from transformers import LlamaConfig

        self.config = LlamaConfig(hidden_size=32, num_attention_heads=1, num_key_value_heads=1, head_dim=32)
        self.config._attn_implementation, self.num_key_value_groups = "eager", 1
        self.q_proj, self.k_proj, self.v_proj = (torch.nn.Linear(32, 32, bias=False) for _ in range(3))

    def forward(self, x):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from transformers.models.llama.modeling_llama import eager_attention_forward

        attention = ALL_ATTENTION_FUNCTIONS.get(self.config._attn_implementation, eager_attention_forward)
        states = self.q_proj(x), self.k_proj(x)[:, 3:15], self.v_proj(x)[:, 3:15]
        return attention(self, *(state[:, None] for state in states), None, scaling=32 ** -0.5)[0]


def test_a_tile_is_read_from_the_tensor_that_has_its_rows(tmp_path, monkeypatch):
    """The kit says where, the packaged words are those of its images, and a launch that reads one row lower does not start."""
    from atlas_mlir.deploy import Refusal, verify_placed_kit
    from atlas_mlir_native import authored_application

    export = dict(module=_Modulate, shapes=[(1, 32, 512), (1, 1, 512), (1, 1, 512)])
    out = _deploy_first(tmp_path / "right", **export)
    kit, status = out / "kit", json.loads((out / "deploy-status.json").read_text())
    launch, = json.loads((kit / "qualification/check.json").read_text())["placed"]["launches"]
    # The 16 tiles of the first input stand side by side in rows of 512 BF16 words.
    held = [(launch["addresses"][k][i], step) for k, taken in enumerate(launch["in_place"]) for i, step in taken if step]
    first = min(held)[0]
    assert sorted(held) == [(first + 64 * i, 1024) for i in range(16)]
    placement = json.loads((kit / "application/deployment.json").read_text())
    assert first == placement["inputs"][0]["address"]
    verify_placed_kit(kit, status)
    check = kit / "qualification/check.json"
    record, (k, i) = check.read_text(), next((k, i) for k, taken in enumerate(launch["in_place"]) for i, step in taken if step)
    others = [row for row in launch["in_place"][k] if row[0] != i]
    for changed in (*([[i, step], *others] for step in (0, -64, 1056)), others, None):
        other = json.loads(record)
        if changed is None:
            del other["placed"]["launches"][0]["in_place"]
        else:
            other["placed"]["launches"][0]["in_place"][k] = changed
        check.write_text(json.dumps(other))
        with pytest.raises(Refusal, match="placed image changed since qualification|placed launch differs from its images"):
            verify_placed_kit(kit, dict(status, placed_check_sha256=sha256(check.read_bytes()).hexdigest()))

    link = authored_application.link_launch

    def lower(calls, images, design, table, buffers=None):
        return link(calls, images, design, table, {value: at + 1024 for value, at in buffers.items()} if buffers else None)

    monkeypatch.setattr(authored_application, "link_launch", lower)
    with pytest.raises((Refusal, subprocess.CalledProcessError)):
        _deploy_first(tmp_path / "wrong", **export)
    assert "generated application failed: bind=0, run=-2" in (tmp_path / "wrong/deployment/exact.log").read_text()


class _Slices(torch.nn.Module):
    """An image that takes two slices of its input which have bytes in common."""

    def __init__(self, compute):
        super().__init__()
        self.linear, self.compute = torch.nn.Linear(32, 32), compute

    def forward(self, x):
        return self.compute(self.linear, x)


@pytest.mark.parametrize("shape,compute,places", [
    ((1, 32, 64), lambda linear, x: linear(x[..., :32] * x[..., 16:48]), {(0, 128), (32, 128)}),
    ((1, 64, 32), lambda linear, x: linear(x[:, :32] * x[:, ::2]), {(0, 64), (0, 128)}),
    # The first tile comes in halves and the second one in whole rows.
    ((1, 48, 32), lambda linear, x: torch.relu(linear(x[:, :32]) + x[:, 16:]), {(0, 64), (16 * 64, 64)}),
], ids=["half a row on", "every second row", "two layouts"])
def test_two_tiles_in_place_can_have_rows_in_common(tmp_path, shape, compute, places):
    out = _deploy_first(tmp_path, module=partial(_Slices, compute), shapes=[shape])
    launch, *_ = json.loads((out / "kit/qualification/check.json").read_text())["placed"]["launches"]
    entry = json.loads((out / "kit/application/deployment.json").read_text())["inputs"][0]["address"]
    assert {(launch["addresses"][k][i] - entry, step) for k, taken in enumerate(launch["in_place"]) for i, step in taken} == places


@pytest.mark.parametrize("wrong, message", [(256, "would read past the end of x"), (64, None)], ids=["past the end", "other rows"])
def test_a_wrong_distance_of_the_rows_is_refused(tmp_path, monkeypatch, wrong, message):
    """The program and the host take the same distance, so only the size of the tensor and the outputs can show it."""
    from atlas_mlir.deploy import Refusal
    from atlas_mlir_native import authored_application

    standing = authored_application._standing
    monkeypatch.setattr(authored_application, "_standing", lambda *args: {
        i: wrong if step == 128 else step for i, step in standing(*args).items()})
    with pytest.raises((Refusal, ValueError, subprocess.CalledProcessError), match=message):
        _deploy_first(tmp_path, module=partial(_Slices, lambda linear, x: linear(x[:, :32] * x[:, ::2])), shapes=[(1, 64, 32)])


@pytest.mark.parametrize("written", [None, "between", "while it runs"])
def test_deploy_refuses_a_write_to_rows_that_a_launch_reads_in_place(tmp_path, monkeypatch, written):
    """Two launches read the first tile of the input where it stands, so nothing may write there until the second one is through.

    A byte written between them changes the outputs. The same byte written again while the first one runs changes nothing.
    """
    from atlas_mlir.deploy import Refusal
    from atlas_mlir_native import authored_application

    launches = _launched_alone(monkeypatch)
    write = authored_application._placed_source

    def planted(*args, **more):
        text, first = write(*args, **more), not launches[1:]
        done, wait = "  if (status) return status;\n", "  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);\n"
        assert text.count(done) == text.count(wait) == 1
        store = "  ((volatile uint8_t *)(uintptr_t)inputs[0])[1] ^= {};\n".format
        if not written or not first:
            return text
        return text.replace(done, done + store("0x80")) if written == "between" else text.replace(wait, store(0) + wait)

    monkeypatch.setattr(authored_application, "_placed_source", planted)

    def compute(linear, x):
        first, *others = x.split(32, dim=-1)
        return prod([*others, first], start=linear(first))

    export = dict(module=partial(_Slices, compute), shapes=[(1, 32, 256)])
    if written:
        with pytest.raises((Refusal, subprocess.CalledProcessError), match="memory fault" if written == "while it runs" else None):
            _deploy_first(tmp_path, **export)
    else:
        record = json.loads((_deploy_first(tmp_path, **export) / "kit/qualification/check.json").read_text())
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
    readers = [launch for launch, _ in launches if any(
        port.get("reserved") and port["address"] == min(p["address"] for _, p in launches[0][0].inputs) for _, port in launch.inputs)]
    assert len(readers) > 1 and readers[0] is launches[0][0]


def test_deploy_returns_an_input_that_a_launch_reads_in_place(tmp_path, monkeypatch):
    launches = _launched_alone(monkeypatch)
    out = _deploy_first(tmp_path, module=partial(_Slices, lambda linear, x: (x, linear(x))), shapes=[(32, 32)])
    record = json.loads((out / "kit/qualification/check.json").read_text())
    assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
    assert [port.get("step") for launch, _ in launches for _, port in launch.inputs] == [64]


def test_an_image_that_would_not_fit_with_its_tiles_in_place_keeps_its_ports(tmp_path, monkeypatch):
    from atlas_mlir_native import authored_application

    prepare, asked = authored_application.in_place, []

    def long(image, steps, design):
        asked.append(steps)
        return replace(ready := prepare(image, steps, design), code=ready.code + bytes(1 << 17))

    monkeypatch.setattr(authored_application, "in_place", long)
    out = _deploy_first(tmp_path, module=partial(_Slices, lambda linear, x: linear(x[:, :32] * x[:, ::2])), shapes=[(1, 64, 32)])
    launches = json.loads((out / "kit/qualification/check.json").read_text())["placed"]["launches"]
    assert asked and not any(taken for launch in launches for taken in launch["in_place"])


class _Cut(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear, self.attn = torch.nn.Linear(32, 32, bias=False), _CutAttention()

    def forward(self, x):
        return self.attn(self.linear(x))


@pytest.mark.parametrize("clear", (True, False))
def test_a_launch_clears_the_rows_after_a_cut_tile_since_an_exponent_reads_them(tmp_path, monkeypatch, clear):
    from atlas_mlir.deploy import Refusal
    from atlas_mlir_native import authored_application

    write, cut = authored_application._placed_source, []

    def kept(entry, launch, rows, cleared, unread, sources, **more):
        cut.extend(piece for pieces in sources for _, *piece in pieces if piece[:2] == [3 * 64, 64])
        if not clear:  # The launch then takes 32 rows from where the tile starts, and no zeros.
            sources = [[(*place, step, step and rows) for *place, step, _ in pieces] for pieces in sources]
        return write(entry, launch, rows, cleared, unread, sources, **more)

    monkeypatch.setattr(authored_application, "_placed_source", kept)
    cases = [(torch.randn(1, 32, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)),)
             for seed in (41, 42)]
    for x, in cases:
        x[:, 15:] *= 16
    if clear:
        out = _deploy_first(tmp_path, module=_Cut, cases=cases)
        record = json.loads((out / "kit/qualification/check.json").read_text())
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
    else:
        with pytest.raises(Refusal, match="bound model execution refused"):
            _deploy_first(tmp_path, module=_Cut, cases=cases)
        assert "differs from frozen expected output" in (tmp_path / "deployment/exact.log").read_text()
    # One launch takes the exponents of the keys and of the values and packs them, so it reads the 12 rows of each once,
    # where the first launch left them.
    assert cut == [[3 * 64, 64, 12]] * 2


@pytest.mark.parametrize("fault", (None, "swapped", "stale"))
def test_the_loader_puts_the_constants_of_the_images_in_place(tmp_path, monkeypatch, fault):
    from atlas_mlir import deploy_placed
    from atlas_mlir.deploy import Refusal, deploy, verify_placed_kit
    from atlas_mlir_native import authored_application
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from test_frozen_units import _export

    publish, check = authored_application._publish, PlacedStages._check_placed

    def swapped(*args, arena, **kwargs):
        return publish(*args, arena=arena[4096:8192] + arena[:4096] + arena[8192:], **kwargs)

    def stale(self, context, gate):
        base, arena = self.constants
        arena = bytes([arena[0] ^ 1]) + arena[1:]
        self.constants, read = (base, arena), deploy_placed._read
        row = dict(address=base, bytes=len(arena), sha256=sha256(arena).hexdigest())
        monkeypatch.setattr(deploy_placed, "_read", lambda path: {**read(path), "resident": row})
        return check(self, context, gate)

    if fault == "swapped":
        monkeypatch.setattr(authored_application, "_publish", swapped)
    if fault == "stale":
        monkeypatch.setattr(PlacedStages, "_check_placed", stale)
    source = _export(tmp_path / "source", module=_Turned, shapes=[(1, 5, 40)])
    make_bundle_manifest(source.root)
    if fault:
        with pytest.raises(Refusal, match="bound model execution refused" if fault == "swapped" else
                           "reads another constant than the loader writes"):
            deploy(source.root, out=tmp_path / "deployment")
        return
    out = deploy(source.root, out=tmp_path / "deployment")
    for root in (out, out / "fixtures/1"):
        kit = root / "kit"
        deployment = json.loads((kit / "application/deployment.json").read_text())
        arena, window = deployment["resident"], deployment["window"]
        assert arena["address"] == window["address"] + window["bytes"] and arena["bytes"] >= 8 * 4096
        # The host has no constant of its own here, so the parameters are one empty line.
        assert deployment["parameters"]["bytes"] == 64
        assert (kit / "application/handoff/resident.bin").stat().st_size == arena["bytes"]
        record = json.loads((kit / "qualification/check.json").read_text())
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
        assert record["resident"] == {key: arena[key] for key in ("address", "bytes", "sha256")}
        assert record["positive"]["dma"]["window"]["store"] == window["bytes"]
        # Each launch ran with the memory up to its live ports, and with its constants apart from it.
        assert record["positive"]["dma"]["transfers_beyond_active_prefix"] > 0
        verify_placed_kit(kit, json.loads((root / "deploy-status.json").read_text()))


class _CutTable(torch.nn.Module):
    """Add a table that the host would cut and pad for each launch. Its two halves are equal, and so are their tiles."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(64, 32, bias=False)
        self.register_buffer("table", torch.randn(1, 21, 32, generator=torch.Generator().manual_seed(5)).repeat(1, 1, 2))

    def forward(self, x):
        return self.linear(x + self.table[:, 1:])


@pytest.mark.parametrize("fault", (None, "seen", "unseen", "published"))
def test_the_loader_puts_a_tile_that_the_host_would_make_of_constants_in_place(tmp_path, monkeypatch, fault):
    from atlas_mlir.deploy import Refusal, deploy
    from atlas_mlir_native import authored_application, launch_link
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from test_frozen_units import _export

    values, tiles = authored_application.constant_values, []

    def seen(*args):
        tiles.append(values(*args))
        if fault in ("seen", "unseen"):
            tiles[-1].view(np.uint16)[0 if fault == "seen" else 20, 0] ^= 1 << 14
        return tiles[-1]

    monkeypatch.setattr(authored_application, "constant_values", seen)
    publish = authored_application._publish

    def published(*args, arena, **kwargs):  # The sign of a zero in row 20, which no output has.
        tile = tiles[0].view(np.uint8).reshape(32, 2, 32).transpose(1, 0, 2).tobytes()
        at = arena.index(tile) + 20 * 32 + 1
        return publish(*args, arena=arena[:at] + b"\x80" + arena[at + 1:], **kwargs)

    if fault == "published":
        monkeypatch.setattr(authored_application, "_publish", published)
    if fault == "unseen":  # No output has row 20, and the host copies the tile since no image moves.
        monkeypatch.setattr(launch_link, "_constants", lambda *_: [])
    source = _export(tmp_path / "source", module=_CutTable, shapes=[(1, 20, 64)])
    make_bundle_manifest(source.root)
    if fault:
        message = {"seen": "bound model execution refused", "unseen": "host regions make other constants than the link",
                   "published": "did not load the placed constants"}[fault]
        with pytest.raises(Refusal, match=message):
            deploy(source.root, out=tmp_path / "deployment")
        return
    out = deploy(source.root, out=tmp_path / "deployment")
    first, second = tiles
    assert first.tobytes() == second.tobytes() and first[19].all() and not first[20:].any()
    for root in (out, out / "fixtures/1"):
        regions = json.loads((root / "compiled/image-graph.json").read_text())["host_regions"]
        assert [len(region["constant_results"]) for region in regions.values() if region["constant_results"]] == [2]
        kit = root / "kit"
        assert json.loads((kit / "application/deployment.json").read_text())["parameters"]["bytes"] == 64
        arena = (kit / "application/handoff/resident.bin").read_bytes()
        halves = first.view(np.uint8).reshape(32, 2, 32).transpose(1, 0, 2).tobytes()
        assert arena.count(first.tobytes()) + arena.count(halves) == 1
        record = json.loads((kit / "qualification/check.json").read_text())
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"


def test_two_query_heads_share_one_key_and_value_head(tmp_path, monkeypatch):
    """Both heads pack the same key tile with the same exponent, so lowering keeps one call of each lane for them.

    The input is token ids, so only the other fixture moves an exponent.
    """
    from atlas_mlir.deploy import Refusal, deploy
    from atlas_mlir.deploy_placed import moved_exponents
    from atlas_mlir.torchao import activate
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaAttention

    activate()
    from scripts.tile_flow.export_module import export_module

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            config = LlamaConfig(hidden_size=64, num_attention_heads=2, num_key_value_heads=1, head_dim=32)
            config._attn_implementation = "eager"
            self.table, self.attn = torch.nn.Embedding(256, 64), LlamaAttention(config, layer_idx=0)
            angle = torch.outer(torch.arange(32.), 10000. ** (-torch.arange(16.) / 16)).repeat(1, 2)[None]
            self.register_buffer("cos", angle.cos())
            self.register_buffer("sin", angle.sin())
            with torch.no_grad():
                self.table.weight[16:] *= 8  # the second fixture reads these rows, and so does a changed byte
                for linear in (self.attn.q_proj, self.attn.o_proj):
                    linear.weight[32:] *= 16  # a distinct exponent for the second panel

        def forward(self, tokens, mask):
            return self.attn(self.table(tokens), (self.cos, self.sin), mask)[0]

    tokens = torch.randperm(16, generator=torch.Generator().manual_seed(41)).repeat(2)[None]
    mask = torch.full((1, 1, 32, 32), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16).triu(1)
    samples = [(tokens, mask), (tokens + 16, mask.clone())]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        assert export_module(lambda: Attention().bfloat16(), samples, samples, algo="atlas_v1_awq_tile_static",
                             out_dir=tmp_path / "source")["ok"]
    make_bundle_manifest(tmp_path / "source")
    check = PlacedStages._check_placed

    def twice(self, context, gate):
        """First check wrong lane operands in a program that shows no host call, and then the program itself."""
        assert all(launch.kept for launch in self.launches)  # Live packs leave banks 3 to 5 to the kept tiles.
        ports, folded, invoke = self.lane_ports, self.folded, self.invoke
        self.lane_ports = {i: [(operands[::-1], *rest) for operands, *rest in rows] for i, rows in ports.items()}
        self.folded, self.invoke = set(), lambda arguments, trace: invoke(arguments, (trace[0], []))
        with pytest.raises(Refusal, match="placed lane launches differ"):
            check(self, context, gate)
        shutil.rmtree(context["out"] / "placed")
        self.lane_ports, self.folded, self.invoke = ports, folded, invoke
        return check(self, context, gate)

    monkeypatch.setattr(PlacedStages, "_check_placed", twice)
    out = deploy(tmp_path / "source", out=tmp_path / "deployment")
    lowered = (out / "lowered/forward/interface.mlir").read_text()
    # Two of the six exponent calls repeat another, and so do the packs that read them.
    assert [lowered.count(f'mapping = "{name}"') for name in ("peak_exponent", "pack_scaled")] == [4, 4]
    for root in (out, out / "fixtures/1"):
        record = json.loads((root / "kit/qualification/check.json").read_text())
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
        third = record["placed"]["scaled_input"]
        assert third["result"] == "EXACT" and third["moved"] > 0
        assert third["moved"] + len(third["unmoved"]) == third["lane_results"] == 4
        calls = json.loads((root / "capture/source.json").read_text())["occurrences"]
        assert all(calls[row["call"]]["site"] == row["site"] for row in third["unmoved"])
        names = [name for name, call in calls.items() if call["target"] == "atlas_contract.peak_exponent.default"]
        first = dict.fromkeys(names, b"7")
        with pytest.raises(Refusal, match=r"moved no exponent .* so quantize_act.* could hold a fixed one"):
            moved_exponents(first, first, calls)
        some = moved_exponents(first, {**first, names[0]: b"8"}, calls)
        assert some["moved"] == 1 and [row["call"] for row in some["unmoved"]] == names[1:]


def _fixtures(path, *cases):
    from atlas_mlir_native import export_loader

    save_file({f"case_{i}.{kind}_{j}": value.clone() for i, inputs in enumerate(cases)
               for kind, values in (("input", inputs), ("output", inputs[:1])) for j, value in enumerate(values)}, path)
    return export_loader._fixtures(export_loader._tensors(path))


@pytest.mark.parametrize("source", ("tokens", "norm"))
def test_the_third_input_moves_exponents_that_a_scale_cannot(tmp_path, source):
    """Token ids have no scale, and a norm undoes one."""
    from atlas_mlir.deploy_placed import third_inputs
    from atlas_mlir.export_intake import load_inputs

    if source == "tokens":
        first = torch.nn.Embedding(32, 64, dtype=torch.bfloat16)
        with torch.no_grad():
            first.weight[16:] *= 8
        cases = [(torch.arange(16)[None],), (torch.arange(16, 32)[None],)]
    else:
        first, rows = torch.nn.RMSNorm(64, elementwise_affine=False), torch.ones((1, 16, 64), dtype=torch.bfloat16)
        cases = [(rows,), (torch.where(torch.arange(64) == 0, 64, rows),)]

    class Quantizer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = first

        def forward(self, x):
            return torch.ops.atlas.quantize_act(self.first(x), "dynamic", "head", "ref", None, "uint8")[1]

    hw = goldens.hardware()
    engine = goldens.replay(hw, torch.export.export(Quantizer(), cases[0]).module())
    fixtures = _fixtures(tmp_path / "fixtures.safetensors", *cases)
    for i, case in enumerate(fixtures):
        exponent = engine.run(*load_inputs(case))
        assert not torch.equal(engine.run(*third_inputs(fixtures, i)), exponent)
        assert torch.equal(engine.run(*third_inputs(fixtures[i:i + 1], 0)), exponent)


def test_the_third_input_keeps_a_mask_finite(tmp_path):
    from atlas_mlir.deploy_placed import third_inputs

    scores = torch.randn((32, 32), generator=torch.Generator().manual_seed(3)).bfloat16()
    mask = torch.full((32, 32), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16).triu()  # masks all of row 0
    scaled, kept = third_inputs(_fixtures(tmp_path / "fixtures.safetensors", (scores, mask)), 0)
    assert torch.equal(scaled, scores * 4) and torch.equal(kept, mask)
    assert (scaled + kept).softmax(-1).isfinite().all()


@contextmanager
def _limit(seconds):
    """Stop a deploy whose fixtures wait for each other for ever."""
    def stop(*_):
        for child in active_children():
            child.kill()
        raise TimeoutError(f"no end after {seconds} s")

    before = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


@dataclass
class OneBrokenFixture(PlacedStages):
    broken: int = 0

    def build(self, out):
        if self.fixture == self.broken:
            raise ValueError(f"fixture {self.fixture} is broken")
        return super().build(out)


@pytest.mark.parametrize("broken", (0, 1))
def test_deploy_fails_with_either_fixture_and_keeps_both(cumsum, tmp_path, broken):
    from atlas_mlir.deploy import deploy

    out = tmp_path / "deployment"
    with _limit(300), pytest.raises(ValueError, match=f"fixture {broken} is broken"):
        deploy(cumsum.root, out=out, stages=OneBrokenFixture(load_design(SPEC), cumsum, False, broken=broken))
    first, second = (json.loads((root / "deploy-status.json").read_text()) for root in (out, out / "fixtures/1"))
    assert first["status"] == "INCOMPLETE" and first["error"] == f"fixture {broken} is broken"
    assert ("package" in first["completed"]) == (broken == 1)
    assert second["status"] == ("PACKAGED" if broken == 0 else "INCOMPLETE")
    assert second.get("error") == (None if broken == 0 else "fixture 1 is broken")


def test_a_later_fixture_takes_the_build_of_the_first_only_if_it_is_the_same(cumsum, tmp_path, monkeypatch):
    from atlas_mlir import shared_build
    from atlas_mlir.deploy import Refusal, digest
    from merlin.oot import repository

    first, admitted = tmp_path / "first", tmp_path / "admitted"
    stages = PlacedStages(load_design(SPEC), cumsum, False)
    stages.build(stages.admit(cumsum.root, first))
    later = stages.for_fixture(1)
    later.admit(cumsum.root, admitted)
    (first / "deploy-status.json").write_text("{}")  # The first fixture has ended, so nothing is worth a wait.

    def sleep(_):
        raise AssertionError("waits for a fixture that has ended")

    monkeypatch.setattr(shared_build, "time", SimpleNamespace(sleep=sleep))

    def parts(root):
        graph = json.loads((root / "compiled/image-graph.json").read_text())
        return (graph["graph_sha256"], [(image["compile_sha256"], image["input_sha256"]) for image in graph["images"]],
                {name: region["rv64_sha256"] for name, region in graph["host_regions"].items()})

    alone = tmp_path / "alone"
    shutil.copytree(admitted, alone)
    with monkeypatch.context() as patch:
        patch.setattr(shared_build, "same_inputs", lambda *_: False)
        later.build(alone)
    # A second compile gives the same program, and a fixture that nobody takes from lists nothing.
    assert parts(alone) == parts(first) and not later.shared
    assert not [*alone.glob("*/build.json"), *alone.glob("build-inputs.json")]

    def lower(*args, **kwargs):
        raise RuntimeError("lowers again")

    monkeypatch.setattr(repository.hooks, "lower", lower)

    def build(name, change=None):
        out = tmp_path / name
        shutil.copytree(admitted, out)
        if change:
            path = out / "capture/bundle/forward" / change
            data = bytearray(path.read_bytes())
            data[-1] ^= 1
            path.write_bytes(data)
        later.build(out)
        return out

    for name in ("weights.safetensors", "model.mlir"):
        with pytest.raises(RuntimeError, match="lowers again"):
            build(f"other {name}", name)
    with pytest.raises(Refusal, match="gives other values on this fixture"):
        build("other golden", "outputs.safetensors")
    for path in (first / "lowered/forward/interface.mlir", first / "compiled/atlas_image_0/compiled/program.bin"):
        saved = path.read_bytes()
        path.write_bytes(bytes([saved[0] ^ 1]) + saved[1:])
        with pytest.raises(Refusal, match=f"changed after it was published: .*{path.name}"):
            build(f"tampered {path.name}")
        path.write_bytes(saved)
    out = build("same")
    assert later.shared == {"fixture": 0, **{name: digest(first / name / "build.json")
                                             for name in ("lowered", "compiled")}}
    assert str(first) not in (out / "lowered/forward/context.json").read_text()


@pytest.mark.parametrize("fixtures, listed", [(1, []), (2, ["build_inputs", "announce", "publish", "publish"])])
def test_a_deploy_of_one_fixture_lists_no_build(tmp_path, monkeypatch, fixtures, listed):
    from atlas_mlir import image_graph, shared_build
    from merlin.oot import repository

    def lower(root, bundle, designs, out, **_):
        (out / "forward").mkdir(parents=True)
        (out / "forward/interface.mlir").touch()
        (out / "forward/context.json").write_text(json.dumps(dict(designs=dict(atlas=str(SPEC)), dispatches=[])))
        return dict(ok=True, quantization=dict(admitted=True), programs=dict(forward=dict(check=True)))

    def link(interface, out, **_):
        out.mkdir()
        (out / "image-graph.json").touch()
        (out / "linked.mlir").write_text("func.func @forward() { return }")
        return dict(groups=[], host_regions={})

    called = []
    for name in ("build_inputs", "announce", "publish"):
        monkeypatch.setattr(shared_build, name, lambda *_, name=name: called.append(name))
    monkeypatch.setattr(repository.hooks, "lower", lower)
    monkeypatch.setattr(image_graph, "link", link)
    monkeypatch.setattr(PlacedStages, "_bind", lambda *_: None)
    (tmp_path / "capture").mkdir()
    (tmp_path / "capture/source.json").write_text(json.dumps(dict(gathers=0)))
    stages = PlacedStages(None, SimpleNamespace(fixtures=[None] * fixtures), False)
    with pytest.raises(FileNotFoundError, match="bundle.json"):  # The step after the build reads the capture.
        stages.build(tmp_path)
    assert called == listed


def test_the_key_of_a_build_holds_each_file_that_lowering_reads(cumsum, tmp_path, monkeypatch):
    from atlas_mlir import shared_build, toolchain
    from merlin.compiler import target

    design, root, bundle = load_design(SPEC), tmp_path / "root", tmp_path / "bundle"
    for name in ("adapter", "tools", "runtime", "global-opt", "dialect"):
        shutil.copytree(ROOT / name, root / name)
    shutil.copy(ROOT / "merlin-oot.json", root)
    program = PlacedStages(design, cumsum, False).admit(cumsum.root, tmp_path / "out") / "capture/bundle"
    shutil.copytree(program, bundle)
    monkeypatch.setattr(toolchain, "data_root", lambda: root)
    families = shutil.copytree(Path(target.__file__).resolve().parent, tmp_path / "families")
    monkeypatch.setattr(target, "__file__", str(families / "__init__.py"))

    def key(jtag=False, design=design):
        return shared_build.build_inputs(bundle, design, jtag)

    same = key()
    assert key() == same and key(jtag=True) != same and key(design=SimpleNamespace(sha256="other")) != same
    policy = ("global-opt/pipeline.json", "global-opt/fusion/policy.json", "global-opt/quantization/schemes.json",
              "global-opt/heuristics/knobs.json", "dialect/transforms/pipeline.json", "merlin-oot.json")
    for path in (families / "__init__.py", *(root / name for name in policy),
                 *(bundle / name for name in ("recipe.json", "forward/model.mlir"))):
        text = path.read_bytes()
        path.write_bytes(text + b" ")
        assert key() != same, path
        path.write_bytes(text)
    manifest = bundle / "bundle.json"
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), other=1)))
    assert key() != same


def _rewrite(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1
    path.write_text(text.replace(old, new))


def _misordered(out, row, design):
    # Both images have the same type, so each binding alone is accepted.
    text = (out / "linked.mlir").read_text().replace("func.call @atlas_image_0(", "func.call @SWAP(")
    text = text.replace("func.call @atlas_image_1(", "func.call @atlas_image_0(").replace("@SWAP(", "@atlas_image_1(")
    ir.parse(text).verify()
    (out / "linked.mlir").write_text(text)


def _stale(out, row, design):
    # The image was rebuilt after the link recorded its receipt digest.
    receipt = out / "atlas_image_1/compiled/compile.json"
    receipt.write_text(receipt.read_text() + "\n")


def _edited(out, row, design):
    # A slice that returns the bias instead of the relu compiles and binds with the same type.
    from atlas_mlir.image_graph import ROOT as DEPLOY
    from merlin.oot.grading.probe import compile as compile_oot
    from merlin.runtime.device_image import link_runtime_calls

    sliced = out / "atlas_image_1/slice.mlir"
    _rewrite(sliced, '"func.return"(%7) : (tensor<32x32xbf16>) -> ()', '"func.return"(%6) : (tensor<32x32xbf16>) -> ()')
    shutil.rmtree(out / "atlas_image_1/compiled")
    compile_oot(DEPLOY, sliced, out / "atlas_image_1/compiled", context=row["source"].with_name("context.json"),
                design=SPEC)
    module = ir.parse((out / "linked.mlir").read_text())
    for op in module.ops:
        if isinstance(op, FuncOp) and not op.body.blocks:
            for key in ("merlin_runtime.device_image", "merlin_runtime.compile_receipt", "merlin_runtime.compile_sha256"):
                op.attributes.pop(key, None)
    link_runtime_calls(module, {s: (out / s / "slice.mlir", out / s / "compiled/compile.json")
                                for s in ("atlas_image_0", "atlas_image_1")}, out / "linked.mlir", design=design)


def _dropped(out, row, design):
    # The host cumsum reads the live input, so the first image's escaping result is dropped.
    _rewrite(out / "linked.mlir", "func.call @__merlin_host_0(%5)", "func.call @__merlin_host_0(%4)")


@pytest.mark.parametrize("fault, error", [
    (_misordered, "disagrees with the canonical"),
    (_stale, "compile receipt differs"),
    (_edited, "compiled from a different slice"),
    (_dropped, "disagrees with the canonical"),
], ids=["misordered", "stale", "edited", "dropped"])
def test_cumsum_link_refuses(deployed, tmp_path, fault, error):
    design, cases = deployed
    row = cases[0]
    verify = lambda out: verify_image_graph((out / row["record"]["source"]).read_text(), row["selection"],
                                            out / "linked.mlir", design=design)
    assert verify(row["root"] / "linked")["graph_sha256"] == row["record"]["graph_sha256"]
    out = tmp_path / "linked"
    shutil.copytree(row["root"] / "linked", out)
    fault(out, row, design)
    with pytest.raises(ValueError, match=error):
        verify(out)


@pytest.mark.parametrize("fault, error", [("literal", "cumsum: changed host operation"),
                                          ("keyword", "cumsum: changed operand edge"),
                                          ("target", "cumsum: changed operand edge")])
def test_capture_refuses_changed_host_operation(cumsum, deployed, fault, error):
    from atlas_mlir.export_intake import load_saved_program
    from atlas_mlir_native import export_capture as capture

    design, cases = deployed
    root = cases[0]["root"]
    original, _ = load_saved_program(cumsum)
    changed = torch.export.load(root / "deployed.pt2")
    receipt = json.loads((root / "source.json").read_text())
    capture.lineage(original, changed, receipt["reports"], receipt["bindings"], design)
    node, = (n for n in changed.graph.nodes if n.target is torch.ops.aten.cumsum.default)
    if fault == "literal":
        node.update_arg(1, 1)
    elif fault == "keyword":
        exported, = (n for n in original.graph.nodes if n.target is torch.ops.aten.cumsum.default)
        exported.kwargs = {"dtype": torch.bfloat16}
        with pytest.raises(ValueError, match=error):  # A dropped keyword literal.
            capture.lineage(original, changed, receipt["reports"], receipt["bindings"], design)
        node.kwargs = {"dtype": torch.bfloat16}
        capture.lineage(original, changed, receipt["reports"], receipt["bindings"], design)
        node.kwargs = {"dtype": torch.float32}
    else:
        node.target = torch.ops.aten.cumprod.default
    with pytest.raises(ValueError, match=error):
        capture.lineage(original, changed, receipt["reports"], receipt["bindings"], design)


def _framed(capacity, slots):
    return dict(capacity, **dict.fromkeys(("frame_bytes", "loop_frame_bytes"),
                                          slots * capacity["slot_bytes"] + capacity["frame_guard_bytes"]))


def _host_only(row):
    """The cumsum host region alone, placed with the source program's unit table."""
    source = ir.parse(row["source"].read_text())
    module = ir.parse((row["root"] / "linked/__merlin_host_0/host.mlir").read_text())
    module.attributes.update(source.attributes)
    return ir.print_generic(module)


def _chain(row):
    """The two layers with the host cumsum removed, so ten dispatches form one connected run."""
    module = ir.parse(row["source"].read_text())
    block = ir.entry_function(module).body.block
    calls = [op for op in block.ops if isinstance(op, CallOp)]
    first, second = calls[4], calls[5]
    between, op = [], first.next_op
    while op is not second:
        between.append(op)
        op = op.next_op
    second.operands[0] = first.results[0]
    for op in reversed(between):
        block.erase_op(op)
    return ir.print_generic(module)


@pytest.mark.parametrize("stop", (signal.SIGTERM, signal.SIGKILL))
def test_the_workers_of_a_killed_deploy_end(stop):
    deploy = """if __name__ == "__main__":
        import os, time
        from atlas_mlir.deployment_link import worker_pool
        pool = worker_pool(1)
        print(pool.submit(os.getpid).result(), flush=True)
        pool.submit(time.sleep, 600).result()"""
    with subprocess.Popen([sys.executable, "-c", deploy], stdout=subprocess.PIPE, text=True) as process:
        worker = int(process.stdout.readline())
        process.send_signal(stop)
    end = time.monotonic() + 30
    while Path(f"/proc/{worker}").exists():
        if time.monotonic() > end:
            os.kill(worker, signal.SIGKILL)
            pytest.fail("the worker outlives its deploy")
        time.sleep(0.05)


def test_link_requires_an_image_and_takes_a_checked_selection(deployed, tmp_path, monkeypatch):
    from atlas_mlir import image_graph
    from atlas_mlir.image_graph import image_capacity, link, plan_images

    design, cases = deployed
    capacity = image_capacity(design)
    row = cases[0]
    options = dict(design=design, design_path=SPEC, context=row["source"].with_name("context.json"))
    host = tmp_path / "host.mlir"
    host.write_text(_host_only(row))
    assert plan_images(PlacedProgram(host.read_text(), design), capacity) == {}
    with pytest.raises(ValueError, match="at least one placed image"):
        link(host, tmp_path / "host", **options)
    assert not (tmp_path / "host").exists()

    chain = tmp_path / "chain.mlir"
    chain.write_text(_chain(row))
    program = PlacedProgram(chain.read_text(), design)
    assert list(plan_images(program, capacity)) == [tuple(range(10))]
    split = plan_images(program, _framed(capacity, 4))
    assert len(split) == 2 and [i for group in split for i in group] == list(range(10))
    program.image_graph(split)
    with pytest.raises(ValueError, match="placement must split"):
        plan_images(program, _framed(capacity, 1))
    # Only a BF16 row at or above the PACK scratch splits an image with a PACK. A tile above it loads through DMA.
    first, last = [i for i, v in enumerate(program.image_ports(program.dispatches)[0]) if len(v.type.get_shape()) == 1]
    assert len(plan_images(program, dict(capacity, pack_input_slots=last + 1))) == 1
    low = plan_images(program, dict(capacity, pack_input_slots=first + 1))
    assert len(low) == 2 and len(program.image_ports(program.dispatches[:len(next(iter(low)))])[0]) > first + 1
    # An image without a PACK keeps its rows in the whole input window. With a smaller window the second product is cut.
    assert [len(image) for image in split] == [6, 4]
    assert [len(image) for image in plan_images(program, dict(_framed(capacity, 4), row_input_slots=2))] == [6, 2, 2]
    with pytest.raises(ValueError, match="covering each dispatch once"):
        link(chain, tmp_path / "partial", selection={tuple(range(5)): "first"}, **options)
    assert list(split) == [tuple(range(6)), tuple(range(6, 10))]
    selection = {tuple(range(5)): "first", tuple(range(5, 10)): "second"}
    parsed, parse, bound, graph = [], ir.parse, image_graph.link_runtime_calls, program.image_graph(selection)[0]

    def bind(*args, **kwargs):
        assert parsed.count(graph) == 1  # The verifier after this step reads the graph for itself.
        return bound(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ir, "parse", lambda source, **options: parsed.append(source) or parse(source, **options))
        patch.setattr(image_graph, "link_runtime_calls", bind)
        record = link(chain, tmp_path / "chain", selection=selection, **options)
    assert [g["indices"] for g in record["groups"]] == [list(range(5)), list(range(5, 10))]
    assert [image["symbol"] for image in record["images"]] == ["first", "second"] and record["hosts"] == []


@pytest.mark.parametrize("compiler, error", (("exit 3", "clang exited with 3"), ("kill -9 $PPID", "terminated abruptly")))
def test_a_host_region_that_does_not_compile_stops_the_link(deployed, tmp_path, monkeypatch, compiler, error):
    from atlas_mlir.image_graph import image_capacity, link, plan_images

    design, cases = deployed
    source = cases[0]["source"]
    selection = plan_images(PlacedProgram(source.read_text(), design), image_capacity(design))
    clang = tmp_path / "clang"
    clang.write_text(f"#!/bin/sh\n{compiler}\n")
    clang.chmod(0o755)
    monkeypatch.setenv("MERLIN_CLANG", str(clang))
    with pytest.raises(RuntimeError, match=error):
        link(source, tmp_path / "linked", design=design, design_path=SPEC, selection=selection,
             context=source.with_name("context.json"))
    assert not (tmp_path / "linked/image-graph.json").exists()


def test_a_link_that_fails_starts_no_region_that_still_waits(deployed, tmp_path, monkeypatch):
    from atlas_mlir import image_graph

    design, cases = deployed
    # The host adds in front of each of eight scales, so the program has eight host regions.
    module = ir.parse(_with_lanes(design, _grid(design, 1, 1, 1), [("scale", place, "port") for place in range(8)]))
    block = ir.entry_function(module).body.block
    calls = [op for op in block.ops if isinstance(op, CallOp)]
    for call in calls[1:]:
        host = arith.AddfOp(call.operands[0], call.operands[0])
        block.insert_op_before(host, call)
        call.operands[0] = host.result
    source, clang = tmp_path / "interface.mlir", tmp_path / "clang"
    source.write_text(ir.print_generic(module))
    clang.write_text("#!/bin/sh\nexit 3\n")
    clang.chmod(0o755)

    def refuse(*args, **options):
        raise LookupError("the check of the link")

    monkeypatch.setenv("MERLIN_CLANG", str(clang))
    monkeypatch.setattr(image_graph, "step_workers", lambda: 1)
    monkeypatch.setattr(image_graph, "link_runtime_calls", refuse)
    with pytest.raises(LookupError, match="the check of the link"):
        image_graph.link(source, tmp_path / "linked", design=design, design_path=SPEC,
                         context=cases[0]["source"].with_name("context.json"),
                         selection={(i,): f"image_{i}" for i in range(len(calls))})
    # One region runs and the pool holds two more for its worker.
    assert len(calls) == 9 and len(list((tmp_path / "linked").glob("__merlin_host_*"))) <= 3


def test_the_program_in_the_kit_reads_back_as_the_one_that_was_compiled(deployed, tmp_path, monkeypatch):
    from atlas_mlir import image_graph

    design, cases = deployed
    source, verify = cases[0]["source"], image_graph.verify_image_graph
    selection = image_graph.plan_images(PlacedProgram(source.read_text(), design), image_graph.image_capacity(design))
    site = 'prov.original_sites = ["'
    monkeypatch.setattr(image_graph, "verify_image_graph", lambda text, *args, **options:
                        verify(text.replace(site, site + "another_", 1), *args, **options))
    with pytest.raises(ValueError, match="does not read back as the program that was compiled"):
        image_graph.link(source, tmp_path / "linked", design=design, design_path=SPEC, selection=selection,
                         context=source.with_name("context.json"))
    assert not (tmp_path / "linked/image-graph.json").exists()


@pytest.mark.parametrize("planted", (False, True))
def test_equal_images_compile_once_and_keep_their_records(deployed, tmp_path, monkeypatch, planted):
    from atlas_mlir import image_graph
    from merlin.compiler.placement import outlined
    from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, StringAttr

    design, cases = deployed
    row = cases[0]
    module = ir.parse(_chain(row))
    rows = outlined.dispatches(module)
    # The second layer computes the first one again under its own names and sites, with one constant planted.
    for first, second in zip(rows[:5], rows[5:], strict=True):
        body = first.function.body.clone()
        for op in body.walk():
            if sites := op.attributes.get("prov.original_sites"):
                op.attributes["prov.original_sites"] = ArrayAttr(StringAttr(f"{site.data}_again") for site in sites)
        if planted and first.mapping == "scale":
            factor = next(op for op in body.walk() if op.name == "arith.constant")
            factor.value = IntegerAttr(factor.value.value.data + 0x80, factor.value.type)  # twice the BF16 factor
        second.function.detach_region(second.function.body)
        second.function.add_region(body)
    source = tmp_path / "chain.mlir"
    source.write_text(ir.print_generic(module))

    # The host writes the tile of the first pack only, and with dense rows for it the two images would differ.
    monkeypatch.setattr(image_graph, "pack_dense_rows", lambda module: False)
    compiled, compile_oot = [], image_graph.compile_oot
    monkeypatch.setattr(image_graph, "compile_oot", lambda *a, **k: compiled.append(a[1]) or compile_oot(*a, **k))
    out = tmp_path / "linked"
    record = image_graph.link(source, out, design=design, design_path=SPEC,
                              selection={tuple(range(5)): "first", tuple(range(5, 10)): "second"},
                              context=row["source"].with_name("context.json"))
    first, second = ((out / symbol / "compiled/program.bin").read_bytes() for symbol in ("first", "second"))
    assert len(compiled) == 1 + planted and (first != second) == planted
    assert [image["symbol"] for image in record["images"]] == ["first", "second"]
    assert [group["indices"] for group in record["groups"]] == [list(range(5)), list(range(5, 10))]


@pytest.mark.parametrize("slots, most, looped", (
    (None, None, True), (None, None, False), (130, None, False), (None, 130, False)))
def test_chains_over_one_image_run_as_one_loop_or_share_their_panels_across_cuts_in_k(tmp_path, monkeypatch, slots,
                                                                                    most, looped):
    from atlas_mlir import image_graph
    from atlas_mlir.image_graph import CapacityError, image_capacity, link
    from atlas_mlir_native.export_capture import capture, panels
    from merlin.oot.repository import hooks
    from merlin.runtime.device_image import image_binder, link_image_calls, load_image
    from test_frozen_units import _export

    design = load_design(SPEC)
    capacity = image_capacity(design)
    if not looped:
        monkeypatch.setattr(image_graph, "HELD_LINES", 0)
    if slots:  # A frame that holds no whole chain with its operand tiles.
        capacity = _framed(capacity, slots)
        monkeypatch.setattr(image_graph, "image_capacity", lambda *_: capacity)
    if most:  # A compiler that refuses the whole program and takes its halves.
        compile_oot = image_graph.compile_oot

        def compiler(root, path, *args, **kwargs):
            if len(PlacedProgram(path.read_text(), design).dispatches) > most:
                raise RuntimeError("no room (budget=max-spills, limit=256, used=256)")
            return compile_oot(root, path, *args, **kwargs)

        monkeypatch.setattr(image_graph, "compile_oot", compiler)
    # Two columns read the same 65 activation tiles and 65 weight tiles each. Their bias rows come after those tiles, above
    # the PACK scratch, so no image holds the whole program.
    source = _export(tmp_path / "source", shapes=[(32, 2080)], module=lambda: torch.nn.Sequential(
        OrderedDict(linear=torch.nn.Linear(2080, 64))))
    bundle = capture(ROOT, design, source.root, tmp_path / "placed")
    report = hooks.lower(ROOT, bundle, [design], tmp_path / "lowered", check_level="final",
                         elements=frozenset({"bf16", "f8E4M3FN"}))
    assert report["ok"] and report["programs"]["forward"]["check"]
    interface = tmp_path / "lowered/forward/interface.mlir"
    options = dict(design=design, design_path=SPEC, context=interface.with_name("context.json"))

    program = PlacedProgram(interface.read_text(), design)
    whole = tuple(range(len(program.dispatches)))
    entry = ir.entry_function(program.module).body.block.args
    assert len({v for row in program.dispatches for v in row.call.arguments} & set(entry)) > capacity["row_input_slots"]
    if not looped:  # A loop holds the whole program, since it puts its bias rows first.
        with pytest.raises(CapacityError, match="selected image whole exceeds image capacity"):
            link(interface, tmp_path / "whole", selection={whole: "whole"}, **options)

    out = tmp_path / "linked"
    record = link(interface, out, **options)
    # The calls move, so the record names the dispatches of the program saved beside the linked graph.
    assert [i for group in record["groups"] for i in group["indices"]] == list(whole) and not record["hosts"]
    planned = (out / record["source"]).read_text()
    assert sha256(planned.encode()).hexdigest() == record["source_sha256"]
    assert looped or planned != interface.read_text()
    program = PlacedProgram(planned, design)
    image, ports, loops = {}, [], []
    for n, group in enumerate(record["groups"]):
        rows = [program.dispatches[i] for i in group["indices"]]
        image.update((row.call, n) for row in rows)
        abi = load_image(out / group["symbol"] / "compiled/compile.json", design).abi
        ports.append(len(abi["inputs"]))
        loops.append(abi.get("loop"))
        if "loop" not in abi and any(row.mapping == "pack_fp8" for row in rows):
            assert all(port["index"] < capacity["pack_input_slots"]
                       for port in abi["inputs"] if port["layout"] == "bf16_row")
    # The tiles of one image go through DMA staging past the end of the native input window.
    assert (max(ports) > capacity["row_input_slots"]) == (slots is None)
    assert not most or max(len(group["indices"]) for group in record["groups"]) <= most
    if looped:
        # The two chains are one rectangle. Its 65 packed activations are held, and each round streams one column.
        loop = loops[0]
        assert (loop["held_lines"], loop["rounds"], loop["steps"]) == (1, 2, 65)
    calls = [op for op in ir.entry_function(ir.parse((out / "linked.mlir").read_text())).body.block.ops
             if isinstance(op, CallOp)]
    # Each matmul after the first is seeded by the partial of the one before it, and a cut hands it to a later image.
    tiles = [row.call for row in program.dispatches if row.is_tile]
    seeds = [(image[v.owner], image[call]) for call in tiles for v in call.arguments if v.owner in tiles]
    cuts = [(a, b) for a, b in seeds if a != b]
    assert len(seeds) == len(tiles) - 2 == 128 and all(a < b for a, b in cuts)
    assert all("bf16" in [v.type.element_type.name for v in calls[b].arguments if v.owner is calls[a]] for a, b in cuts)

    # Both chains cross each cut in K together, and each activation is packed and read by both in one image. A refused image
    # is cut between the chains, so the packed activations cross that cut.
    assert set(Counter(cuts).values()) == ({2} if slots else set())
    packs = [row.call for row in program.dispatches if row.mapping == "pack_fp8"]
    crossing = {call for call in packs for value in call.results for use in value.uses if image[use.operation] != image[call]}
    assert len(packs) == 65 and len(crossing) == (65 if most else 0)

    penguin = Path(os.environ["MERLIN_PENGUIN_PERFMODEL"])
    binder = image_binder(ROOT, design=design, penguin=penguin, max_cycles=2_000_000)
    invoke = link_image_calls(out / "linked.mlir", design=design, bind=binder)
    arguments = [a.tobytes() for a in load_program(bundle, "forward", io_only=True).arguments]
    manifest, = json.loads((bundle / "bundle.json").read_text())["programs"]
    live = [a["index"] for a in manifest["arguments"] if a["kind"] == "input"]
    replay = goldens.replay(goldens.hardware(), torch.export.load(source.graph_path).module())
    outputs = []
    for case in source.fixtures:
        for data in (case.inputs[0].read_bytes(), flipped(case.inputs[0].read_bytes())):
            x = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(32, 2080)
            for i, panel in zip(live, panels(x), strict=True):
                arguments[i] = _bytes(panel)
            timings = []
            actual = invoke(list(arguments), timings.append)
            assert list(actual) == [_bytes(panel) for panel in panels(replay.run(x))]
            assert len(timings) == len(record["groups"])
            assert all(t["halt"] == "ecall" and t["numerics"] == "rtl" for t in timings)
            outputs.append(tuple(actual))
    assert len(set(outputs)) == 4  # Each flipped sign changes its fixture's result.


def test_native_host_binder_checks_the_recorded_build(deployed):
    from atlas_mlir.image_graph import native_host_binder

    _, cases = deployed
    row = cases[0]
    out = row["root"] / "linked"
    module = ir.parse((out / "linked.mlir").read_text())
    signature, = (op.function_type for op in module.ops if isinstance(op, FuncOp) and op.sym_name.data == "__merlin_host_0")
    record = json.loads(json.dumps(row["record"]))
    assert callable(native_host_binder(out, record)("__merlin_host_0", signature))
    record["host_regions"]["__merlin_host_0"]["native_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="native build of @__merlin_host_0 differs"):
        native_host_binder(out, record)("__merlin_host_0", signature)


def test_balance_independent_chains_with_a_shared_weight():
    from atlas_mlir.image_graph import image_capacity, plan_images
    from merlin.compiler.interface.tiles import PINS, tile_program
    from merlin.compiler.placement import outlined

    design = load_design(SPEC)
    module = ir.parse(tile_program(design, "mxu1_matmul", outlined=True))
    entry = ir.entry_function(module)
    block = entry.body.block
    first, ret = block.ops
    row, = outlined.dispatches(module)
    pins = {key: row.attributes[key] for key in PINS}
    outputs = [first.results[0]]
    for _ in range(3):
        activation = block.insert_arg(block.args[0].type, len(block.args))
        call = outlined.insert_tile(module, design, row.mapping, [activation, block.args[1]], outputs[0].type, pins)
        block.insert_op_before(call, ret)
        outputs.extend(call.results)
    ret.operands = outputs
    entry.update_function_type()
    program = PlacedProgram(ir.print_generic(module), design)
    capacity = image_capacity(design)
    assert list(plan_images(program, _framed(capacity, 9))) == [(0, 1, 2, 3)]
    # Three chains fit, but two equal images avoid a smaller tail.
    assert list(plan_images(program, _framed(capacity, 7))) == [(0, 1), (2, 3)]


def _rectangle_in_a_run(design, small=False):
    """Two rows meet three columns, the rows inside the columns. A product on a partial of its own stands before and
    behind them in the same run. A small product may stand in front, which shares its row with the next call."""
    from merlin.compiler.interface.tiles import PINS, tile_program
    from merlin.compiler.placement import outlined

    module = ir.parse(tile_program(design, "mxu1_matmul", outlined=True))
    entry = ir.entry_function(module)
    block = entry.body.block
    first, ret = block.ops
    matmul, = outlined.dispatches(module)
    pins = {key: matmul.attributes[key] for key in PINS}
    tile, partial = block.args[0].type, first.results[0].type

    def port(kind):
        return block.insert_arg(kind, len(block.args))

    def call(operands, before=ret):
        op = outlined.insert_tile(module, design, matmul.mapping, operands, partial, pins)
        block.insert_op_before(op, before)
        return op.results[0]

    rows, columns = [block.args[0], port(tile)], [block.args[1], port(tile), port(tile)]
    row = port(tile)
    outputs = [call([row, port(tile)], before=first)] if small else []
    outputs += [call([row, port(tile), port(partial)], before=first), first.results[0]]
    outputs += [call([rows[r], columns[c]]) for c in range(3) for r in range(2) if r or c]
    outputs.append(call([port(tile), port(tile), port(partial)]))
    ret.operands = outputs
    entry.update_function_type()
    return ir.print_generic(module)


def test_a_product_inside_a_run_is_cut_out_and_looped_in_wide_rectangles(monkeypatch):
    from atlas_mlir.image_graph import image_capacity, plan_images

    design = load_design(SPEC)
    text = _rectangle_in_a_run(design)
    program = PlacedProgram(text, design)
    # The frame of a loop holds two columns and not three, so one loop takes two columns and the next one the third.
    capacity = dict(image_capacity(design), frame_bytes=18000, loop_frame_bytes=18000)
    assert list(plan_images(program, capacity)) == [(0,), (1, 2, 3, 4), (5, 6), (7,)]
    # With no line to hold there is no loop, so the run is cut by size alone, into equal images.
    monkeypatch.setattr("atlas_mlir.image_graph.HELD_LINES", 0)
    assert list(plan_images(PlacedProgram(text, design), capacity)) == [(0, 1), (2, 3), (4, 5), (6, 7)]


@pytest.mark.parametrize("operands", ["%0, %1", "%1, %0"])  # the sum may read the earlier chain first
def test_a_sum_ends_the_chain_that_stands_right_before_it(operands):
    from atlas_mlir.image_graph import _chains

    tile, both = "tensor<32x32xbf16>", "(tensor<32x32xbf16>, tensor<32x32xbf16>) -> tensor<32x32xbf16>"
    module = ir.parse(f"""
func.func private @tile{both}
func.func @main(%a: {tile}, %b: {tile}) -> {tile} {{
  %0 = func.call @tile(%a, %b) : {both}
  %1 = func.call @tile(%b, %a) : {both}
  %2 = func.call @tile({operands}) : {both}
  func.return %2 : {tile}
}}""")
    calls = list(ir.entry_function(module).body.block.ops)[:-1]
    rows = [SimpleNamespace(mapping=mapping, call=call, is_elementwise=False)
            for mapping, call in zip(("mxu1_matmul", "mxu1_matmul", "bias"), calls, strict=True)]
    # The sum reads the value of its chain, which is place 0, and the result of the earlier one.
    places = [0 if value is calls[1].results[0] else value for value in calls[2].operands]
    assert {*places} == {0, calls[0].results[0]}
    assert [(chain["end"], chain["finish"]) for chain in _chains(rows)] == [(1, ()), (3, (("bias", None, *places),))]


def test_the_calls_between_two_loops_are_planned_together():
    from atlas_mlir.image_graph import image_capacity, plan_images

    design = load_design(SPEC)
    program = PlacedProgram(_rectangle_in_a_run(design, small=True), design)
    # One loop takes the whole rectangle, and straight-line images hold less. The small product and the call behind it
    # read one row, so an image of both loads it once.
    capacity = dict(image_capacity(design), frame_bytes=18000)
    assert list(plan_images(program, capacity)) == [(0, 1), (2, 3, 4, 5, 6, 7), (8,)]


def _grid(design, rows, columns, depth, *, pack=None, plain=0, turned=False):
    """Chains of MXU1 steps, one for each pair of a row of activations and a column of weights.

    With the dispatch of a pack each activation is packed in the program, but for the last `plain` ones of each row.
    When turned, every second column walks K backwards."""
    from merlin.compiler.interface.tiles import PINS, tile_program
    from merlin.compiler.placement import outlined

    module = ir.parse(tile_program(design, "mxu1_matmul", outlined=True))
    entry = ir.entry_function(module)
    block = entry.body.block
    row, = outlined.dispatches(module)
    pins, output, ret = {key: row.attributes[key] for key in PINS}, row.call.results[0].type, block.last_op
    activations, weights = ([[block.insert_arg(block.args[side].type, len(block.args)) for _ in range(depth)]
                             for _ in range(count)] for side, count in enumerate((rows, columns)))
    outputs, shared = [], {}
    if pack:
        for panel in activations:
            for k in range(depth - plain):
                value = block.insert_arg(pack.call.operands[0].type, len(block.args))
                call = outlined.insert(module, [value], [panel[k].type], pack.function.body.clone(), pack.attributes)
                block.insert_op_before(call, ret)
                block.erase_arg(panel[k])
                panel[k] = call.results[0]
    for n, column in enumerate(weights):
        for panel in activations:
            partial = []
            for operands in list(zip(panel, column))[::-1 if turned and n % 2 else 1]:

                call = outlined.insert_tile(module, design, row.mapping, [*operands, *partial], output, pins, shared=shared)
                block.insert_op_before(call, ret)
                partial = call.results
            outputs.extend(partial)
    ret.operands = outputs
    block.erase_op(row.call)
    module.body.block.erase_op(row.function)
    entry.update_function_type()
    return ir.print_generic(module)


def test_a_pack_reads_dense_rows_only_from_a_host_tile_that_no_other_dispatch_reads(deployed):
    from atlas_mlir.image_graph import pack_dense_rows
    from merlin.compiler.placement import outlined

    design, cases = deployed

    def marked(module):
        changed = pack_dense_rows(module)
        rows = ["atlas.dense_rows" in row.function.attributes for row in outlined.dispatches(module)
                if row.mapping == "pack_fp8"]
        assert changed == any(rows)
        return rows

    # The host writes the input of the two layers, and a lane makes the tile that the second pack reads.
    chain = ir.parse(_chain(cases[0]))
    rows = {row.mapping: row for row in outlined.dispatches(chain)}
    assert marked(chain) == [True, False]
    text = _grid(design, 1, 1, 2, pack=rows["pack_fp8"])
    assert marked(ir.parse(text)) == [True, True]
    # A second lane on the first tile keeps the column halves of that tile alone.
    module = ir.parse(text)
    block, lane = ir.entry_function(module).body.block, rows["relu"]
    tile = next(row for row in outlined.dispatches(module) if row.mapping == "pack_fp8").call.operands[0]
    function = lane.function.clone()
    function.sym_name = StringAttr("second_reader")
    module.body.block.add_op(function)
    call = CallOp("second_reader", [tile], [value.type for value in lane.call.results])
    block.insert_op_before(call, block.last_op)
    assert marked(module) == [False, True]


def test_an_input_has_dense_rows_exactly_where_only_marked_packs_read_it(deployed, tmp_path):
    import sys

    from atlas_mlir.image_graph import pack_dense_rows
    from atlas_mlir.toolchain import bin_dir
    from merlin.compiler.placement import outlined
    from merlin.runtime.device_image import load_image
    sys.path.insert(0, str(ROOT / "tools"))
    import compile as image_compiler
    from check_compiled_tile import validate_image

    design, cases = deployed
    rows = {row.mapping: row for row in outlined.dispatches(ir.parse(_chain(cases[0])))}
    module = ir.parse(_grid(design, 1, 1, 1, pack=rows["pack_fp8"]))
    assert pack_dense_rows(module)
    # A ReLU on a tile of its own stands beside the pack.
    entry, lane = ir.entry_function(module), rows["relu"]
    block = entry.body.block
    tile = block.insert_arg(lane.call.operands[0].type, len(block.args))
    call = outlined.insert(module, [tile], lane.call.result_types, lane.function.body.clone(), lane.attributes)
    block.insert_op_before(call, block.last_op)
    block.last_op.operands = [*block.last_op.operands, *call.results]
    entry.update_function_type()
    (tmp_path / "slice.mlir").write_text(ir.print_generic(module))
    context = cases[0]["source"].with_name("context.json")
    image_compiler.compile_image(tmp_path / "slice.mlir", context, tmp_path / "image", bin_dir())
    image, signature = load_image(tmp_path / "image/compile.json", design), entry.function_type
    validate_image(image, signature, design)
    layouts = {port["index"]: port["layout"] for port in image.abi["inputs"] if port["dtype"] == "bf16"}
    dense, = image.record["dense_inputs"]
    assert layouts == {dense: "row_major", tile.index: "bf16_column_halves"}
    for index, other in ((dense, "bf16_column_halves"), (tile.index, "row_major")):
        image.abi["inputs"][index]["layout"] = other
        with pytest.raises(ValueError, match="Atlas inputs tensor and image layout disagree"):
            validate_image(image, signature, design)
        image.abi["inputs"][index]["layout"] = layouts[index]
    image.abi["inputs"][dense]["dtype"] = "i32"
    with pytest.raises(ValueError, match="unsupported Atlas buffer type"):
        validate_image(image, signature, design)


def test_products_that_share_a_launch_as_loops_are_looped(deployed):
    """Each product alone needs one launch either way, and its loop holds more bytes. Two of them share a launch only as
    loops."""
    from atlas_mlir.image_graph import _launches, image_capacity, plan_images
    from merlin.compiler.placement import outlined

    design, cases = deployed
    pack = next(row for row in PlacedProgram(_chain(cases[0]), design).dispatches if row.mapping == "pack_fp8")
    module = ir.parse(_grid(design, 2, 16, 8, pack=pack))
    block, rows = ir.entry_function(module).body.block, outlined.dispatches(module)
    ret = block.last_op
    # The run returns what the packs read, so no loop takes the packs into its image.
    ret.operands = [*ret.operands, *(row.call.operands[0] for row in rows if row.mapping == "pack_fp8")]
    values = {arg: block.insert_arg(arg.type, len(block.args)) for arg in list(block.args)}
    for n, row in enumerate(rows):
        function, call = row.function.clone(), row.call.clone(values)
        function.sym_name = StringAttr(f"again_{n}")
        call.callee = SymbolRefAttr(function.sym_name)
        module.body.block.add_op(function)
        block.insert_op_before(call, ret)
    ret.operands = [*ret.operands, *(values[value] for value in ret.operands)]
    ir.entry_function(module).update_function_type()
    program = PlacedProgram(ir.print_generic(module), design)
    # A straight-line image has room for one product, and a launch for the words of one such image.
    capacity = dict(image_capacity(design), frame_bytes=1 << 18, imem_bytes=4 * 6000)
    images = list(plan_images(program, capacity))
    assert images == [tuple(range(16)), tuple(range(16, 272)), tuple(range(272, 288)), tuple(range(288, 544))]
    assert _launches(program, images, capacity) == 1


def _two_products(design, pack, *shape, reader=None):
    """Two products of one shape, with the packs of both in front. A reader takes the first tile of the first one too."""
    from merlin.compiler.placement import outlined

    module = ir.parse(_grid(design, *shape, pack=pack))
    block, rows = ir.entry_function(module).body.block, outlined.dispatches(module)
    packs, ret = shape[0] * shape[2], block.last_op
    first = rows[packs].call
    values = {arg: block.insert_arg(arg.type, len(block.args)) for arg in list(block.args)}
    if reader == "product":  # The second product reads that tile in place of its own.
        values[rows[0].call.results[0]] = rows[0].call.results[0]
    for n, row in enumerate(rows):
        if row.call.results[0] in values:
            continue
        function, call = row.function.clone(), row.call.clone(values)
        function.sym_name = StringAttr(f"again_{n}")
        call.callee = SymbolRefAttr(function.sym_name)
        module.body.block.add_op(function)
        block.insert_op_before(call, first if n < packs else ret)
    ret.operands = [*ret.operands, *(values[value] for value in ret.operands)]
    if reader == "program":
        ret.operands = [*ret.operands, rows[0].call.results[0]]
    ir.entry_function(module).update_function_type()
    return module


def _planned(module, design, **limits):
    from atlas_mlir.image_graph import image_capacity, plan_images

    program = PlacedProgram(ir.print_generic(module), design)
    return program, list(plan_images(program, dict(image_capacity(design), **limits)))


def _spans(images):
    """Each image as the (first, end) of each stretch of calls that stand side by side in it."""
    spans = []
    for image in images:
        ends = [n for n in range(1, len(image)) if image[n] != image[n - 1] + 1]
        spans.append([(image[a], image[b - 1] + 1) for a, b in zip([0, *ends], [*ends, len(image)])])
    return spans


@pytest.mark.parametrize("reader, images", [
    (None, [[(0, 16), (32, 288)], [(16, 32), (288, 544)]]),
    ("product", [[(0, 31)], [(31, 287)], [(287, 543)]]),
    ("program", [[(0, 16)], [(32, 288)], [(16, 32), (288, 544)]])])
def test_a_loop_makes_the_packs_that_it_alone_reads(deployed, reader, images):
    """The packs of two products stand in front of both. A pack with a second reader stays there, and so do the others
    of its loop, which takes all tiles of a side from one place."""
    design, cases = deployed
    pack = next(row for row in PlacedProgram(_chain(cases[0]), design).dispatches if row.mapping == "pack_fp8")
    # A straight-line image has room for one product, and a launch for the words of one such image.
    _, planned = _planned(_two_products(design, pack, 2, 16, 8, reader=reader), design,
                          frame_bytes=1 << 18, imem_bytes=4 * 6000)
    assert _spans(planned) == images


def test_packs_stay_in_front_where_their_loops_would_need_another_launch(deployed):
    """Forty lanes stand on each side of two products. The packs share a launch with the lanes before them, and with
    their loops they would not fit into the next one."""
    from atlas_mlir.image_graph import _launches, _with_packs, image_capacity
    from merlin.compiler.placement import outlined

    design, cases = deployed
    rows = {row.mapping: row for row in PlacedProgram(_chain(cases[0]), design).dispatches}
    module, lane = _two_products(design, rows["pack_fp8"], 3, 8, 4), rows["relu"]
    block = ir.entry_function(module).body.block
    ret, made = block.last_op, []
    for where in (outlined.dispatches(module)[0].call, ret):
        for _ in range(40):
            value = block.insert_arg(lane.call.operands[0].type, len(block.args))
            made.append(outlined.insert(module, [value], [value.type], lane.function.body.clone(), lane.attributes))
            block.insert_op_before(made[-1], where)
    ret.operands = [*ret.operands, *(call.results[0] for call in made)]
    ir.entry_function(module).update_function_type()
    limits = dict(frame_bytes=1 << 16, imem_bytes=4 * 2300)
    program, images = _planned(module, design, **limits)
    capacity = dict(image_capacity(design), **limits)
    assert _spans(images)[3:7] == [[(40, 52)], [(52, 64)], [(64, 160)], [(160, 256)]]
    assert [_launches(program, plan, capacity) for plan in (images, _with_packs(program, images, capacity))] == [3, 4]


@pytest.mark.parametrize("limits, cuts", [
    ({}, [(0, 16), (16, 272)]),
    ({"frame_bytes": 1 << 16}, [(0, 8), (8, 16), (16, 272)])])  # One image has no room for all packs.
def test_a_refused_loop_loses_its_packs_first(deployed, limits, cuts):
    from atlas_mlir.image_graph import _recut, image_capacity

    design, cases = deployed
    pack = next(row for row in PlacedProgram(_chain(cases[0]), design).dispatches if row.mapping == "pack_fp8")
    program = PlacedProgram(ir.print_generic(ir.parse(_grid(design, 2, 16, 8, pack=pack))), design)
    capacity = dict(image_capacity(design), **limits)
    plan = _recut(program, {tuple(range(len(program.dispatches))): "loop"}, {"loop"}, capacity)
    assert _spans(plan) == [[cut] for cut in cuts]
    # The loop alone becomes straight code when it is refused too.
    *packs, loop = plan
    plan = list(_recut(program, {**dict.fromkeys(packs, "packs"), loop: "loop"}, {"loop"}, capacity))
    assert plan[:len(packs)] == packs and len(plan) > len(packs) + 1
    assert sorted(i for image in plan[len(packs):] for i in image) == list(loop)


# SiLU as a placed program has it, x * reciprocal(exp(max(0 - x, -88)) + 1). An operand is the place of an earlier value,
# with 0 for the product, or "port" for a tile from outside, or the bits of a literal.
SILU = (("subtract", 0x8000, 0), ("maximum", 1, 0xC2B0), ("exp", 2), ("bias", 3, 0x3F80), ("reciprocal", 4),
        ("scale", 0, 5))


def _with_lanes(design, text, lanes, returned=()):
    """A grid with lanes behind its chains, lane by lane over all chains as Merlin places them. The values at the places in
    `returned` leave the program beside the last ones."""
    from merlin.compiler.interface.elementwise import emit_binary
    from merlin.compiler.interface.functions import emit_function
    from merlin.compiler.interface.unary import emit
    from merlin.compiler.placement import outlined
    from merlin.contracts.numerics.elementwise import reference_table
    from xdsl.dialects.builtin import ArrayAttr, DenseArrayBase, i64
    from xdsl.dialects.func import ReturnOp
    from xdsl.ir import Block, Region

    module = ir.parse(text)
    entry, none = ir.entry_function(module), DenseArrayBase.from_list(i64, [])
    block = entry.body.block
    values = [[value] for value in block.last_op.operands]
    for name, *operands in lanes:
        semantics = design.numerics["elementwise"][name]
        attributes = {"unit": StringAttr(design.name), "mapping": StringAttr(name), "kind": StringAttr("elementwise"),
                      "sites": ArrayAttr([]), "resident": none, "resident_results": none}
        for line in values:
            kind = line[0].type
            read = [block.insert_arg(kind, len(block.args)) if v == "port" else line[v] if v <= len(lanes) else v
                    for v in operands]
            tiles = [v for v in read if not isinstance(v, int)]
            body = Block(arg_types=[kind] * len(tiles))
            args = iter(body.args)
            inner = [v if isinstance(v, int) else next(args) for v in read]
            extra = {"table": reference_table(semantics)} if semantics["rounding"] == "table" else {"nan": semantics.get("nan")}
            ops = (emit_binary(semantics, *inner) if len(inner) == 2 else
                   emit_function(design, name, *inner) if semantics["rounding"] == "function" else
                   emit(*inner, semantics["operations"][0], **extra))
            body.add_ops([*ops, ReturnOp(ops[-1].results[0])])
            call = outlined.insert(module, tiles, [kind], Region(body), attributes)
            block.insert_op_before(call, block.last_op)
            line.append(call.results[0])
    block.last_op.operands = [line[place] for place in (*returned, -1) for line in values]
    entry.update_function_type()
    return ir.print_generic(module)


@pytest.fixture
def small(monkeypatch):
    """A capacity whose straight-line images hold less than the products of these tests, for the link too."""
    from atlas_mlir import image_graph

    capacity = dict(image_graph.image_capacity(load_design(SPEC)), frame_bytes=1 << 17)
    monkeypatch.setattr(image_graph, "image_capacity", lambda *_: capacity)
    return capacity


@pytest.mark.parametrize("lanes, returned, taken, fewer", [
    (SILU, (), 6, True),
    ((*SILU, ("scale", 6, "port")), (), 7, True),  # a gate reads a tile of its own from a port
    ((*SILU, ("peak", 6)), (), 6, False),  # a loop runs no reduction, so as many bytes move, and only words are saved
    (SILU, (0,), 0, False),  # the product leaves too, and a loop stores one result for each chain
    ((*SILU, ("scale", 0, 6)), (6,), 0, False),  # so does every shorter tail
    ((*SILU, ("scale", 6, 0x3A80)), (6,), 6, True),  # the first value to leave ends the tail, the last lanes stay behind
])
def test_a_loop_runs_the_lanes_behind_its_chains(deployed, tmp_path, small, lanes, returned, taken, fewer):
    from atlas_mlir.image_graph import _bytes, _looped, link, plan_images
    from merlin.runtime.device_image import load_image

    design, cases = deployed
    source, products = tmp_path / "lanes.mlir", 2 * 9 * 13
    source.write_text(_with_lanes(design, _grid(design, 2, 9, 13), lanes, returned))
    program, capacity = PlacedProgram(source.read_text(), design), small
    plan = list(plan_images(program, capacity))
    rows = [program.dispatches[i] for i in plan[0]]
    chains = _looped(program, rows, capacity)
    assert len(rows) == products + 18 * taken and {len(chain["finish"]) for chain in chains} == {taken}
    today = [range(products), range(products, len(program.dispatches))]
    moved, before = (sum(_bytes(ports) for image in images
                         for ports in program.image_ports([program.dispatches[i] for i in image]))
                     for images in (plan, today))
    assert moved < before if fewer else moved == before
    record = link(source, tmp_path / "linked", design=design, design_path=SPEC,
                  context=cases[0]["source"].with_name("context.json"))
    # The image compiler has run the loop against a replay of its tiles.
    compiled = load_image(tmp_path / "linked" / record["groups"][0]["symbol"] / "compiled/compile.json", design)
    assert "loop" in compiled.abi and len(record["groups"]) == len(plan)


def test_lanes_of_two_chains_do_not_follow_a_loop(small):
    from atlas_mlir.image_graph import _looped, plan_images

    design = load_design(SPEC)
    text = _with_lanes(design, _grid(design, 2, 9, 13), (("scale", 0, "port"),))
    module = ir.parse(text)
    calls = [op for op in ir.entry_function(module).body.block.ops if isinstance(op, CallOp)]
    for call, other in zip(calls[-18:], calls[12:-18:13]):  # every lane reads its chain and the first one
        call.operands[1] = calls[12].results[0] if other is not calls[12] else calls[25].results[0]
    program = PlacedProgram(ir.print_generic(module), design)
    assert next(iter(plan_images(program, small))) == tuple(range(2 * 9 * 13))
    assert _looped(program, program.dispatches, small) is None


def test_a_loop_is_taken_where_its_words_save_more_than_its_bytes_cost():
    """Either plan takes two images and one launch, since every last lane reads two chains. The host loads each word."""
    from atlas_mlir.image_graph import WORD_BYTES, _cuts, _image_cost, _looped, _split, image_capacity, plan_images

    design, chains = load_design(SPEC), 8
    module = ir.parse(_with_lanes(design, _grid(design, 1, chains, 16), (("scale", 0, 0x3A80), ("bias", 1, "port"),
                                                                         ("bias", 2, "port"))))
    calls = [op for op in ir.entry_function(module).body.block.ops if isinstance(op, CallOp)]
    ends = [call.results[0] for call in calls[-2 * chains:-chains]]
    for call, other in zip(calls[-chains:], [*ends[1:], ends[0]]):
        call.operands[1] = other
    program = PlacedProgram(ir.print_generic(module), design)
    capacity = dict(image_capacity(design), frame_bytes=3 << 16)
    plan = list(plan_images(program, capacity))
    cuts = _cuts(program, program.dispatches, capacity)
    straight = _split(program, [range(a, b) for a, b in zip(cuts, cuts[1:])], capacity)
    (words, moved), (more, fewer) = (map(sum, zip(*(_image_cost(program, image, capacity) for image in images)))
                                     for images in (plan, straight))
    assert _looped(program, [program.dispatches[i] for i in plan[0]], capacity) and len(plan) == len(straight)
    assert moved > fewer and moved + WORD_BYTES * words < fewer + WORD_BYTES * more


def _launched(source, design, cases):
    """The launches of a program, linked with room for all its images in one."""
    from atlas_mlir.image_graph import link
    from atlas_mlir_native.launch_link import in_place, launch_groups, odd_inputs
    from merlin.runtime.device_image import load_image

    out = source.parent / "linked"
    record = link(source, out, design=design, design_path=SPEC, context=cases[0]["source"].with_name("context.json"))
    images = {group["symbol"]: (load_image(out / group["symbol"] / "compiled/compile.json", design),)
              for group in record["groups"]}
    calls = list(ir.entry_function(ir.parse((out / "linked.mlir").read_text())).body.block.ops)[:-1]
    images |= {name: (in_place(images[name][0], steps, design),) for name, steps in odd_inputs(calls, images).items()}
    return len(launch_groups(calls, images, 4 * sum(len(image.code) for image, in images.values()), design))


@pytest.mark.parametrize("gate, taken", [("made", 17), ("read", 0)])
def test_a_gate_that_another_image_has_stays_out_of_a_loop(deployed, tmp_path, small, gate, taken):
    """The gates of a loop stand in one range, where a tile that an image before it makes or reads cannot stand too."""
    from atlas_mlir.image_graph import plan_images
    from merlin.compiler.placement import outlined

    (design, cases), products = deployed, 2 * 9 * 13
    module = ir.parse(_with_lanes(design, _grid(design, 2, 9, 13), (("scale", 0, "port"),)))
    block, lane = ir.entry_function(module).body.block, outlined.dispatches(module)[products]
    own, other = lane.call.operands[1], block.insert_arg(lane.call.operands[1].type, len(block.args))
    early = outlined.insert(module, [own, other], [own.type], lane.function.body.clone(), lane.attributes)
    block.insert_op_before(early, block.first_op)
    if gate == "made":
        lane.call.operands[1] = early.results[0]
    else:
        block.last_op.operands = [*block.last_op.operands, early.results[0]]
    ir.entry_function(module).update_function_type()
    source = tmp_path / "gate.mlir"
    source.write_text(ir.print_generic(module))
    loop = next(image for image in plan_images(PlacedProgram(source.read_text(), design), small) if 1 in image)
    assert len(loop) == products + taken and products + 1 not in loop
    assert _launched(source, design, cases) == 1


def _with_biases(design, text, own):
    """A grid whose chains add one shared tile each and then multiply by a gate of their own. An early lane that leaves the
    program makes the tile, or reads it where it is their `own` port."""
    from merlin.compiler.placement import outlined

    module = ir.parse(_with_lanes(design, text, (("bias", 0, "port"), ("scale", 1, "port"))))
    block, rows = ir.entry_function(module).body.block, outlined.dispatches(module)
    chains = len(block.last_op.operands)
    first = len(rows) - 2 * chains
    lanes = [row.call for row in rows[first:first + chains]]
    port, other = lanes[0].operands[1], block.insert_arg(lanes[0].operands[1].type, len(block.args))
    early = outlined.insert(module, [port, other], [port.type], rows[first].function.body.clone(), rows[first].attributes)
    block.insert_op_before(early, block.first_op)
    for n, lane in enumerate(lanes):
        lane.operands[1] = port if own else early.results[0]
        lane.detach()
        block.insert_op_after(lane, rows[(n + 1) * first // chains - 1].call)
    block.last_op.operands = [*block.last_op.operands, early.results[0]]
    for arg in [arg for arg in block.args if not arg.uses]:
        block.erase_arg(arg)
    ir.entry_function(module).update_function_type()
    return ir.print_generic(module)


@pytest.mark.parametrize("own", [True, False])
def test_the_bias_that_another_image_has_keeps_gates_out_of_a_loop(deployed, tmp_path, small, own):
    """With a gate for each chain the bias would stand in one range with them, away from its place in the launch."""
    from atlas_mlir.image_graph import plan_images

    design, cases = deployed
    source = tmp_path / "bias.mlir"
    source.write_text(_with_biases(design, _grid(design, 2, 9, 13), own))
    assert [*map(len, plan_images(PlacedProgram(source.read_text(), design), small))] == [1, 14 * 18, 18]
    assert _launched(source, design, cases) == 1


def test_a_longer_loop_leaves_the_bias_of_another_image_in_its_place_too(deployed, tmp_path):
    """Cut along its steps the product moves fewer bytes, and as one loop it saves more in words."""
    from atlas_mlir.image_graph import image_capacity, plan_images

    design, cases = deployed
    source = tmp_path / "bias.mlir"
    source.write_text(_with_biases(design, _grid(design, 2, 9, 45), True))
    assert [*map(len, plan_images(PlacedProgram(source.read_text(), design), image_capacity(design)))] == [1, 46 * 18, 18]
    assert _launched(source, design, cases) == 1


def test_a_bias_counts_alike_inside_its_chain_and_behind_all_chains():
    """All chains end with one bias and two gates. The bias of the last chain stands right behind it, all others behind all
    chains."""
    from atlas_mlir.image_graph import _ends, _looped, _reloads, image_capacity
    from merlin.compiler.placement import outlined

    design = load_design(SPEC)
    ends = ("bias", 0, "port"), ("scale", 1, "port"), ("scale", 2, "port")
    module = ir.parse(_with_lanes(design, _grid(design, 2, 9, 13), ends))
    block = ir.entry_function(module).body.block
    lanes = [row.call for row in outlined.dispatches(module)[2 * 9 * 13:]]
    for n, lane in enumerate(lanes):
        lane.operands[1] = lanes[n - n % 18].operands[1]
    lanes[17].detach()
    block.insert_op_before(lanes[17], lanes[0])
    for arg in [arg for arg in block.args if not arg.uses]:
        block.erase_arg(arg)
    ir.entry_function(module).update_function_type()
    program, capacity = PlacedProgram(ir.print_generic(module), design), image_capacity(design)
    chains = _looped(program, program.dispatches, capacity)
    assert sorted(len(chain["tail"]) for chain in chains) == [2, *[3] * 17]
    assert len(_ends(chains, capacity)[0]) == 1 and _reloads(chains, capacity) == 0


@pytest.mark.parametrize("shared, taken", [(1, 7), (5, 0)])
def test_the_tiles_that_every_round_loads_count_each_time(small, tmp_path, shared, taken):
    """Gates that all chains share are loaded at the end of each of nine rounds, since another gate changes there."""
    from atlas_mlir.image_graph import _bytes, _looped, _reloads, plan_images
    from test_loop_image import image, lower, native

    design, first = load_design(SPEC), 2 * 9 * 13
    lanes = SILU if shared == 1 else ()
    gates = tuple(("scale", len(lanes) + n, "port") for n in range(shared + (shared > 1)))
    module = ir.parse(_with_lanes(design, _grid(design, 2, 9, 13), (*lanes, *gates)))
    block = ir.entry_function(module).body.block
    calls = [op for op in block.ops if isinstance(op, CallOp)][first + 18 * len(lanes):]
    for n in range(shared):
        for call in calls[18 * n + 1:18 * (n + 1)]:
            call.operands[1] = calls[18 * n].operands[1]
    if shared == 1:  # The scale of the last chain differs, so no two rounds end alike.
        calls[-1].operands[1] = block.insert_arg(calls[0].operands[1].type, len(block.args))
    for arg in [arg for arg in block.args if not arg.uses]:
        block.erase_arg(arg)
    ir.entry_function(module).update_function_type()
    program = PlacedProgram(ir.print_generic(module), design)
    rows, everything = program.dispatches, tuple(range(len(program.dispatches)))
    assert len(next(iter(plan_images(program, small)))) == first + 18 * taken
    again = _reloads(_looped(program, rows, small), small)
    _, slices, _ = program.image_graph({everything: "atlas_image_0"})
    tiles = native.lower_placed_tiles(slices["atlas_image_0"], [])[0]
    virtual, abi = lower(tmp_path, tiles)
    timing = native.check_loop(tiles, image(tmp_path, virtual), abi)
    assert "loop" in abi and again
    assert sum(event["bytes"] for event in timing["dma"]) == again + sum(map(_bytes, program.image_ports(rows)))
    # The deploy takes these loads and no others, and each result once.
    dma, gate, result = timing["dma"], abi["inputs"][-1], abi["outputs"][-1]
    load, store = (next(event for event in dma if (event["op"], event["addr"]) == (op, port["address"]))
                   for op, port in (("load", gate), ("store", result)))
    assert moves_its_ports(abi, dma)
    for wrong in ([event for event in dma if (event["op"], event["addr"]) != ("load", gate["address"])],
                  [*dma, load | {"addr": gate["address"] + (1 << 24)}], [*dma, *[load] * 9], [*dma, store]):
        assert not moves_its_ports(abi, wrong)
    assert not moves_its_ports({key: abi[key] for key in ("inputs", "outputs")}, dma)


def test_a_refused_tail_goes_back_to_images_of_its_own(deployed, tmp_path, small, monkeypatch, capsys):
    """Where the compiler refuses a loop with its tails, the products stay a loop and the lanes run behind it."""
    from atlas_mlir import image_graph

    design, cases = deployed
    source, products = tmp_path / "lanes.mlir", 2 * 9 * 13
    source.write_text(_with_lanes(design, _grid(design, 2, 9, 13), SILU))
    program, compile_oot = PlacedProgram(source.read_text(), design), image_graph.compile_oot
    calls = len(program.dispatches)
    assert [*map(len, image_graph.plan_images(program, small))] == [calls]

    def compiler(root, path, *args, **kwargs):
        if len(PlacedProgram(path.read_text(), design).dispatches) == calls:
            raise RuntimeError("no room (budget=max-spills, limit=256, used=256)")
        return compile_oot(root, path, *args, **kwargs)

    monkeypatch.setattr(image_graph, "compile_oot", compiler)
    record = image_graph.link(source, tmp_path / "linked", design=design, design_path=SPEC,
                              context=cases[0]["source"].with_name("context.json"))
    assert "atlas_image_0 is cut again, the compiler refused it" in capsys.readouterr().err
    assert [len(group["indices"]) for group in record["groups"]] == [products, calls - products]


def test_a_refused_loop_loses_its_packs_and_then_its_tails(deployed):
    from atlas_mlir.image_graph import _recut, image_capacity

    design, cases = deployed
    pack = next(row for row in PlacedProgram(_chain(cases[0]), design).dispatches if row.mapping == "pack_fp8")
    text = _with_lanes(design, _grid(design, 2, 16, 8, pack=pack), SILU)
    program, planned = _planned(ir.parse(text), design)
    capacity, end = image_capacity(design), 272 + 6 * 32
    assert _spans(planned) == [[(0, end)]]
    plan = _recut(program, dict.fromkeys(planned, "loop"), {"loop"}, capacity)
    assert _spans(plan) == [[(0, 16)], [(16, end)]]
    packs, loop = plan
    plan = _recut(program, {packs: "packs", loop: "loop"}, {"loop"}, capacity)
    assert _spans(plan)[:2] == [[(0, 16)], [(16, 272)]] and sorted(i for image in plan for i in image) == [*range(end)]


def _packed_between(design, pack, rows, columns, depth, lanes=()):
    """A grid in which a PACK reads each result right behind its chain, the calls of the grid, and what is packed."""
    from merlin.compiler.placement import outlined

    module = ir.parse(_with_lanes(design, _grid(design, rows, columns, depth), lanes))
    block, placed, made = ir.entry_function(module).body.block, outlined.dispatches(module), []
    for value in list(block.last_op.operands):
        call = outlined.insert(module, [value], [placed[0].call.operands[0].type], pack.function.body.clone(), pack.attributes)
        block.insert_op_after(call, value.owner)
        made.append(call.results[0])
    block.last_op.operands = [*block.last_op.operands, *made]
    ir.entry_function(module).update_function_type()
    return module, [row.call for row in placed], made


@pytest.mark.parametrize("rows, columns", [(2, 16), (16, 2)])
def test_a_loop_packs_its_results_where_only_their_codes_leave(deployed, tmp_path, rows, columns):
    from atlas_mlir.image_graph import _loop_words, _looped, _ordered, _recut, image_capacity, order_by_product, plan_images
    from test_loop_image import image, lower, native

    design, cases = deployed
    capacity, products = image_capacity(design), rows * columns * 8
    pack = next(row for row in PlacedProgram(_chain(cases[0]), design).dispatches if row.mapping == "pack_fp8")

    def program_of(module):
        program = PlacedProgram(ir.print_generic(module), design)
        program, _ = _ordered(program, {tuple(order_by_product(program.dispatches, capacity)): "program"}, design)
        return program, _looped(program, program.dispatches, capacity)

    module, _, made = _packed_between(design, pack, rows, columns, 8)
    assert program_of(module)[1] is None  # a loop stores one result for each chain, and here the products leave too
    ir.entry_function(module).body.block.last_op.operands = made
    ir.entry_function(module).update_function_type()
    program, chains = program_of(module)
    loop, = plan_images(program, capacity)
    _, slices, _ = program.image_graph({loop: "atlas_image_0"})
    virtual, abi = lower(tmp_path, native.lower_placed_tiles(slices["atlas_image_0"], [])[0])
    words = len(image(tmp_path, virtual)) // 4
    assert "loop" in abi and words < _loop_words(program.dispatches, chains, capacity) < words * 1.4
    # If the compiler refuses this loop, the packs get images of their own.
    assert _spans(_recut(program, {loop: "loop"}, {"loop"}, capacity))[0] == [(0, products)]


def test_a_pack_far_from_the_scale_of_its_chain_stays_outside_the_loop(deployed):
    from atlas_mlir.image_graph import _looped, _ordered, image_capacity, order_by_product

    design, cases = deployed
    capacity = image_capacity(design)
    pack = next(row for row in PlacedProgram(_chain(cases[0]), design).dispatches if row.mapping == "pack_fp8")
    module, _, made = _packed_between(design, pack, 2, 16, 8, (("scale", 0, 0x3A80),))  # 2^-10, exponent code 117
    ir.entry_function(module).body.block.last_op.operands = made
    ir.entry_function(module).update_function_type()
    for code, joins in ((100, False), (101, True), (139, True), (140, False)):
        text, count = re.subn(r"dense<-?\d+> : tensor<1x1xi8>", f"dense<{(code + 128) % 256 - 128}> : tensor<1x1xi8>",
                              ir.print_generic(module))
        program = PlacedProgram(text, design)
        program, _ = _ordered(program, {tuple(order_by_product(program.dispatches, capacity)): "program"}, design)
        assert count and (_looped(program, program.dispatches, capacity) is not None) == joins, code


def test_a_loop_whose_packs_no_run_can_check_gives_them_back(deployed, tmp_path, capsys):
    """A lane that makes every code zero hides what the loop packs. Its packs then get images of their own."""
    from atlas_mlir.image_graph import link

    design, cases = deployed
    pack = next(row for row in PlacedProgram(_chain(cases[0]), design).dispatches if row.mapping == "pack_fp8")
    module, _, made = _packed_between(design, pack, 2, 16, 8, (("scale", 0, 0x3F80), ("scale", 1, 0x8000)))
    ir.entry_function(module).body.block.last_op.operands = made
    ir.entry_function(module).update_function_type()
    source = tmp_path / "packed.mlir"
    source.write_text(re.sub(r"dense<-?\d+> : tensor<1x1xi8>", "dense<127> : tensor<1x1xi8>", ir.print_generic(module)))
    record = link(source, tmp_path / "linked", design=design, design_path=SPEC,
                  context=cases[0]["source"].with_name("context.json"))
    assert "is cut again, the compiler refused it: " in (err := capsys.readouterr().err) and "no operands show" in err
    assert [len(group["indices"]) for group in record["groups"]] == [256, 96]
    # The launches are filled by the cycles that this check of the loop took.
    assert json.loads((tmp_path / "linked/atlas_image_0/compiled/abi.json").read_text())["loop"]["cycles"] > 0


def test_a_call_behind_a_chain_waits_until_a_chain_needs_it(deployed, tmp_path, monkeypatch):
    from atlas_mlir import image_graph
    from atlas_mlir.image_graph import _looped, _ordered, image_capacity, order_by_plan, order_by_product, plan_images
    from placed_text import rewrite

    design, cases = deployed
    pack = next(row for row in PlacedProgram(_chain(cases[0]), design).dispatches if row.mapping == "pack_fp8")
    # A straight-line image has room for a part of the program, and a launch for the words of the loop and the packs.
    capacity = dict(image_capacity(design), frame_bytes=1 << 18, imem_bytes=4 * 8000)

    def loops(program):
        return [image for image in plan_images(program, capacity)
                if _looped(program, [program.dispatches[i] for i in image], capacity)]

    text = ir.print_generic(_packed_between(design, pack, 2, 30, 8)[0])
    program = PlacedProgram(text, design)
    order = order_by_product(program.dispatches, capacity)
    assert order == [i for i in range(540) if i % 9 != 8] + list(range(8, 540, 9))
    assert not loops(program)
    plan, parsed, parse = {tuple(order): "program"}, [], ir.parse
    expected = rewrite(text, lambda module: order_by_plan(module, plan))
    with monkeypatch.context() as patch:
        patch.setattr(ir, "parse", lambda source, **options: parsed.append(source) or parse(source, **options))
        program, _ = _ordered(program, plan, design)
    assert not parsed and ir.print_generic(program.module) == expected != text  # The calls move without a new parse.
    assert loops(program) == [tuple(range(480))]
    assert order_by_product(program.dispatches, capacity) == list(range(540))

    def stop(_, slices):
        raise LookupError(max(sliced.count('"func.call"') for sliced in slices))

    source, context = tmp_path / "interface.mlir", tmp_path / "context.json"
    source.write_text(text)
    context.write_text("{}")
    with monkeypatch.context() as patch, pytest.raises(LookupError, match="^480$"):
        patch.setattr(image_graph, "_parallel", stop)
        patch.setattr(image_graph, "image_capacity", lambda *_: capacity)
        image_graph.link(source, tmp_path / "out", design=design, design_path=SPEC, context=context)

    def gathered(module):
        ir.entry_function(module).update_function_type()
        return order_by_product(PlacedProgram(ir.print_generic(module), design).dispatches, capacity)

    # The fourth chain reads the first PACK, so the calls that wait run before it.
    module, calls, made = _packed_between(design, pack, 1, 4, 2)
    calls[-2].operands[1] = made[0]
    assert gathered(module) == [0, 1, 3, 4, 6, 7, 2, 5, 8, 9, 10, 11]
    # The last two chains are a product of their own, so no call of the first product waits for them.
    module, calls, _ = _packed_between(design, pack, 1, 4, 2)
    block = ir.entry_function(module).body.block
    row = [block.insert_arg(block.args[0].type, len(block.args)) for _ in range(2)]
    for k, call in enumerate(calls[4:]):
        call.operands[0] = row[k % 2]
    assert gathered(module) == [0, 1, 3, 4, 2, 5, 6, 7, 9, 10, 8, 11]
    # One chain with other calls around it keeps its order.
    alone = PlacedProgram(_chain(cases[0]), design)
    assert order_by_product(alone.dispatches, capacity) == list(range(len(alone.dispatches)))


@pytest.mark.parametrize("host, separate, order", [
    ("", ["i32"], [0, 4, 1, 5, 2, 6, 3, 7]), ("%c = arith.constant 0 : i32", ["i32"], list(range(8))),
    ("", [], list(range(8)))], ids=["one run", "a host operation between", "no lane of its own"])
def test_the_calls_of_a_lane_with_its_own_images_run_together(host, separate, order):
    """Two products that each restore with a power of their own exponent. The powers stand between no other calls."""
    from atlas_mlir.image_graph import order_by_kind

    tile, cell = "tensor<32x32xbf16>", "tensor<1x1xi32>"
    types = {"tile": f"({tile}, {tile}) -> {tile}", "peak": f"({tile}) -> {cell}", "power": f"({cell}, {cell}) -> {tile}"}
    calls = [("tile", "%a, %b"), ("peak", "%0"), ("power", "%1, %1"), ("tile", "%0, %2"),
             ("tile", "%b, %a"), ("peak", "%4"), ("power", "%5, %5"), ("tile", "%4, %6")]
    lines = [f"%{n} = func.call @{name}({args}) : {types[name]}" for n, (name, args) in enumerate(calls)]
    module = ir.parse("\n".join([*(f"func.func private @{name}{typ}" for name, typ in types.items()),
                                 f"func.func @main(%a: {tile}, %b: {tile}) -> ({tile}, {tile}) {{", *lines[:4], host,
                                 *lines[4:], f"func.return %3, %7 : {tile}, {tile}", "}"]))
    functions = {op.sym_name.data: op for op in module.ops}
    rows = [SimpleNamespace(call=op, is_move=False, mapping=op.callee.string_value(), function=functions[op.callee.string_value()])
            for op in ir.entry_function(module).body.block.ops if op.name == "func.call"]
    assert order_by_kind(rows, {"separate_port_types": separate}) == order


def test_the_packs_of_a_gather_wait_for_it():
    """One PACK could run before the power of two that the other needs, but the gather takes both into its image."""
    from atlas_mlir.image_graph import _runs, order_by_kind

    tile, code, cell = "tensor<32x32xbf16>", "tensor<32x32xi8>", "tensor<1x1xi32>"
    types = {"peak": f"({tile}) -> {cell}", "power": f"({cell}) -> {tile}", "pack_fp8": f"({tile}) -> {code}",
             "gather": f"({code}, {code}) -> {code}"}
    calls = [("peak", "%a"), ("power", "%0"), ("pack_fp8", "%b"), ("pack_fp8", "%1"), ("gather", "%2, %3")]
    module = ir.parse("\n".join([*(f"func.func private @{name}{typ}" for name, typ in types.items()),
                                 f"func.func @main(%a: {tile}, %b: {tile}) -> {code} {{",
                                 *(f"%{n} = func.call @{name}({args}) : {types[name]}" for n, (name, args) in enumerate(calls)),
                                 f"func.return %4 : {code}", "}"]))
    functions = {op.sym_name.data: op for op in module.ops}
    rows = [SimpleNamespace(call=op, unit=0, is_move=name == "gather", mapping=name, function=functions[name])
            for op in ir.entry_function(module).body.block.ops if op.name == "func.call"
            for name in [op.callee.string_value()]]
    capacity = {"separate_port_types": ["i32"]}
    assert list(_runs(rows, capacity)) == [(0, 1), (1, 2), (2, 5)]
    assert order_by_kind(rows, capacity) == list(range(5))


def _named_rows(module):
    """The calls of a program as the planner reads them, each with the name of its function as its mapping."""
    functions = {op.sym_name.data: op for op in module.ops}
    return [SimpleNamespace(call=op, unit=0, is_move=name == "gather", is_elementwise=False, mapping=name,
                            function=functions[name])
            for op in ir.entry_function(module).body.block.ops if op.name == "func.call"
            for name in [op.callee.string_value()]]


def test_a_gather_is_judged_in_the_order_of_the_images(tmp_path, monkeypatch):
    """One PACK stands before the power of two that the other needs. It waits for the gather when images are planned."""
    from atlas_mlir import image_graph

    tile, code, cell = "tensor<32x32xbf16>", "tensor<32x32xi8>", "tensor<1x1xi32>"
    types = {"peak": f"({tile}) -> {cell}", "power": f"({cell}) -> {tile}", "pack_fp8": f"({tile}) -> {code}",
             "gather": f"({code}, {code}) -> {code}"}
    calls = [("pack_fp8", "%b"), ("peak", "%a"), ("power", "%1"), ("pack_fp8", "%2"), ("gather", "%0, %3")]
    source = tmp_path / "interface.mlir"
    source.write_text("\n".join([*(f"func.func private @{name}{typ}" for name, typ in types.items()),
                                 f"func.func @main(%a: {tile}, %b: {tile}) -> {code} {{",
                                 *(f"%{n} = func.call @{name}({args}) : {types[name]}" for n, (name, args) in enumerate(calls)),
                                 f"func.return %4 : {code}", "}"]))

    capacity = {"separate_port_types": ["i32"]}
    monkeypatch.setattr(image_graph, "dispatches", _named_rows)
    monkeypatch.setattr(image_graph, "image_capacity", lambda design: capacity)
    assert list(image_graph._runs(_named_rows(image_graph._to_plan(source)), capacity)) == [(0, 1), (1, 2), (2, 3), (3, 5)]
    assert list(image_graph._runs(_named_rows(image_graph._to_plan(source, capacity)), capacity)) == [(0, 1), (1, 2), (2, 5)]
    assert not image_graph.split_gathers(source, None)


def test_the_calls_take_the_order_by_kind_before_the_order_by_product(tmp_path, monkeypatch):
    """The exponent stands between two chains of one product. They come together only once it has left their run."""
    from atlas_mlir import image_graph

    tile, code, cell = "tensor<32x32xbf16>", "tensor<32x32xi8>", "tensor<1x1xi32>"
    types = {"mxu1_matmul": f"({code}, {code}) -> {tile}", "silu": f"({tile}) -> {tile}", "peak": f"({tile}) -> {cell}"}
    calls = [("mxu1_matmul", "%a, %b"), ("silu", "%0"), ("peak", "%x"), ("mxu1_matmul", "%a, %c")]
    source = tmp_path / "interface.mlir"
    source.write_text("\n".join([
        *(f"func.func private @{name}{typ}" for name, typ in types.items()),
        f"func.func @main(%a: {code}, %b: {code}, %c: {code}, %x: {tile}) -> ({tile}, {cell}, {tile}) {{",
        *(f"%{n} = func.call @{name}({args}) : {types[name]}" for n, (name, args) in enumerate(calls)),
        f"func.return %1, %2, %3 : {tile}, {cell}, {tile}", "}"]))
    monkeypatch.setattr(image_graph, "dispatches", _named_rows)
    planned = image_graph._to_plan(source, {"separate_port_types": ["i32"]})
    assert [row.mapping for row in _named_rows(planned)] == ["mxu1_matmul", "mxu1_matmul", "silu", "peak"]


def test_link_gathers_the_lanes_with_their_own_images(tmp_path, monkeypatch):
    """Two exponents that each make a power of two take one image for the exponents and one for the powers."""
    from atlas_mlir import image_graph
    from merlin.compiler.frontend import FrontendProgram
    from merlin.compiler.interface.functions import emit_function
    from merlin.compiler.pipeline import lower_prepared
    from merlin.oot.repository import forms
    from xdsl.dialects import builtin, func

    design = load_design(SPEC)
    tile, cell = builtin.TensorType(builtin.bf16, (32, 32)), builtin.TensorType(builtin.i32, (1, 1))
    body = func.FuncOp("forward", ([tile] * 2, [tile] * 2))
    ops, results = [], []
    for arg in body.args:
        *start, peak = emit_function(design, "peak_exponent", arg)
        *empty, power = emit_function(design, "power_of_two", *[peak.results[0]] * 2, shape=(32, 32))
        ops += [*start, peak, *empty, power]
        results.append(power.results[0])
    body.body.block.add_ops([*ops, func.ReturnOp(*results)])
    program = FrontendProgram.from_prepared_ir("powers", ir.print_generic(builtin.ModuleOp([body])))
    capability = SimpleNamespace(accepts=("dispatch_elementwise",), dispatch_schedules=())
    lowered = lower_prepared(program, [design], {"schema": "merlin.plan", "placement": {"automatic": {}}}, outlined=True,
                             supports_region=lambda region: forms.supports_region(capability, region))
    source, context = tmp_path / "interface.mlir", tmp_path / "context.json"
    source.write_text(lowered.text)
    context.write_text("{}")

    def stop(_, slices):
        raise LookupError([sliced.count('"func.call"') for sliced in slices])

    monkeypatch.setattr(image_graph, "_parallel", stop)
    with pytest.raises(LookupError) as found:
        image_graph.link(source, tmp_path / "out", design=design, design_path=SPEC, context=context)
    assert found.value.args[0] == [2, 2]


def test_a_product_waits_for_the_step_that_loads_its_columns_anyway(tmp_path, monkeypatch):
    """Two rows meet two columns, and a tile of the second row waits for the host. The first row could run a device
    step early, but then each step loads both columns, and no loop holds the product."""
    from atlas_mlir import image_graph
    from merlin.compiler.placement import outlined

    design = load_design(SPEC)
    module = ir.parse(_grid(design, 2, 2, 2))
    block = ir.entry_function(module).body.block
    chains = outlined.dispatches(module)
    early, tile = chains[0].call, chains[2].call.operands[0]
    first = early.clone()
    block.insert_op_before(first, early)
    host = arith.TruncFOp(first.results[0], tile.type)
    block.insert_op_before(host, early)
    tile.replace_all_uses_with(host.results[0])
    block.erase_arg(tile)
    ret = block.last_op
    ret.operands = [*ret.operands, *first.results]
    ir.entry_function(module).update_function_type()
    source, context = tmp_path / "interface.mlir", tmp_path / "context.json"
    source.write_text(ir.print_generic(module))
    context.write_text("{}")

    def stop(_, slices):
        raise LookupError(sorted(sliced.count('"func.call"') for sliced in slices))

    monkeypatch.setattr(image_graph, "_parallel", stop)
    with pytest.raises(LookupError) as found:
        image_graph.link(source, tmp_path / "out", design=design, design_path=SPEC, context=context)
    assert found.value.args[0] == [1, 8]


def test_a_pack_stays_with_what_makes_its_input(deployed):
    """Four packs lead a product of two rows and two columns. The input of the first two is made by a scale in front."""
    from atlas_mlir.image_graph import _products
    from merlin.compiler.placement import outlined

    design, cases = deployed
    rows = {row.mapping: row for row in PlacedProgram(_chain(cases[0]), design).dispatches}
    pack, scale = rows["pack_fp8"], rows["scale"]
    module = ir.parse(_grid(design, 2, 2, 2, pack=pack))

    def cuts():
        return [(first, end) for first, end, _ in _products(PlacedProgram(ir.print_generic(module), design).dispatches)]

    assert cuts() == [(0, 12)]
    first, second, *_ = [row.call for row in outlined.dispatches(module)]
    block = first.parent
    for call in (first, second):
        made = outlined.insert(module, [call.operands[0]], [call.operands[0].type], scale.function.body.clone(),
                               scale.attributes)
        block.insert_op_before(made, first)
        call.operands[0] = made.results[0]
    # The scales and their packs are one image, and the product takes the other two packs.
    assert cuts() == [(0, 4), (4, 14)]


def test_neighbouring_chains_split_k_to_load_each_tile_once(straight):
    from atlas_mlir.image_graph import _cuts, image_capacity, order_by_plan, plan_images
    from placed_text import rewrite

    design = load_design(SPEC)
    depth = 16
    text = _grid(design, 2, 2, depth)
    program = PlacedProgram(text, design)

    def traffic(calls, plan):
        ports = [program.image_ports([calls[i] for i in image]) for image in plan]
        return [[sum(v.type.element_type.bitwidth * 128 for v in side) for side in image] for image in ports]

    # One chain fills an image, so the plan in the order of capture loads each of the 64 operand tiles twice.
    capacity = _framed(image_capacity(design), 2 * depth + 4)
    cuts = _cuts(program, program.dispatches, capacity)
    assert traffic(program.dispatches, [range(a, b) for a, b in zip(cuts, cuts[1:])]) == [[32 * 1024, 2048]] * 4
    chains = {call: n // depth for n, call in enumerate(row.call for row in program.dispatches)}
    plan = plan_images(program, capacity)
    calls = program.dispatches
    # Planning leaves the program as it is. Its text in the order of the plan is a program of its own.
    assert ir.print_generic(program.module) == text and [row.call for row in calls] == list(chains)
    order = [i for image in plan for i in image]
    assert order != sorted(order) == list(range(len(chains)))
    placed = PlacedProgram(rewrite(text, lambda module: order_by_plan(module, plan)), design)
    reads = [[[v.index for v in row.call.operands[:2]] for row in rows] for rows in (placed.dispatches, calls)]
    assert reads[0] == [reads[1][i] for i in order]
    # Eight steps of all four chains, then seven, then one. Each tile is loaded once, and two cuts carry four partials.
    assert [len(image) for image in plan] == [32, 28, 4]
    assert traffic(calls, plan) == [[32 * 1024, 4 * 2048], [28 * 1024 + 4 * 2048, 4 * 2048], [4 * 1024 + 4 * 2048, 4 * 2048]]
    # Inside an image a chain stays in one piece, so its partial stays in the accumulator.
    for image in plan:
        order = [chains[calls[i].call] for i in image]
        assert order == sorted(order)
    ends = list(accumulate(map(len, plan), initial=0))
    placed.image_graph({tuple(range(a, b)): symbol for a, b, symbol in zip(ends, ends[1:], plan.values())})
    # Chains that share an image already stay in the order of capture.
    whole = PlacedProgram(text, design)
    assert list(plan_images(whole, image_capacity(design))) == [tuple(range(len(chains)))]
    assert ir.print_generic(whole.module) == text


def test_an_image_holds_only_what_the_compiler_can_spill(deployed, tmp_path, monkeypatch, straight):
    from atlas_mlir import image_graph

    design, cases = deployed
    # Four chains read 100 activation tiles in each of two rows and 100 weight tiles in each of two columns. The ports fit
    # one frame, but 300 tiles wait for a later chain, more than the registers and the spill window hold. The second column
    # walks K backwards here, so the chains are no rectangle that the compiler lowers as a loop.
    source = tmp_path / "turned.mlir"
    source.write_text(_grid(design, 2, 2, 100, turned=True))
    options = dict(design=design, design_path=SPEC, context=cases[0]["source"].with_name("context.json"))
    whole = {tuple(range(400)): "whole"}
    # The rule only estimates, so the compiler itself refuses the selection of a caller.
    with pytest.raises(RuntimeError, match=image_graph.TOO_LARGE):
        image_graph.link(source, tmp_path / "selected", selection=whole, **options)

    # The compiler takes each planned image at once. The split in K loads each of the 400 tiles once.
    source = tmp_path / "grid.mlir"
    source.write_text(_grid(design, 2, 2, 100))
    compiled, compile_oot = [], image_graph.compile_oot
    monkeypatch.setattr(image_graph, "compile_oot", lambda *a, **k: compiled.append(a[1]) or compile_oot(*a, **k))
    record = image_graph.link(source, tmp_path / "linked", **options)
    program = PlacedProgram((tmp_path / "linked/placed.mlir").read_text(), design)
    ports = [program.image_ports([program.dispatches[i] for i in group["indices"]])[0] for group in record["groups"]]
    assert len(compiled) == len(ports) == 2 and max(map(len, ports)) > image_graph.image_capacity(design)["row_input_slots"]
    assert sum(v.type.element_type.bitwidth == 8 for side in ports for v in side) == 400


def test_a_refused_image_is_halved_between_chains():
    from atlas_mlir.image_graph import _recut, image_capacity

    design = load_design(SPEC)
    program, capacity = PlacedProgram(_grid(design, 1, 4, 4), design), image_capacity(design)
    selection = {tuple(range(12)): "refused", tuple(range(12, 16)): "accepted"}

    def pieces(capacity):
        halves = _recut(program, selection, {"refused"}, capacity)
        assert [i for image in halves for i in image] == list(range(16)) and len(set(halves.values())) == len(halves)
        return list(map(len, halves))

    # The middle row of three chains of four lies inside the second one. A half that does not fit is cut again.
    assert pieces(capacity) == [4, 8, 4]
    assert pieces(_framed(capacity, 9)) == [4, 4, 4, 4]


@pytest.fixture
def refusing(deployed, tmp_path, monkeypatch):
    """Link a chain of ten calls with a compiler that refuses each image of more than `most` calls for `reason`."""
    from atlas_mlir import image_graph

    design, cases = deployed
    row = cases[0]
    chain = tmp_path / "chain.mlir"
    chain.write_text(_chain(row))
    options = dict(design=design, design_path=SPEC, context=row["source"].with_name("context.json"))
    capacity, compile_oot = image_graph.image_capacity(design), image_graph.compile_oot
    monkeypatch.setattr(image_graph, "image_capacity", lambda *_: _framed(capacity, 4))

    def compiler(root, path, *args, **kwargs):
        size = len(PlacedProgram(path.read_text(), design).dispatches)  # Images of one round compile at the same time.
        state.compiled.append(size)
        state.limits.add(kwargs["timeout_s"])
        if size > state.most:
            raise RuntimeError(state.reason)
        return compile_oot(root, path, *args, **kwargs)

    monkeypatch.setattr(image_graph, "compile_oot", compiler)
    state = SimpleNamespace(
        compiled=[], limits=set(), most=4, reason=None, link=lambda name, selection=None: image_graph.link(
            chain, tmp_path / name, selection=selection, **options))
    return state


# The planner reads the code of a refusal and never its sentence. Any counted budget is cut again.
REFUSALS = ("exit 1: error: no room (budget=max-spills, limit=256, used=256, requested=1) | Atlas compile error in slice.mlir",
            "a sentence that nobody has written yet (budget=program-words, limit=32768, used=40000)")


@pytest.mark.parametrize("reason", REFUSALS)
def test_a_refused_image_is_cut_and_only_its_halves_compile_again(refusing, tmp_path, reason):
    refusing.reason, compiled = reason, refusing.compiled
    record = refusing.link("linked")
    sizes = [len(group["indices"]) for group in record["groups"]]
    # The plan is an image of six and one of four. The one of four compiles once.
    assert sorted(compiled[:2]) == [4, 6] and sizes[-1] == 4 and sum(sizes) == 10
    assert sorted(compiled[2:]) == sorted(sizes[:-1]) and len(sizes) > 2
    assert sorted(path.name for path in (tmp_path / "linked").iterdir() if path.is_dir()) == [
        group["symbol"] for group in record["groups"]]


@pytest.mark.parametrize("reason", REFUSALS)
def test_a_selection_and_one_dispatch_keep_the_reason_of_the_compiler(refusing, reason):
    refusing.reason, compiled = reason, refusing.compiled
    with pytest.raises(RuntimeError, match=re.escape(refusing.reason)):
        refusing.link("own", {tuple(range(6)): "first", tuple(range(6, 10)): "last"})
    assert len(compiled) == 2
    refusing.most = 0
    with pytest.raises(RuntimeError, match=re.escape(refusing.reason)):
        refusing.link("single")
    assert min(compiled) == 1


def test_any_other_failure_keeps_the_reason_of_the_compiler(refusing):
    refusing.most, compiled = 0, refusing.compiled
    failures = ("timed out after 600s", "died with <Signals.SIGSEGV: 11>", "the record differs from its program",
                "spill rewrite work limit reached", "step budget 100 exhausted at block 0",
                "Atlas compile error in /(budget=ci, limit=1, used=1)/slice.mlir: result 0 differs from a replay")
    for n, reason in enumerate(failures):
        compiled.clear()
        refusing.reason = reason
        with pytest.raises(RuntimeError, match=re.escape(reason)):
            refusing.link(f"other-{n}")
        assert len(compiled) <= 2
    assert refusing.limits == {3600}  # The link hands its own limit to the compiler.


@pytest.mark.parametrize("key", ["frame_bytes", "frame_guard_bytes"])
def test_a_design_with_another_frame_than_the_native_compiler_is_refused(key):
    import copy

    from atlas_mlir.image_graph import image_capacity

    design = copy.deepcopy(load_design(SPEC))
    design.software["programming"]["image_capacity"][key] *= 2
    with pytest.raises(ValueError, match="disagree on the frame"):
        image_capacity(design)


def test_an_onchip_frame_ends_with_the_data_window(deployed, tmp_path, monkeypatch, straight):
    from atlas_mlir import image_graph
    from atlas_mlir.image_graph import CapacityError, _launches, image_capacity, link

    design, cases = deployed
    # The data window starts 256 KiB before the next MiB, which no frame may cross.
    assert image_capacity(design)["frame_bytes"] == 1 << 20 and image_capacity(design, True)["frame_bytes"] == 256 << 10
    context = json.loads(cases[0]["source"].with_name("context.json").read_text())
    (tmp_path / "context.json").write_text(json.dumps(context | {"atlas_placement": "onchip"}))
    source = tmp_path / "grid.mlir"
    source.write_text(_grid(design, 2, 2, 32))
    with pytest.raises(CapacityError, match="selected image whole exceeds image capacity"):
        link(source, tmp_path / "linked", design=design, design_path=SPEC, context=tmp_path / "context.json",
             selection={tuple(range(128)): "whole"})
    # A window that starts at such a multiple leaves room for a whole frame. An on-chip launch still holds one image.
    monkeypatch.setattr(image_graph, "SOC", SimpleNamespace(memory_region=lambda _: SimpleNamespace(base=3 << 20)))
    # Its loops keep to the frame and the spill window of straight code, since the data takes the VMEM banks above.
    capacity = image_capacity(design)
    assert image_capacity(design, True) == capacity | {
        "imem_bytes": 0, "loop_spill_bytes": capacity["spill_bytes"], "loop_frame_bytes": capacity["frame_bytes"]}
    assert capacity["loop_spill_bytes"] > capacity["spill_bytes"] and capacity["loop_frame_bytes"] > 1 << 30
    program, images = PlacedProgram(source.read_text(), design), [range(64), range(64, 128)]
    assert [_launches(program, images, image_capacity(design, onchip)) for onchip in (False, True)] == [1, 2]


def test_a_loop_in_ddr_takes_more_tiles_and_ports_than_straight_code():
    from atlas_mlir.image_graph import _looped, image_capacity

    design = load_design(SPEC)
    ddr = image_capacity(design)

    def looped(rows, columns, steps, **bounds):
        program = PlacedProgram(_grid(design, rows, columns, steps), design)
        return _looped(program, program.dispatches, ddr | bounds) is not None

    # Two held lines of 150 tiles need more than the spill window of straight code.
    assert looped(2, 2, 150) and not looped(2, 2, 150, loop_spill_bytes=ddr["spill_bytes"])
    # Ten lines of 110 tiles are more than one frame, of which two lines are held.
    assert looped(2, 8, 110) and not looped(2, 8, 110, loop_frame_bytes=ddr["frame_bytes"])
    # Two FP8 tiles share a slot, the starts of the ranges may leave two empty, and each of the 16 results takes one.
    frame = (550 + 2 + 16) * ddr["slot_bytes"] + ddr["frame_guard_bytes"]
    assert looped(2, 8, 110, loop_frame_bytes=frame) and not looped(2, 8, 110, loop_frame_bytes=frame - 1)
    # The words of the loop fit one launch, and its blocks the work limit of the timing check.
    assert not looped(2, 2, 150, imem_bytes=16384) and looped(2, 2, 150, imem_bytes=0)
    most = ddr["block_words"] // 28
    assert looped(2, 2, most) and not looped(2, 2, most + 1)


@pytest.mark.parametrize("columns, changes, loops", [
    (60, None, True),       # all rounds of the loop share one end
    (90, None, True),
    (60, "row", True),      # each held line has a scale of its own, which stays from round to round
    (60, "column", True),   # the scale changes from round to round, and each round has its own end
    (60, "last", True),     # one round that differs is enough
    (40, None, False),      # the ports fit the indexed windows, so the compiler writes straight code
])
def test_the_planner_counts_the_ends_that_the_compiler_makes(deployed, tmp_path, monkeypatch, columns, changes, loops):
    """Two rows meet the columns, and a scale ends each chain."""
    from atlas_mlir import image_graph
    from atlas_mlir.image_graph import _ends, _looped, _shared, image_capacity
    from merlin.compiler.placement import outlined
    from test_loop_image import image, lower, native
    from xdsl.dialects.builtin import IntegerAttr

    design, cases = deployed
    scale = next(row for row in PlacedProgram(_chain(cases[0]), design).dispatches if row.mapping == "scale")
    module = ir.parse(_grid(design, 2, columns, 3))
    block = ir.entry_function(module).body.block
    outputs = []
    for n, value in enumerate(block.last_op.operands):
        column, row = divmod(n, 2)
        body = scale.function.body.clone()
        literal = next(op for op in body.walk() if isinstance(op, arith.ConstantOp))
        bits = 0x3A80 + {None: 0, "row": row, "column": column, "last": column == columns - 1}[changes]
        literal.properties["value"] = IntegerAttr(bits, literal.value.type)
        call = outlined.insert(module, [value], [value.type], body, scale.attributes)
        block.insert_op_after(call, value.owner)
        outputs.extend(call.results)
    block.last_op.operands = outputs
    program, capacity = PlacedProgram(ir.print_generic(module), design), image_capacity(design)
    everything = tuple(range(len(program.dispatches)))
    _, slices, _ = program.image_graph({everything: "atlas_image_0"})
    virtual, abi = lower(tmp_path, native.lower_placed_tiles(slices["atlas_image_0"], [])[0])
    words = len(image(tmp_path, virtual)) // 4
    chains = _looped(program, program.dispatches, capacity)
    assert ("loop" in abi) == loops and chains
    if loops:  # each ending stores the results of the two held lines
        ends, _ = _ends(chains, capacity)
        assert virtual.count('"atlas.virtual_dma_store_bf16"') == 2 * len(_shared(ends, chains, capacity))
    # A launch with room for four fifths of the words is too small, and one with room for 1.6 times the words is not.
    room = [dict(capacity, imem_bytes=4 * (words * part // 10)) for part in (8, 16)]
    assert [_looped(program, program.dispatches, size) is not None for size in room] == [False, True]
    monkeypatch.setattr(image_graph, "LOOP_CALLS", len(everything) - 1)
    assert _looped(program, program.dispatches, capacity) is None


def test_the_planner_counts_the_tiles_that_the_ends_of_a_loop_load(tmp_path):
    """Eight rows meet 24 columns, and a gate with a tile of its own ends each chain, behind six lanes."""
    from atlas_mlir.image_graph import _loop_words, _looped, image_capacity
    from test_loop_image import image, lower, native

    design = load_design(SPEC)
    program = PlacedProgram(_with_lanes(design, _grid(design, 8, 24, 4), (*SILU, ("scale", 6, "port"))), design)
    rows, capacity = program.dispatches, image_capacity(design)
    _, slices, _ = program.image_graph({tuple(range(len(rows))): "atlas_image_0"})
    virtual, abi = lower(tmp_path, native.lower_placed_tiles(slices["atlas_image_0"], [])[0])
    words = len(image(tmp_path, virtual)) // 4
    assert "loop" in abi and words < _loop_words(rows, _looped(program, rows, capacity), capacity) < words * 1.4


@pytest.mark.parametrize("trouble", [None, "form", "name", "room", "bound", "native", "crash", "fault"])
def test_a_loop_loads_its_tiles_line_by_line_or_one_by_one(deployed, tmp_path, monkeypatch, capsys, trouble):
    """The step with the loop of short loads, and the loop without loads into slots where that step or the slots cannot
    serve. A crash or a failure of the step itself stops the compile."""
    import subprocess
    import sys
    from atlas_mlir.toolchain import bin_dir
    from merlin.runtime.device_image import load_image
    sys.path.insert(0, str(ROOT / "tools"))
    import compile as image_compiler

    design, cases = deployed
    # The program with the name of the load has too few steps for loads into slots.
    program = PlacedProgram(_grid(design, *((3, 14, 11) if trouble == "name" else (2, 9, 24))), design)
    _, slices, _ = program.image_graph({tuple(range(len(program.dispatches))): "atlas_image_0"})
    source = slices["atlas_image_0"]
    if trouble == "name":
        source = source.replace('"forward"', '"atlas.virtual_dma_load_slot"')
        assert source != slices["atlas_image_0"]
    run, output, steps = subprocess.run, subprocess.check_output, []

    def lowered(command, **options):
        if Path(command[0]).name != "atlas-opt":
            return run(command, **options)
        step = command[1] if command[1] == "--load-atlas-lines" else command[-1]
        slots = "virtual_dma_load_slot\"(" in Path(options["cwd"], "optimized.mlir").read_text() if step == "machine.mlir" else False
        steps.append(step)
        if step == "--load-atlas-lines" and trouble == "fault" or slots and trouble in ("native", "crash"):
            return subprocess.CompletedProcess(command, -6 if trouble == "crash" else 1, stderr="1:1: error: no register\n")
        result = run(command, **options)
        if step == "--load-atlas-lines" and trouble == "form":
            text = Path(options["cwd"], "machine.mlir").read_text()
            Path(options["cwd"], "lines.mlir").write_text(
                text.replace("module attributes {", 'module attributes {atlas.line_loads_kept = "another form", ', 1))
        return result

    def emitted(command, **options):
        code = output(command, **options)
        big = trouble == "room" and "--raw-le32" in command and steps[-1] == "--load-atlas-lines"
        return code.ljust((1 << 17) + 4, b"\0") if big else code

    monkeypatch.setattr(subprocess, "run", lowered)
    monkeypatch.setattr(subprocess, "check_output", emitted)
    if trouble == "bound":
        monkeypatch.setattr(image_compiler, "LINE_LOADED_BYTES", 9 * 24 * 1024 - 1)
    (tmp_path / "slice.mlir").write_text(source)
    calls = []
    for name in ("check_loop", "check_rounds"):
        def called(*args, name=name, check=getattr(image_compiler, name)):
            calls.append(name)
            return check(*args)
        monkeypatch.setattr(image_compiler, name, called)
    compiled = lambda: image_compiler.compile_image(
        tmp_path / "slice.mlir", cases[0]["source"].with_name("context.json"), tmp_path / "image", bin_dir())
    if trouble in ("crash", "fault"):
        with pytest.raises(subprocess.CalledProcessError):
            compiled()
        assert not (tmp_path / "image").exists() and "no register" in capsys.readouterr().err
        return
    compiled()
    assert "no register" not in capsys.readouterr().err  # A refusal that the next form of the loop answers is no error.
    image = load_image(tmp_path / "image/compile.json", design)
    machine = (tmp_path / "image/machine.mlir").read_text()
    assert calls == ["check_loop"] + ["check_rounds"] * (not trouble)  # each on the words that the image keeps
    why = {"form": "another form", "room": "instruction memory", "native": "slots: no register", "bound": "more passes"}
    assert why[trouble] in image.record["loop_fallback"] if trouble in why else "loop_fallback" not in image.record
    assert image.abi["loop"].get("streamed_transfer_bytes") == (None if trouble else 32) and "dma_slot_load" not in machine
    assert ("load-atlas-lines" in image.record["passes"]) == (not trouble)


def test_a_wrong_loop_behind_a_refused_one_stops_the_link(deployed, tmp_path, monkeypatch):
    """The planner cuts an image again only for its last refusal, and not for one that the compiler has answered or for a
    folder with the name of a code."""
    from atlas_mlir.image_graph import link
    from atlas_mlir.toolchain import bin_dir

    design, cases = deployed
    tools, source, base = tmp_path / "bin", tmp_path / "program.mlir", 0x90000000 - (1 << 32)
    tools.mkdir()
    (tools / "atlas-emit").symlink_to(bin_dir() / "atlas-emit")
    # The loop with loads into slots finds no registers, and the plain one loads its first tile in place of the second.
    (tools / "atlas-opt").write_text(f"""#!/bin/sh
for last; do :; done
if [ "$last" = machine.mlir ]; then
  if grep -q '"atlas.virtual_dma_load_slot"(' optimized.mlir; then
    echo "1:1: error: no registers (budget=working-registers, limit=16, used=17)" >&2
    exit 1
  fi
  sed -i 's/constant {base + 1024} : i32/constant {base} : i32/' optimized.mlir
fi
exec '{bin_dir()}/atlas-opt' "$@"
""")
    (tools / "atlas-opt").chmod(0o755)
    monkeypatch.setenv("ATLAS_OOT_BIN_DIR", str(tools))
    source.write_text(_grid(design, 2, 9, 24))
    with pytest.raises(RuntimeError, match="differs from a replay of its placed tiles"):
        link(source, tmp_path / "(budget=ci, limit=1, used=1)", design=design, design_path=SPEC,
             context=cases[0]["source"].with_name("context.json"))


@pytest.mark.parametrize("trouble, reason", [
    (None, None), ("loop", None), ("onchip", None), ("room", "exceed the instruction memory"),
    ("before", "the words before the calls: a refusal"), ("after", "the words with calls: a refusal"),
    ("result", "computes something else"), ("memory", r"\(budget=imem-bytes, limit=4, used=\d+\)$"),
])
def test_transfers_in_straight_code_become_calls(deployed, tmp_path, monkeypatch, trouble, reason):
    """An image keeps its words where the calls do not fit, and its record says why. A refused run stops the build."""
    import subprocess
    import sys
    from atlas_mlir.toolchain import bin_dir
    from merlin.runtime.device_image import load_image
    sys.path.insert(0, str(ROOT / "tools"))
    import check_compiled_tile
    import compile as image_compiler

    design, cases = deployed
    grid = _grid(design, *((2, 9, 24) if trouble == "loop" else (2, 2, 8)))
    program = PlacedProgram(grid, design)
    _, slices, _ = program.image_graph({tuple(range(len(program.dispatches))): "atlas_image_0"})
    context = json.loads(cases[0]["source"].with_name("context.json").read_text())
    if trouble == "onchip":
        context["atlas_placement"] = "onchip"
    (tmp_path / "context.json").write_text(json.dumps(context))
    call_blocks = image_compiler.call_blocks
    if trouble == "room":
        monkeypatch.setattr(image_compiler, "call_blocks", lambda *args: (bytes((1 << 17) + 4), *call_blocks(*args)[1:]))
    elif trouble == "memory":
        monkeypatch.setattr(image_compiler.TileABI, "imem_bytes", property(lambda _: 4, lambda *_: None), raising=False)
    elif trouble in ("before", "after", "result"):
        execute, strict = check_compiled_tile._execute_penguin, []

        def run(*args, **options):
            """The strict runs are of the words without transfers, those before the calls, and those with calls."""
            strict.append(options.get("strict", False))
            if (trouble, sum(strict)) in (("before", 2), ("after", 3)):
                raise check_compiled_tile.Refused("a refusal")
            tiles, timing = execute(*args, **options)
            return ([bytes(len(tile)) for tile in tiles] if sum(strict) == 3 else tiles), timing
        monkeypatch.setattr(check_compiled_tile, "_execute_penguin", run)
    (tmp_path / "slice.mlir").write_text(slices["atlas_image_0"])
    build = partial(image_compiler.compile_image, tmp_path / "slice.mlir", tmp_path / "context.json", tmp_path / "image",
                    bin_dir())
    if trouble in ("before", "after", "result", "memory"):
        with pytest.raises(ValueError, match=reason):
            build()
        assert not (tmp_path / "image").exists()
        return
    build()
    image = load_image(tmp_path / "image/compile.json", design)
    record, called = image.record, image.record.get("transfer_calls")
    assert ("loop" in image.abi) == (trouble == "loop") and bool(called) == (trouble in (None, "loop"))
    assert reason in record["transfer_calls_kept"] if reason else "transfer_calls_kept" not in record
    before = subprocess.check_output([bin_dir() / "atlas-emit", "--raw-le32", tmp_path / "image/machine.mlir"])
    words = image_compiler.decode_image(design, image.code)
    names, linked = [name for name, _ in words], sum(name == "JAL" and row["rd"] > 0 for name, row in words)
    assert record["device_image"]["instruction_counts"] == {name: names.count(name) for name in sorted(set(names))}
    if called:
        assert called["words_before"] == len(before) // 4 and called["calls"] == linked > 0
        assert names.count("JALR") == len(called["routines"])
    else:
        assert image.code == before


def test_uneven_images_share_one_scale_load_per_image(deployed, tmp_path):
    from atlas_mlir.image_graph import image_capacity, link, plan_images
    from merlin.compiler.placement import outlined
    sys.path.insert(0, str(ROOT / "tools"))
    from check_delay_floors import decode_image

    design, cases = deployed
    row = cases[0]
    module = ir.parse((row["root"] / "linked/atlas_image_0/slice.mlir").read_text())
    entry = ir.entry_function(module)
    block = entry.body.block
    chain = outlined.dispatches(module)
    ret = block.last_op
    outputs = list(ret.operands)
    # Give each chain a fresh activation and the same weight, bias, and scale.
    for _ in range(20):
        mapped = {block.args[0]: block.insert_arg(block.args[0].type, len(block.args))}
        for step in chain:
            args = [mapped.get(v, v) for v in step.call.operands]
            call = outlined.insert(module, args, step.call.result_types, step.function.body.clone(), step.attributes)
            block.insert_op_before(call, ret)
            mapped.update(zip(step.call.results, call.results, strict=True))
        outputs.append(mapped[ret.operands[0]])
    ret.operands = outputs
    entry.update_function_type()
    program = PlacedProgram(ir.print_generic(module), design)
    selection = plan_images(program, _framed(image_capacity(design), 28))
    source = tmp_path / "chains.mlir"
    source.write_text(ir.print_generic(program.module))
    assert list(map(len, selection)) == [13 * len(chain), 8 * len(chain)]
    link(source, tmp_path, design=design, design_path=SPEC, selection=selection,
         context=row["source"].with_name("context.json"))
    for symbol, count in zip(selection.values(), (13, 8), strict=True):
        record = json.loads((tmp_path / symbol / "compiled/compile.json").read_text())
        factors = record["physical_scale_immediates"]
        assert len(factors) == count and len({v["load_word"] for v in factors.values()}) == 1
        # They name words of the image with calls.
        words = decode_image(design, (tmp_path / symbol / "compiled/program.bin").read_bytes())
        assert record["transfer_calls"]["calls"] and all(
            (words[v["word"]][0], words[v["load_word"]][0]) == ("VMUL_BF16", "VLI_ALL") for v in factors.values())
        counts = record["device_image"]["instruction_counts"]
        assert counts["VLI_ALL"] == 2  # One scale and one padding value for the shared bias.
        assert counts["VREDMAX_BF16"] == 2


def test_padding_constant_stays_in_each_host_region():
    from atlas_mlir.image_graph import localize_scalars
    from placed_text import rewrite

    text = """builtin.module {
      func.func private @device(tensor<32xbf16>) -> tensor<32xbf16>
      func.func @forward() -> tensor<32xbf16> {
        %c = arith.constant 0.0 : bf16
        %a = "tensor.splat"(%c) : (bf16) -> tensor<32xbf16>
        %b = func.call @device(%a) : (tensor<32xbf16>) -> tensor<32xbf16>
        %d = "tensor.splat"(%c) : (bf16) -> tensor<32xbf16>
        func.return %d : tensor<32xbf16>
      }
    }"""
    result = rewrite(text, localize_scalars)
    first, lhs, _, second, rhs, _ = ir.entry_function(ir.parse(result)).body.block.ops
    assert lhs.operands[0].owner is first and rhs.operands[0].owner is second
    assert first.properties == second.properties
    assert rewrite(result, localize_scalars) == result


@pytest.mark.parametrize("kind", ["func.call", "tensor.splat"])
def test_a_plan_with_exchanged_operands_is_refused(tmp_path, monkeypatch, kind):
    from atlas_mlir import image_graph

    source = tmp_path / "interface.mlir"
    source.write_text("""
      func.func private @device(tensor<32xbf16>) -> tensor<32xbf16>
      func.func @forward(%a: tensor<32xbf16>, %b: tensor<32xbf16>)
          -> (tensor<32xbf16>, tensor<32xbf16>, tensor<32xbf16>, tensor<32xbf16>) {
        %low = arith.constant -1.0 : bf16
        %high = arith.constant 1.0 : bf16
        %0 = func.call @device(%a) : (tensor<32xbf16>) -> tensor<32xbf16>
        %1 = func.call @device(%b) : (tensor<32xbf16>) -> tensor<32xbf16>
        %2 = "tensor.splat"(%low) : (bf16) -> tensor<32xbf16>
        %3 = "tensor.splat"(%high) : (bf16) -> tensor<32xbf16>
        func.return %0, %1, %2, %3 : tensor<32xbf16>, tensor<32xbf16>, tensor<32xbf16>, tensor<32xbf16>
      }""")
    monkeypatch.setattr(image_graph, "dispatches", _named_rows)
    image_graph._to_plan(source)
    right = image_graph.localize_scalars

    def wrong(module):
        changed = right(module)
        a, b = [op for op in ir.entry_function(module).body.block.ops if op.name == kind]
        a.operands[0], b.operands[0] = b.operands[0], a.operands[0]
        return changed

    monkeypatch.setattr(image_graph, "localize_scalars", wrong)
    with pytest.raises(ValueError, match="reads other values than in the lowered program"):
        image_graph._to_plan(source)


def test_images_in_another_order_keep_the_operands_of_their_calls(monkeypatch):
    from atlas_mlir import image_graph

    right, tile = image_graph.order_by_plan, "tensor<32xbf16>"

    def program():
        module = ir.parse(f"""
          func.func private @device({tile}) -> {tile}
          func.func @forward(%a: {tile}, %b: {tile}) -> ({tile}, {tile}) {{
            %0 = func.call @device(%a) : ({tile}) -> {tile}
            %1 = func.call @device(%b) : ({tile}) -> {tile}
            func.return %0, %1 : {tile}, {tile}
          }}""")
        return SimpleNamespace(module=module, dispatches=_named_rows(module))

    def wrong(module, plan):
        right(module, plan)
        a, b = [row.call for row in _named_rows(module)]
        a.operands[0], b.operands[0] = b.operands[0], a.operands[0]

    monkeypatch.setattr(image_graph, "dispatches", _named_rows)
    monkeypatch.setattr(image_graph, "PlacedProgram", lambda module, design: module)
    assert image_graph._ordered(program(), {(1, 0): "image"}, None)[1] == {(0, 1): "image"}
    monkeypatch.setattr(image_graph, "order_by_plan", wrong)
    with pytest.raises(ValueError, match="reads other values than in the lowered program"):
        image_graph._ordered(program(), {(1, 0): "image"}, None)


def test_fixtures_must_compile_to_one_program(tmp_path):
    from atlas_mlir.deploy import Refusal, same_program

    def kit(name, image, host, wiring="graph"):
        path = tmp_path / name / "kit/application"
        path.mkdir(parents=True)
        graph = {"graph_sha256": wiring,
                 "images": [{"symbol": "atlas_image_0", "compile_sha256": image, "input_sha256": "input"}],
                 "host_regions": {"__merlin_host_0": {"rv64_sha256": host, "native_sha256": name}}}
        (path / "image-graph.json").write_text(json.dumps(graph))
        return tmp_path / name

    same_program(kit("first", "image", "host"), kit("same", "image", "host"), 1)
    with pytest.raises(Refusal, match="fixture 1 compiles to another program than fixture 0: image atlas_image_0"):
        same_program(tmp_path / "first", kit("baked image", "other", "host"), 1)
    with pytest.raises(Refusal, match="fixture 1 .* fixture 0: host object __merlin_host_0"):
        same_program(tmp_path / "first", kit("baked host", "image", "other"), 1)
    with pytest.raises(Refusal, match="fixture 1 .* fixture 0: graph$"):
        same_program(tmp_path / "first", kit("swapped operands", "image", "host", "other"), 1)


def test_a_refused_loop_becomes_the_straight_plan(deployed, tmp_path, capsys, monkeypatch):
    from atlas_mlir import image_graph

    design, cases = deployed
    capacity, compile_oot = image_graph.image_capacity(design), image_graph.compile_oot
    # Two rows are held over sixteen columns. Straight code walks K outermost, so its images list the calls in another
    # order, and it moves fewer bytes than cuts between the chains.
    source = tmp_path / "loop.mlir"
    source.write_text(_grid(design, 2, 16, 32))
    program = PlacedProgram(source.read_text(), design)
    loop, = image_graph.plan_images(program, capacity)
    with monkeypatch.context() as patch:
        patch.setattr(image_graph, "HELD_LINES", 0)
        straight = list(image_graph.plan_images(program, capacity))
    assert len(straight) > 1 and [i for image in straight for i in image] != list(loop)
    assert list(image_graph._recut(program, {loop: "refused"}, {"refused"}, capacity)) == straight

    def compiler(root, path, out, **kwargs):
        if len(PlacedProgram(path.read_text(), design).dispatches) == len(loop):
            raise RuntimeError("no registers (budget=working-registers, limit=16, used=17)")
        record = compile_oot(root, path, out, **kwargs)
        assert "transfer_calls_kept" not in record
        (out / "compile.json").write_text(json.dumps({**record, "transfer_calls_kept": "the\nreason"}))
        return record

    monkeypatch.setattr(image_graph, "compile_oot", compiler)
    record = image_graph.link(source, tmp_path / "linked", design=design, design_path=SPEC,
                              context=cases[0]["source"].with_name("context.json"))
    lines = capsys.readouterr().err.splitlines()
    assert [f"{group['symbol']} moves its blocks without calls: the reason" in lines for group in record["groups"]] == [
        True] * len(straight)
    assert [len(group["indices"]) for group in record["groups"]] == list(map(len, straight))
    assert [i for group in record["groups"] for i in group["indices"]] == list(loop)


def test_a_loop_that_the_compiler_refuses_is_cut_into_images_that_it_takes(deployed, tmp_path, capsys, monkeypatch):
    from atlas_mlir import image_graph
    from atlas_mlir.image_graph import image_capacity, link, plan_images
    from merlin.runtime.device_image import load_image

    design, cases = deployed
    options = dict(design=design, design_path=SPEC, context=cases[0]["source"].with_name("context.json"))
    pack = next(row for row in PlacedProgram(_chain(cases[0]), design).dispatches if row.mapping == "pack_fp8")
    # Nine packed rows meet eight columns. The plan is one loop that holds the columns, and a pack of column halves
    # keeps registers for its copy loop, so the compiler has too few for eight held lines.
    source = tmp_path / "packed.mlir"
    source.write_text(_grid(design, 9, 8, 30, pack=pack))
    assert len(plan_images(PlacedProgram(source.read_text(), design), image_capacity(design))) == 1
    with monkeypatch.context() as patch:
        patch.setattr(image_graph, "pack_dense_rows", lambda module: False)
        record = link(source, tmp_path / "packed", **options)
    assert "atlas_image_0 is cut again, the compiler refused it" in capsys.readouterr().err
    assert len(record["groups"]) > 1
    assert [i for group in record["groups"] for i in group["indices"]] == list(range(9 * 30 + 9 * 8 * 30))
    # Packs of dense rows have no copy loop, and the compiler takes the plan.
    assert len(link(source, tmp_path / "dense", **options)["groups"]) == 1
    assert "cut again" not in capsys.readouterr().err

    # One plain tile at the end of each packed row leaves the row without one stride, so the image is straight-line code.
    source = tmp_path / "mixed.mlir"
    source.write_text(_grid(design, 1, 2, 70, pack=pack, plain=1))
    record = link(source, tmp_path / "mixed", **options)
    assert "cut again" not in capsys.readouterr().err
    for group in record["groups"]:
        assert "loop" not in load_image(tmp_path / "mixed" / group["symbol"] / "compiled/compile.json", design).abi


@pytest.mark.parametrize("rows, columns", [(27, 2), (3, 30)])
def test_the_planner_counts_the_packs_that_the_compiler_makes(deployed, tmp_path, rows, columns):
    """A loop streams 27 packed rows with one pack for each K step, and holds 3 with one for each tile."""
    from atlas_mlir.image_graph import _looped, image_capacity
    from test_loop_image import image, lower, native

    design, cases = deployed
    pack = next(row for row in PlacedProgram(_chain(cases[0]), design).dispatches if row.mapping == "pack_fp8")
    program, capacity = PlacedProgram(_grid(design, rows, columns, 5, pack=pack), design), image_capacity(design)
    _, slices, _ = program.image_graph({tuple(range(len(program.dispatches))): "atlas_image_0"})
    virtual, abi = lower(tmp_path, native.lower_placed_tiles(slices["atlas_image_0"], [])[0])
    words = len(image(tmp_path, virtual)) // 4
    room = [dict(capacity, imem_bytes=4 * (words * part // 10)) for part in (8, 16)]
    assert "loop" in abi
    assert [_looped(program, program.dispatches, size) is not None for size in room] == [False, True]


@pytest.mark.parametrize("chains", [(1,) * 12, (3, 20, 1), (12,) * 10, (510,), (1,) * 255])
def test_an_exponent_image_that_fills_its_frame_fits_the_instruction_memory(deployed, tmp_path, chains):
    from atlas_mlir import image_graph as graph
    from atlas_mlir_native.virtual_quantizer import peaks
    from test_loop_image import image

    capacity = graph.image_capacity(deployed[0])
    room = (capacity["frame_bytes"] - capacity["frame_guard_bytes"]) // capacity["slot_bytes"]
    assert room == 511  # A tile and a chain take a port each, so 255 chains of one tile have the most words.
    text, _ = peaks("forward", 0x90000000, chains, 0)
    words = len(image(tmp_path, text)) // 4
    assert 4 * words <= capacity["imem_bytes"]
    rows = [SimpleNamespace(mapping="peak_exponent", call=SimpleNamespace(operands=[None] * (1 + (tile > 0))))
            for tiles in chains for tile in range(tiles)]
    assert abs(graph._exponent_words(rows) - words) <= words // 25


@pytest.mark.parametrize("mapping, tiles, reads", [
    ("power_of_two", 0, [(0, 1), (2, 3), (4, 5), (4, 6)]), ("power_of_two", 0, [(0, n + 1) for n in range(16)]),
    ("pack_scaled", 24, [(n, 24 + n // 4) for n in range(24)]), ("pack_scaled", 1, [(0, 1), (0, 2), (0, 3)]),
    ("pack_scaled", 210, [(n, 210 + n // 14) for n in range(210)]), ("pack_scaled", 4, [(n % 4, 4 + n // 4) for n in range(240)])])
def test_the_planner_estimates_the_words_of_powers_and_live_packs(tmp_path, mapping, tiles, reads):
    from atlas_mlir import image_graph as graph
    from atlas_mlir_native.virtual_quantizer import packs, powers
    from test_loop_image import image

    base, ports = 0x90000000, 1 + max(max(row) for row in reads)
    made = (packs("forward", base, ["bf16"] * tiles + ["i32"] * (ports - tiles), reads) if tiles
            else powers("forward", base, ports, reads))
    rows = [SimpleNamespace(mapping=mapping, call=SimpleNamespace(operands=row)) for row in reads]
    assert graph._exponent_words(rows) == pytest.approx(len(image(tmp_path, made[0])) // 4, rel=0.08)


def test_the_planner_streams_packed_rows_only_where_each_k_step_packs_alike(deployed):
    from atlas_mlir.image_graph import DENSE_ROWS, _looped, image_capacity

    design, cases = deployed
    pack = next(row for row in PlacedProgram(_chain(cases[0]), design).dispatches if row.mapping == "pack_fp8")

    def looped(rows, columns, change):
        """Whether a loop takes the grid when the packs of its second row are changed."""
        program = PlacedProgram(_grid(design, rows, columns, 30, pack=pack), design)
        for row in [row for row in program.dispatches if row.mapping == "pack_fp8"][30:60]:
            change(row)
        return _looped(program, program.dispatches, image_capacity(design)) is not None

    def scale(row):
        code = row.elementwise().scale_code
        literal = next(op for op in row.function.body.block.ops if isinstance(op, arith.ConstantOp))
        literal.properties["value"] = DenseIntOrFPElementsAttr.from_list(literal.value.type, [code + 1])
        assert row.elementwise().scale_code != code

    def dense(row):
        row.function.attributes[DENSE_ROWS] = UnitAttr()

    assert [looped(3, 2, change) for change in (lambda row: None, scale, dense)] == [True, False, False]
    assert looped(2, 3, scale)


def test_a_loop_whose_words_differ_from_its_tiles_ends_its_compile(deployed, tmp_path, monkeypatch):
    """The words of a loop have no static proof, so the image compiler runs them against a replay of the tiles."""
    import sys

    from atlas_mlir.toolchain import bin_dir
    sys.path.insert(0, str(ROOT / "tools"))
    import compile as image_compiler

    design, cases = deployed
    program = PlacedProgram(_grid(design, 2, 40, 4), design)
    _, slices, _ = program.image_graph({tuple(range(len(program.dispatches))): "atlas_image_0"})
    (tmp_path / "slice.mlir").write_text(slices["atlas_image_0"])
    context, replay, replays = cases[0]["source"].with_name("context.json"), image_compiler.replay_tiles, []

    def replayed(tile_ir, shift, wrong=0):
        operands, (first, *rest) = replay(tile_ir, shift)
        replays.append(wrong)
        return operands, [bytes([first[0] ^ wrong]) + first[1:], *rest]

    monkeypatch.setattr(image_compiler, "replay_tiles", replayed)
    image_compiler.compile_image(tmp_path / "slice.mlir", context, tmp_path / "right", bin_dir())
    assert replays == [0, 0, 0, 0]  # the image is a loop, and it runs on usual, large, small, and the largest operands
    monkeypatch.setattr(image_compiler, "replay_tiles", lambda tile_ir, shift: replayed(tile_ir, shift, 1))
    with pytest.raises(ValueError, match="result 0 of the looped image differs from a replay of its placed tiles"):
        image_compiler.compile_image(tmp_path / "slice.mlir", context, tmp_path / "wrong", bin_dir())
    assert replays == [0, 0, 0, 0, 1]


@pytest.mark.parametrize("reason", (
    "atlas-opt died with <Signals.SIGSEGV: 11>", "timed out after 600s",
    "result 0 of the looped image differs from a replay of its placed tiles",
    # A loop that never ends runs out of steps in the evaluator, which is no refusal of the compiler.
    "step budget 4000000 exhausted at block 3, operation 0 (atlas_virtual.branch)"))
def test_only_a_refusal_of_the_compiler_cuts_a_loop_again(deployed, tmp_path, monkeypatch, reason):
    from atlas_mlir import image_graph

    design, cases = deployed
    source = tmp_path / "grid.mlir"
    source.write_text(_grid(design, 2, 40, 4))
    program, capacity = PlacedProgram(source.read_text(), design), image_graph.image_capacity(design)
    images = len(image_graph.plan_images(program, capacity))
    assert image_graph._looped(program, program.dispatches, capacity)  # two held rows meet 40 columns
    compiled = []

    def compiler(root, path, *args, **kwargs):
        compiled.append(path)
        raise RuntimeError(reason)

    monkeypatch.setattr(image_graph, "compile_oot", compiler)
    with pytest.raises(RuntimeError, match=re.escape(reason)):
        image_graph.link(source, tmp_path / "linked", design=design, design_path=SPEC,
                         context=cases[0]["source"].with_name("context.json"))
    assert len(compiled) <= images
