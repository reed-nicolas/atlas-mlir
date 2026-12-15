from xdsl.dialects.builtin import TensorType, bf16, f32
from xdsl.ir import Block

from atlas_mlir.deploy_authored import deployment_design
from atlas_mlir_native.families import bind_norm, source_family
from atlas_mlir_native.reduction_mapping import implementation
from atlas_mlir_native.authored_capture import _finite_softmax_sites, _reduction_candidates, _staged_source_sites


def test_staged_recipe_matches_public_design():
    design = deployment_design(None)
    for family, dtype, mapping in (("softmax", f32, "softmax_rne"), ("softmax", bf16, "softmax"),
                                   ("rms_norm", bf16, "rms_norm")):
        row = source_family("aten._softmax.default") if family == "softmax" else bind_norm(
            source_family("aten.rms_norm.default"), 1e-5, ())
        x, = Block(arg_types=[TensorType(dtype, (1, 32))]).args
        assert implementation(design, mapping, x) == row


def test_closed_rows_match_saved_and_lowered_edges():
    import torch
    from m2m import convert
    from atlas_mlir_native.mixed_authored import staged_match
    from atlas_mlir_native.model_import import decompositions

    class Rows(torch.nn.Module):
        def forward(self, x, scale, scores):
            wide = x.float()
            normalized = wide * torch.rsqrt(wide.pow(2).mean([-1], True) + 1e-5)
            return (scale * normalized.bfloat16(), scores.softmax(-1).bfloat16(),
                    x.float().softmax(-1).bfloat16())

    inputs = (torch.randn(1, 2, 64).bfloat16(), torch.ones(64).bfloat16(), torch.randn(1, 2, 64))
    saved = torch.export.export(Rows(), inputs)
    literals = _reduction_candidates(saved, finite_softmax=_finite_softmax_sites(saved, inputs))
    sites = {name: source_family(item["target"]).name for name, item in literals.items()}
    assert sorted(sites.values()) == ["rms_norm", "softmax", "softmax"]
    module = convert(saved, inputs, decompositions=decompositions("chip_bf16")).module
    matches = [match for op in module.walk() if (match := staged_match(op, "chip_bf16", literals, sites))]
    assert [(m[0].name, m[2][0].type.element_type) for m in matches] == [
        ("rms_norm", bf16), ("softmax", f32), ("softmax", bf16)]
    assert not any(staged_match(op, None, literals, sites) for op in module.walk())


def test_reduction_refuses_changed_equations_and_shared_readers():
    import torch

    class Rows(torch.nn.Module):
        def forward(self, x):
            s = x.float().softmax(-1)
            wide = x.float()
            normalized = wide * torch.rsqrt(wide.pow(2).mean([-1], True) + 1e-6)
            return s, s.bfloat16(), x.float().softmax(0).bfloat16(), normalized.bfloat16()

    inputs = (torch.ones(3, 8).bfloat16(),)
    saved = torch.export.export(Rows(), inputs)
    assert not _reduction_candidates(saved, finite_softmax=_finite_softmax_sites(saved, inputs))


def test_manifest_compiles_one_bound_row(tmp_path):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from atlas_mlir.toolchain import data_root
    from atlas_mlir_native.reduction_mapping import bind, select
    from merlin.oot.repository import hooks, manifest
    from merlin.oot.repository.composition import resolve
    from merlin.oot.repository.driver import check_compile_record

    design = deployment_design(None)
    root = data_root()
    sites = ["probabilities", "cast"]
    x, y = Block(arg_types=[TensorType(element, (2, 24)) for element in (f32, bf16)]).args
    capture = bind(design, "softmax_rne", x.type, sites)
    match = source_family("aten.softmax.int"), [], [x], 24, 1
    _, text = select(design, capture, match, SimpleNamespace(results=[y]), sites)
    from merlin.compiler.interface.tiles import contract_digest
    from atlas_mlir.toolchain import bin_dir

    stale = text.replace(contract_digest(design, "softmax_rne"), "0" * 64)
    limit = design.software["mappings"]["softmax_rne"]["max_width"]
    for bad, reason in ((stale, "contract"), (text.replace("xf32>", "xbf16>"), "precision"),
                        (text.replace("2x24x", f"2x{limit + 1}x"), "width")):
        rejected = subprocess.run([bin_dir() / "atlas-opt", "--allow-unregistered-dialect",
                                   "--convert-merlin-input-to-atlas-tile", "-"],
                                  input=bad, text=True, capture_output=True)
        assert rejected.returncode and reason in rejected.stderr
    source = tmp_path / "input.mlir"
    source.write_text(text)
    context = hooks.context(hooks.load(root, manifest.load(root)))
    context["designs"] = {design.name: str(Path(os.environ["MERLIN_OOT_DESIGN"]).resolve())}
    path = tmp_path / "context.json"
    out = tmp_path / "compiled"
    command = [sys.executable, root / "tools/compile.py", source, "--context", path, "--out", out]
    path.write_text(json.dumps(context))
    assert subprocess.run(command, capture_output=True).returncode and not out.exists()
    context["quantization"] = capture["recipe"]
    path.write_text(json.dumps(context))
    subprocess.run(command, check=True)
    assert not check_compile_record(resolve(root), out)
    abi = json.loads((out / "abi.json").read_text())
    assert abi["shape"] == [2, 24] and abi["launches"] == 1 and abi["entry"] == "f32"
    assert (out / abi["host_phase"]).is_file()
    assert abi["inputs"][0]["dtype"] == "f32"
    assert "0x7fffu" not in (out / abi["host_phase"]).read_text()


def test_single_site_rows_and_policy_limits():
    import torch
    from m2m import convert
    from atlas_mlir_native.mixed_authored import staged_match
    from atlas_mlir_native.model_import import decompositions

    class Rows(torch.nn.Module):
        def forward(self, x):
            return x.softmax(dim=-1), torch.nn.functional.rms_norm(x, (33,), eps=1e-5)

    inputs = (torch.randn(3, 33).bfloat16(),)
    saved = torch.export.export(Rows(), inputs)
    literals = _reduction_candidates(saved, finite_softmax=_finite_softmax_sites(saved, inputs))
    sites = {name: source_family(item["target"]).name for name, item in literals.items()}
    module = convert(saved, inputs, decompositions=decompositions("chip_bf16")).module
    matches = [m[0].name for op in module.walk() if (m := staged_match(op, "chip_bf16", literals, sites))]
    assert matches == ["softmax", "rms_norm"]


def test_independent_reference_requires_private_last_axis_and_policy():
    import pytest
    from copy import deepcopy
    from atlas_mlir_native.reference_eval.source_io import _bind_reductions

    def node(name, target, args, dtype):
        result = dict(id="value:" + name, shape=[2, 33], dtype=dtype, device="cpu")
        return dict(id=name, op="call_function", target=target, results=[result], args=args, kwargs={})

    x = {"value_id": "value:x"}
    scores = {"value_id": "value:scores"}
    cast = {"kind": "dtype", "value": "bfloat16"}
    nodes = [node("x", "aten.add.Tensor", [], "float32"),
             node("scores", "aten.softmax.int", [x, -1], "float32"),
             node("y", "aten.to.dtype", [scores, cast], "bfloat16")]
    placements = {"y": "softmax"}
    wrong = deepcopy(nodes)
    wrong[1]["args"][1] = 0
    shared = deepcopy(nodes) + [node("reader", "aten.relu.default", [scores], "float32")]
    for graph, policy in ((wrong, "chip_bf16"), (shared, "chip_bf16"), (nodes, None)):
        with pytest.raises(ValueError):
            _bind_reductions(graph, placements, policy)
    _bind_reductions(nodes, placements, "chip_bf16")
    assert [n["id"] for n in nodes] == ["x", "y"]
    assert nodes[1]["args"] == [x, -1] and nodes[1]["chip_score_entry"]


def test_selected_row_stream_and_observed_intermediate():
    for dtype, mapping in ((bf16, "rms_norm"), (f32, "softmax_rne")):
        _check_feature_chain(dtype, mapping)


def _check_feature_chain(dtype, mapping):
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.reduction_mapping import row_chain
    from merlin.compiler.interface.tiles import reduction_op, tile_op

    design = deployment_design(None)
    shape = (1, 50, 720)
    x, w = Block(arg_types=[TensorType(dtype, shape), TensorType(bf16, shape[-1:])]).args
    norm = reduction_op(design, mapping, x, source=False)
    mul = tile_op(design, "feature_mul", [w, norm.results[0]])
    selection = ImageSelection(design, bin_dir())
    for keep in (False, True):
        _, launches, dma = row_chain(selection.candidates, norm, mul, keep, "phase")
        index, = launches
        _, _, (inputs, outputs), _, _ = list(selection.candidates.values())[index]
        assert len(outputs) == 50 * (1 + keep)
        assert sum(p.get("operand") == "w" for p in inputs) == 1
        assert inputs[0]["dtype"] == str(dtype)
        assert inputs[50]["dtype"] == "bf16"
        assert dma == 2048 * (len(inputs) + len(outputs)) + (50 * (736 * 4 - 2048) if dtype == f32 else 0)


def test_captured_feature_chain(tmp_path, monkeypatch):
    import json
    from dataclasses import replace
    from types import SimpleNamespace
    import pytest
    import torch
    from atlas_mlir_native import authored_application as app
    from atlas_mlir_native.mixed import MixedProgram, _describe
    from m2m import convert
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_capture import _reduction_candidates
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.connected import schedule
    from atlas_mlir_native.mixed_authored import staged_match
    from atlas_mlir_native.model_import import decompositions
    from atlas_mlir_native.reduction_mapping import bind, select
    from merlin.compiler.frontend import ir
    from merlin.compiler.frontend.prepare import FrontendProgram

    class Model(torch.nn.Module):
        def forward(self, x, weight):
            wide = x.float()
            norm = wide * torch.rsqrt(wide.pow(2).mean([-1], True) + 1e-5)
            return weight * norm.bfloat16()

    design = deployment_design(None)
    inputs = (torch.ones(1, 5, 64).bfloat16(), torch.ones(64).bfloat16())
    saved = torch.export.export(Model(), inputs)
    literals = _reduction_candidates(saved, finite_softmax=_finite_softmax_sites(saved, inputs))
    sites = {name: "rms_norm" for name in literals}
    module = convert(saved, inputs, decompositions=decompositions("chip_bf16")).module
    block = ir.entry_function(module).body.block
    ops = list(block.ops)
    norm, = [op for op in ops if staged_match(op, "chip_bf16", literals, sites)]
    mul = block.last_op.prev_op
    match = staged_match(norm, "chip_bf16", literals, sites)
    key, = sites
    item = literals[key]
    item["binding"] = bind(design, "rms_norm", match[2][0].type, item["cover"])
    match, text = select(design, item["binding"], match, norm, item["cover"])
    nodes = {"normalize": norm, "scale": mul}
    adapter = SimpleNamespace(block=block, nodes=nodes, staged={norm: match}, reductions={norm: ("rms_norm", text)},
                              norm_literals=literals, dialects=(), image_selection=ImageSelection(design, bin_dir()),
                              intrinsics={k: (None, ops.index(v), v) for k, v in nodes.items()},
                              prepared=FrontendProgram.from_prepared_ir("forward", ir.print_generic(module)))
    adapter.inputs, adapter.returns = ["x", "w"], ["out"]
    adapter.bindings, adapter.constants = {}, {}
    adapter.fixture, adapter.mlir_sha256, adapter.bind = None, "", lambda region: None
    adapter.slots = dict(x=match[2][0], w=block.args[1], norm=norm.results[0], out=mul.results[0])
    commands = adapter.commands = [
        dict(key="normalize", target="device", reads=["x"], writes=["norm"]),
        dict(key="scale", target="device", reads=["w", "norm"], writes=["out"]),
    ]
    info = _describe(adapter, authored=True)
    assert [c.get("dispatch") for c in info["instructions"]] == ["normalize", "normalize"]
    assert len(info["dispatch_search"]["selected"]) == 1
    assert len(adapter.chains) == 1
    out = tmp_path / "application"
    app.publish_application(MixedProgram(adapter, info, "test"), design, out, clock=1, binaries=bin_dir(),
                            runtime=app.data_root() / "runtime")
    placed = json.loads((out / "deployment.json").read_text())
    end = placed["window"]["address"] + placed["window_required_bytes"] + placed["window_image_reserve_bytes"]
    memory, identity, declaration = app.deployment_ddr({})
    alignment = placed["provider"]["allocation_alignment"]
    tight = replace(memory, capacity_bytes=(end - memory.base - 1) // alignment * alignment)
    with monkeypatch.context() as patch:
        patch.setattr(app, "deployment_ddr", lambda _: (tight, identity, declaration))
        assert _describe(adapter, authored=True) == _describe(adapter)
        assert not adapter.chains
        patch.setitem(adapter.slots, "w", adapter.slots["x"])
        with pytest.raises(ValueError, match="chain differs"):
            _describe(adapter, authored=True)

    def refuse(self, image, ports):
        raise ValueError("refused row chain")

    monkeypatch.setattr(ImageSelection, "_check_frame", refuse)
    adapter.image_selection = ImageSelection(design, bin_dir())
    assert schedule(adapter, commands, {}) == (commands, {})
    assert not adapter.chains
    assert "refused row chain" in adapter.image_selection._refusals.values()


def test_standalone_row_shares_body_across_groups():
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _staged_phase
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.reduction_mapping import implementation
    from merlin.compiler.interface.tiles import reduction_op

    design = deployment_design(None)
    x, = Block(arg_types=[TensorType(f32, (1, 32, 64, 64))]).args
    row = implementation(design, "softmax_rne", x)
    op = reduction_op(design, "softmax_rne", x, source=False)
    selection = ImageSelection(design, bin_dir())
    match = row, [op], [x], 64, 1
    _, launches, dma = _staged_phase(selection.candidates, match, op, "phase")
    index, = launches
    _, image, (inputs, outputs), _, _ = list(selection.candidates.values())[index]
    assert len(outputs) == 2048 and len(image) < 32768 * 4
    assert dma == sum(port["bytes"] for port in inputs + outputs)
    assert inputs[0]["dtype"] == "f32" and inputs[0]["bytes"] == 64 * 4
    placed = selection.publication(design, bin_dir(), onchip=False, target_memory=None)
    assert _staged_phase(placed, match, op, "phase")[1:] == (launches, dma)


def test_large_row_splits_only_after_failed_proof(instruction_cap):
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _staged_phase
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.reduction_mapping import implementation
    from merlin.compiler.interface.tiles import reduction_op

    design = deployment_design(None)
    x, = Block(arg_types=[TensorType(bf16, (1, 12, 1024, 1024))]).args
    row = implementation(design, "softmax", x)
    op = reduction_op(design, "softmax", x, source=False)
    selection = ImageSelection(design, bin_dir())
    _, launches, dma = _staged_phase(selection.candidates, (row, [op], [x], 1024, 1), op, "phase")
    if instruction_cap == "frozen":
        assert "instruction budget" in selection._refusals[row, 1024, 12288, "stream", False]
        assert launches == [0, 0]
    else:
        assert launches == [0]
    (_, _, (inputs, outputs), _, _), = selection.candidates.values()
    assert len(outputs) * len(launches) == 12288
    assert dma == len(launches) * 2048 * (len(inputs) + len(outputs))


def test_mapping_bounds_and_arithmetic_gate_capture():
    from copy import deepcopy
    import torch

    class Masked(torch.nn.Module):
        def forward(self, x, scores, mask):
            return ((scores + mask).softmax(-1).bfloat16(),
                    torch.nn.functional.rms_norm(x, (64,), eps=1e-5))

    design = deepcopy(deployment_design(None))
    scores = torch.randn(3, 64)
    mask = torch.full_like(scores, torch.finfo(torch.bfloat16).min).triu(1)
    inputs = (scores.bfloat16(), scores, mask)
    saved = torch.export.export(Masked(), inputs)
    finite = _finite_softmax_sites(saved, inputs)
    assert len(_reduction_candidates(saved, design, finite_softmax=finite)) == 2
    design.software["mappings"]["softmax_rne"]["max_width"] = 63
    row, = _reduction_candidates(saved, design, finite_softmax=finite).values()
    assert row["target"] == "aten.rms_norm.default"
    design.reduction_policy("rms_norm")["sequence"][3][2][1] += 1
    assert not _reduction_candidates(saved, design, finite_softmax=finite)


def test_native_rows_follow_the_public_design():
    import os
    import subprocess
    import sys
    from atlas_mlir.toolchain import data_root

    root = data_root()
    generated = subprocess.check_output([sys.executable, root / "global-opt/quantization/capture.py",
                                         os.environ["MERLIN_OOT_DESIGN"], "--row-contracts"], text=True)
    assert generated == (root / "dialect/tile/RowContracts.inc").read_text()


def test_matrix_replay_without_row_mappings():
    from copy import deepcopy
    from atlas_mlir.toolchain import data_root
    from atlas_mlir_native.device_image import load_policy
    from atlas_mlir_native.mxu1_capture import recipe
    from merlin.compiler.interface.tiles import reference_recipe
    from merlin.oot.repository.hooks import admit_recipe

    design = deepcopy(deployment_design(None))
    for name in ("rms_norm", "softmax", "softmax_rne"):
        del design.software["mappings"][name]
        del design.numerics["reductions"][name]
    del design.numerics["formats"]["scores"]
    del design.software["tile_operations"], design.software["tile_chains"], design.numerics["tile_functions"]
    assert design.sha256 == "85056702a753abab3b360570c88f0bd49f737d19e7a41292fee6ab3d0772199d"
    policy = load_policy(data_root())
    for item in (recipe(design, "mxu0_matmul"), recipe(design, "mxu1_matmul"),
                 reference_recipe(design, "mxu0_matmul")):
        assert not admit_recipe(policy.schemes, item)


def test_unsafe_softmax_inputs_stay_on_host():
    import torch

    class Scores(torch.nn.Module):
        def forward(self, x, mask):
            return x.softmax(-1).bfloat16(), (x + mask).softmax(-1).bfloat16(), mask.softmax(-1).bfloat16()

    for dtype, value in ((torch.float32, -torch.inf), (torch.float32, torch.finfo(torch.float32).min),
                         (torch.bfloat16, -torch.inf)):
        x = torch.zeros(2, 16, dtype=dtype)
        mask = torch.zeros_like(x)
        mask[0, -1] = value
        saved = torch.export.export(Scores(), (x, mask))
        finite = _finite_softmax_sites(saved, (x, mask))
        rows = _reduction_candidates(saved, finite_softmax=finite)
        assert [item["operand"] for item in rows.values()] == ["x"]
        assert len(_staged_source_sites(saved, finite_softmax=finite)) == (1 if dtype == torch.bfloat16 else 0)

    class UnknownMask(torch.nn.Module):
        def forward(self, x, blocked):
            return x.masked_fill(blocked, -torch.inf).softmax(-1).bfloat16()

    inputs = torch.ones(2, 16), torch.zeros(2, 16, dtype=torch.bool)
    assert not _finite_softmax_sites(torch.export.export(UnknownMask(), inputs), inputs)


def test_score_entry_has_its_own_proved_image():
    from types import SimpleNamespace

    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _staged_phase
    from atlas_mlir_native.authored_images import ImageSelection

    selection = ImageSelection(deployment_design(None), bin_dir())
    row = source_family("aten.softmax.int")
    shape = (2, 64)
    x, y = Block(arg_types=[TensorType(element, shape) for element in (f32, bf16)]).args
    op = SimpleNamespace(results=[y])
    for operand, mapping in ((x, "softmax_rne"), (y, "softmax")):
        _staged_phase(selection.candidates, (row, [], [operand], 64, 1), op, "entry", mapping=mapping)
    assert [ports[0][0]["dtype"] for _, _, ports, _, _ in selection.candidates.values()] == ["f32", "bf16"]
