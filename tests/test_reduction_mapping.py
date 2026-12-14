from xdsl.dialects.builtin import TensorType, bf16, f32
from xdsl.ir import Block

from atlas_mlir.deploy_authored import deployment_design
from atlas_mlir_native.families import bind_norm, source_family
from atlas_mlir_native.reduction_mapping import check_recipe


def test_staged_recipe_matches_public_design():
    design = deployment_design(None)
    for family, dtype, mapping in (("softmax", f32, "softmax_rne"), ("softmax", bf16, "softmax"),
                                   ("rms_norm", bf16, "rms_norm")):
        row = source_family("aten._softmax.default") if family == "softmax" else bind_norm(
            source_family("aten.rms_norm.default"), 1e-5, ())
        x, = Block(arg_types=[TensorType(dtype, (1, 32))]).args
        check_recipe(design, mapping, row, x)


def test_closed_rows_match_saved_and_lowered_edges():
    import torch
    from m2m import convert
    from atlas_mlir_native.authored_capture import _reduction_candidates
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
    literals = _reduction_candidates(saved)
    sites = {name: source_family(item["target"]).name for name, item in literals.items()}
    assert sorted(sites.values()) == ["rms_norm", "softmax", "softmax"]
    module = convert(saved, inputs, decompositions=decompositions("chip_bf16")).module
    matches = [match for op in module.walk() if (match := staged_match(op, "chip_bf16", literals, sites))]
    assert [(m[0].name, m[2][0].type.element_type) for m in matches] == [
        ("rms_norm", bf16), ("softmax", f32), ("softmax", bf16)]
    assert not any(staged_match(op, None, literals, sites) for op in module.walk())


def test_reduction_refuses_changed_equations_and_shared_readers():
    import torch
    from atlas_mlir_native.authored_capture import _reduction_candidates

    class Rows(torch.nn.Module):
        def forward(self, x):
            s = x.float().softmax(-1)
            wide = x.float()
            normalized = wide * torch.rsqrt(wide.pow(2).mean([-1], True) + 1e-6)
            return s, s.bfloat16(), x.float().softmax(0).bfloat16(), normalized.bfloat16()

    assert not _reduction_candidates(torch.export.export(Rows(), (torch.ones(3, 8).bfloat16(),)))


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


def test_single_site_rows_and_policy_limits():
    import torch
    from m2m import convert
    from atlas_mlir_native.authored_capture import _reduction_candidates
    from atlas_mlir_native.mixed_authored import staged_match
    from atlas_mlir_native.model_import import decompositions

    class Rows(torch.nn.Module):
        def forward(self, x):
            return x.softmax(dim=-1), torch.nn.functional.rms_norm(x, (33,), eps=1e-5)

    inputs = (torch.randn(3, 33).bfloat16(),)
    saved = torch.export.export(Rows(), inputs)
    literals = _reduction_candidates(saved)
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


def test_selected_row_stream_and_observed_intermediate(tmp_path):
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.reduction_mapping import row_chain
    from merlin.compiler.interface.tiles import reduction_op, tile_op

    design = deployment_design(None)
    shape = (1, 50, 720)
    x, w = Block(arg_types=[TensorType(bf16, shape), TensorType(bf16, shape[-1:])]).args
    norm = reduction_op(design, "rms_norm", x, source=False)
    mul = tile_op(design, "feature_mul", [w, norm.results[0]])
    selection = ImageSelection(design, bin_dir())
    for keep in (False, True):
        _, launches, dma = row_chain(selection.candidates, norm, mul, keep, "phase")
        index, = launches
        _, _, (inputs, outputs), _, _ = list(selection.candidates.values())[index]
        assert len(outputs) == 50 * (1 + keep)
        assert sum(p.get("operand") == "w" for p in inputs) == 1
        assert dma == 2048 * (len(inputs) + len(outputs))


def test_captured_feature_chain(tmp_path):
    import torch
    from types import SimpleNamespace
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
    literals = _reduction_candidates(saved)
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
    adapter = SimpleNamespace(block=block, nodes=nodes, staged={norm: match}, reductions={norm: text},
                              norm_literals=literals, dialects=(), image_selection=ImageSelection(design, bin_dir()),
                              intrinsics={k: (None, ops.index(v), v) for k, v in nodes.items()},
                              prepared=FrontendProgram.from_prepared_ir("forward", ir.print_generic(module)))
    commands = [dict(key=k, target="device", reads=[]) for k in nodes]
    result, info = schedule(adapter, commands, {})
    assert [c.get("dispatch") for c in result] == ["normalize", "normalize"]
    assert len(info["dispatch_search"]["selected"]) == 1
    assert len(adapter.chains) == 1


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
    assert dma == 2048 * (len(inputs) + len(outputs))
    placed = selection.publication(design, bin_dir(), onchip=False, target_memory=None)
    assert _staged_phase(placed, match, op, "phase")[1:] == (launches, dma)


def test_large_row_splits_only_after_failed_proof():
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
    assert "instruction budget" in selection._refusals[row, 1024, 12288, "stream"]
    assert launches == [0, 0]
    (_, _, (inputs, outputs), _, _), = selection.candidates.values()
    assert len(outputs) == 6144
    assert dma == 2 * 2048 * (len(inputs) + len(outputs))
