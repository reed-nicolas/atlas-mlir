"""A refused lowered proof leaves the original authored graph runnable."""

import json
import os

import pytest
import torch
from m2m import convert
from m2m.api import _convert_exported_program
from m2m.ir.text import module_to_text
from merlin.contracts import load_design
from xdsl.dialects.builtin import ArrayAttr, StringAttr, TensorType, i8, i32
from xdsl.dialects.func import ReturnOp

from atlas_mlir.toolchain import bin_dir, data_root
from atlas_mlir_native import device_image
from atlas_mlir_native.authored_application import publish_application
from atlas_mlir_native.authored_capture import _repeat_reshape_sites, _staged_source_sites
from atlas_mlir_native.authored_images import ImageSelection
from atlas_mlir_native.mixed import MixedProgram, _describe
from atlas_mlir_native.mixed_authored import AuthoredSource, vpu_match
from atlas_mlir_native.model_import import decompositions
from atlas_mlir_native.options import CodegenOptions, codegen_options
from atlas_mlir_native.source_ops import QuantizeActOp


@pytest.mark.parametrize("family", ["relu", "add", "softmax", "quantize_act"])
def test_refused_image_preserves_original_route(tmp_path, monkeypatch, family):
    class Probes(torch.nn.Module):
        def forward(self, x, y):
            return x.relu(), x + y, x.softmax(-1)

    args = (torch.ones((2, 16), dtype=torch.bfloat16), torch.zeros((2, 16), dtype=torch.bfloat16))
    saved = torch.export.export(Probes(), args)
    precision = "chip_bf16"
    imported = convert(saved, args, decompositions=decompositions(precision))
    receipt = dict(calls=[], reduction_precision=precision, staged_source_sites=_staged_source_sites(saved))
    module = imported.module
    if family == "quantize_act":
        fn, = list(module.ops)
        block = fn.body.block
        arg = block.args[0]
        literals = dict(mode="static", reduce="tensor", rule="ref", code_dtype="uint8", static_exp=-8)
        attrs = {f"m2m.literal.{key}": StringAttr(json.dumps(value)) for key, value in literals.items()}
        attrs.update({"code_dtype": StringAttr("uint8"), "exponent_dtype": StringAttr("int32"),
                      "weight_format": StringAttr("atlas_e4m3"), "m2m.schema": StringAttr("test"),
                      "prov.original_sites": ArrayAttr([StringAttr(family)])})
        op = QuantizeActOp.build(operands=[arg],
                                 result_types=[TensorType(i8, arg.type.get_shape()), TensorType(i32, ())],
                                 attributes=attrs)
        ret = block.last_op
        block.insert_ops_before([op, ReturnOp(*ret.operands, *op.results)], ret)
        block.erase_op(ret)
        fn.update_function_type()
        receipt["calls"] = [dict(target=op.name + ".default", schema="test", node_id=family, literals=literals,
                                 operands=[dict(input_index=0, node_id=imported.arguments[0].name, buffer=None)])]

    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(module))
    design, binaries = load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir()
    original_proof = device_image.prove_instruction_budget
    proved_images = []

    def record(work, binaries):
        original_proof(work, binaries)
        proved_images.append((work / "virtual.mlir").read_text())

    def bind():
        selection = ImageSelection(design, binaries, onchip=family == "quantize_act")
        return AuthoredSource(path, arguments=imported.arguments, values=args, receipt={"atlas": receipt},
                              image_selection=selection)

    monkeypatch.setattr(device_image, "prove_instruction_budget", record)
    admitted = bind()
    target_source = {"relu": "aten.relu.default", "add": "aten.add.Tensor",
                     "softmax": "aten._softmax.default", "quantize_act": "atlas.quantize_act"}[family]

    def source_ops(adapter):
        return {key: op for key, op in adapter.nodes.items() if op.name == target_source
                or getattr(op.attributes.get("prov.aten"), "data", None) == target_source}

    device_keys = {cmd["key"] for cmd in admitted.commands if cmd["target"] == "device"}
    key, = device_keys & source_ops(admitted).keys()
    terminal = admitted.nodes[key]
    if family == "softmax":
        affected = set(admitted.staged[terminal][1])
    elif family == "quantize_act":
        affected = {terminal}
    else:
        _, chain = vpu_match(terminal)
        affected = {*chain, *(op.outputs[0].owner for op in chain)}
    # The first three images follow source order through the coverage pass.
    source = proved_images[["relu", "add", "softmax", "quantize_act"].index(family)]
    refusals = []

    def refuse(work, binaries):
        if (work / "virtual.mlir").read_text() == source:
            refusals.append(work)
            raise ValueError("injected lowered image proof refusal")
        original_proof(work, binaries)

    monkeypatch.setattr(device_image, "prove_instruction_budget", refuse)
    fallback = bind()
    assert len(refusals) == 1
    targets = {cmd["key"]: cmd["target"] for cmd in fallback.commands}
    assert targets[key] == "host"
    assert {k for k, target in targets.items() if target == "device"} == device_keys - {key}
    affected_keys = {f"op{i}" for i, op in enumerate(admitted.block.ops) if op in affected}
    assert all(targets.get(key) == "host" for key in affected_keys)
    assert fallback.returns == admitted.returns
    manifest = _describe(fallback)
    mixed = MixedProgram(fallback, manifest, "test")

    def refuse_publication(*args, **kwargs):
        pytest.fail("publication must reuse selection's proved bytes")

    monkeypatch.setattr(device_image, "prove_instruction_budget", refuse_publication)
    out = tmp_path / "application"
    publish_application(mixed, design, out, clock=1, binaries=binaries, runtime=data_root() / "runtime",
                        onchip=family == "quantize_act")
    published = json.loads((out / "deployment.json").read_text())
    assert len(published["provider"]["images"]) == len(device_keys) - 1
    if family == "quantize_act":
        assert [row["type"]["dtype"] for row in published["outputs"][-2:]] == ["i8", "i32"]


def test_standalone_repeat_charges_resident_dispatch(tmp_path, monkeypatch):
    class Repeat(torch.nn.Module):
        def forward(self, x):
            return x.expand(1, 4, 8, 64, 64).reshape(1, 32, 64, 64)

    args = (torch.ones((1, 4, 1, 64, 64), dtype=torch.bfloat16),)
    saved = torch.export.export(Repeat(), args)
    repeats = _repeat_reshape_sites(saved.graph.nodes)
    (site, binding), = repeats.items()
    imported = _convert_exported_program(saved, args, conv_lowering=None, decompositions=decompositions("chip_bf16"),
                                         source_results=((site, 0), (binding["expand"], 0), (binding["operand"], 0)))
    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
    design, binaries = load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir()
    receipt = {"atlas": {"calls": [], "repeat_reshape_sites": repeats}}
    proved = []
    original_proof = device_image.prove_instruction_budget

    def record(work, binaries):
        try:
            original_proof(work, binaries)
        finally:
            proved.append(json.loads((work / "instruction_bound.json").read_text()))

    monkeypatch.setattr(device_image, "prove_instruction_budget", record)
    for cap, admitted in ((5978, False), (5980, True)):
        with codegen_options(CodegenOptions(execution_instruction_limit=cap)):
            selection = ImageSelection(design, binaries)
            adapter = AuthoredSource(path, arguments=imported.arguments, values=args, receipt=receipt,
                                     image_selection=selection)
        assert bool(adapter.layouts) is admitted
        assert {cmd["target"] for cmd in adapter.commands} == ({"device"} if admitted else {"host"})
        bound = proved[-1]
        assert bound["instruction_bound"] == 5978
        assert bound["launch_instruction_bound"] == 5980
        assert bound["admitted"] is admitted
