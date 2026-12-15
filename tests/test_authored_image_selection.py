"""A refused lowered proof leaves the original authored graph runnable."""

from hashlib import sha256
import json
import os
import subprocess

import pytest
import torch
from m2m import convert
from m2m.api import _convert_exported_program
from m2m.ir.text import module_to_text
from merlin.contracts import load_design
from xdsl.dialects.builtin import ArrayAttr, StringAttr, TensorType, bf16, f32, i8, i32
from xdsl.dialects.func import ReturnOp

from atlas_mlir.deploy_session import SessionStages
from atlas_mlir.toolchain import bin_dir, data_root
from atlas_mlir_native import authored_application, device_image, limits
from atlas_mlir_native.authored_application import publish_application
from atlas_mlir_native.authored_capture import (
    _finite_softmax_sites, _permutation_sites, _repeat_reshape_sites, _staged_source_sites, _vpu_literals,
)
from atlas_mlir_native.authored_images import ImageSelection
from atlas_mlir_native.mixed import MixedProgram, _describe, digest
from atlas_mlir_native.mixed_authored import AuthoredSource, TypedSource, vpu_match
from atlas_mlir_native.model_import import decompositions
from atlas_mlir_native.options import CodegenOptions, codegen_options
from atlas_mlir_native.prepare_native import ApplicationSource, storage
from atlas_mlir_native.source_ops import QLinearOp, QuantizeActOp


def append_quantizer(imported, receipt, *, input_index=0, dynamic=False):
    fn, = list(imported.module.ops)
    block = fn.body.block
    arg = block.args[input_index]
    literals = dict(mode="static", reduce="tensor", rule="ref", code_dtype="uint8", static_exp=-8)
    if dynamic:
        literals.update(mode="dynamic", static_exp=None)
    attrs = {f"m2m.literal.{key}": StringAttr(json.dumps(value)) for key, value in literals.items()}
    site = "quantize_act"
    attrs.update({"code_dtype": StringAttr("uint8"), "exponent_dtype": StringAttr("int32"),
                  "weight_format": StringAttr("atlas_e4m3"), "m2m.schema": StringAttr("test"),
                  "prov.original_sites": ArrayAttr([StringAttr(site)])})
    op = QuantizeActOp.build(operands=[arg],
                             result_types=[TensorType(i8, arg.type.get_shape()), TensorType(i32, ())],
                             attributes=attrs)
    ret = block.last_op
    block.insert_ops_before([op, ReturnOp(*ret.operands, *op.results)], ret)
    block.erase_op(ret)
    fn.update_function_type()
    receipt["calls"] = [dict(target=op.name + ".default", schema="test", node_id=site, literals=literals,
                             operands=[dict(input_index=input_index, node_id=imported.arguments[input_index].name,
                                            buffer=None)])]
    receipt["quantizer_reference_sites"] = {site: site}
    return op


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32-host-pack", "lowered-proof"])
def test_refused_contraction_preserves_mxu1_route(tmp_path, monkeypatch, dtype):
    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.full((3, 32), 0x38, dtype=torch.uint8))
            self.register_buffer("exponent", torch.zeros((), dtype=torch.int32))

        def forward(self, x, y):
            return y.relu(), x, self.weight, self.exponent

    args = (torch.ones((2, 32), dtype=dtype), torch.ones((2, 16), dtype=torch.bfloat16))
    imported = convert(torch.export.export(Probe(), args), args)
    fn, = list(imported.module.ops)
    block = fn.body.block
    by_target = {arg.target: arg for arg in imported.arguments}
    x = next(arg for arg in imported.arguments if arg.name == "x")
    receipt = {}
    host_pack = dtype == torch.float32
    pack = append_quantizer(imported, receipt, input_index=x.index, dynamic=host_pack)
    weight, exponent = (by_target[name] for name in ("weight", "exponent"))
    literals = dict(out_dtype="float32" if host_pack else "bfloat16", weight_format="atlas_e4m3")
    attrs = {f"m2m.literal.{key}": StringAttr(json.dumps(value)) for key, value in literals.items()}
    attrs.update({key: pack.attributes[key] for key in ("code_dtype", "exponent_dtype", "weight_format", "m2m.schema")})
    attrs["prov.original_sites"] = ArrayAttr([StringAttr("qlinear")])
    linear = QLinearOp.build(operands=[*pack.results, block.args[weight.index], block.args[exponent.index], None],
                             result_types=[TensorType(f32 if host_pack else bf16, (2, 3))], attributes=attrs)
    ret = block.last_op
    block.insert_ops_before([linear, ReturnOp(ret.operands[0], linear.result)], ret)
    block.erase_op(ret)
    fn.update_function_type()
    pack_operands = [dict(input_index=None, node_id="quantize_act", result_index=i) for i in range(2)]
    weight_operands = [dict(input_index=arg.index, node_id=arg.name, buffer=arg.target) for arg in (weight, exponent)]
    receipt["calls"].append(dict(target="atlas.qlinear.default", schema="test", node_id="qlinear",
                                 literals=literals, operands=[*pack_operands, *weight_operands]))

    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
    design, binaries = load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir()
    proof = device_image.prove_instruction_budget
    refusals = []

    def refuse_mxu1(work, binaries):
        if (work.parent / "bundle" / "recipe.json").is_file():
            refusals.append(work)
            raise ValueError("injected MXU1 proof refusal")
        proof(work, binaries)

    if not host_pack:
        monkeypatch.setattr(device_image, "prove_instruction_budget", refuse_mxu1)
    adapter = AuthoredSource(path, arguments=imported.arguments, values=[storage(arg.value) for arg in imported.arguments],
                              receipt={"atlas": receipt}, image_selection=ImageSelection(design, binaries, onchip=True))
    manifest = _describe(adapter)
    by_op = {cmd["op"]: cmd for cmd in manifest["instructions"]}
    pack_cmd, linear_cmd = (by_op[name] for name in ("atlas.quantize_act", "atlas.qlinear"))
    assert by_op["aten.relu.default"]["target"] == linear_cmd["target"] == "device"
    assert linear_cmd["reads"][:2] == pack_cmd["writes"]
    if host_pack:
        assert pack_cmd["target"] == "host"
    else:
        assert len(refusals) == 1

    out = tmp_path / "application"
    message = "Atlas host pack requires|unsupported Atlas host quantization" if host_pack else "injected MXU1 proof refusal"
    with pytest.raises(ValueError, match=message):
        publish_application(MixedProgram(adapter, manifest, "test"), design, out, clock=1,
                            binaries=binaries, runtime=data_root() / "runtime", onchip=True)
    assert not out.exists()


@pytest.mark.parametrize("family", ["relu", "add", "literal", "softmax", "quantize_act"])
def test_refused_image_preserves_original_route(tmp_path, monkeypatch, family):
    class Probes(torch.nn.Module):
        def forward(self, x, y):
            return x.relu(), x + (1.5 if family == "literal" else y), x.softmax(-1)

    args = (torch.ones((2, 16), dtype=torch.bfloat16), torch.zeros((2, 16), dtype=torch.bfloat16))
    saved = torch.export.export(Probes(), args)
    precision = "chip_bf16"
    imported = convert(saved, args, decompositions=decompositions(precision))
    sites = _staged_source_sites(saved, finite_softmax=_finite_softmax_sites(saved, args))
    receipt = dict(calls=[], reduction_precision=precision, staged_source_sites=sites,
                   vpu_literals=_vpu_literals(saved))
    if family == "quantize_act":
        append_quantizer(imported, receipt)

    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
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
    target_source = {"relu": "aten.relu.default", "add": "aten.add.Tensor", "literal": "aten.add.Tensor",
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
        literal = admitted.vpu_literal(terminal)
        _, chain = vpu_match(terminal, literal)
        affected = {*chain, *(op.outputs[0].owner for op in chain)}
        if family == "literal":
            assert literal is not None
            splat = chain[0].inputs[literal["operand"]].owner
            affected.update((splat, splat.input.owner))
    # The first three images follow source order through the coverage pass.
    source = proved_images[{"relu": 0, "add": 1, "literal": 1, "softmax": 2, "quantize_act": 3}[family]]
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


def test_onchip_window_preserves_host_pack(tmp_path):
    class Probes(torch.nn.Module):
        def forward(self, x, y):
            return y.relu()

    args = (torch.ones(147456, dtype=torch.bfloat16), torch.ones((2, 16), dtype=torch.bfloat16))
    imported = convert(torch.export.export(Probes(), args), args)
    receipt = {}
    append_quantizer(imported, receipt)
    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
    design, binaries = load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir()
    selection = ImageSelection(design, binaries, onchip=True)
    adapter = AuthoredSource(path, arguments=imported.arguments, values=args, receipt={"atlas": receipt},
                              image_selection=selection)
    pack, = [cmd for cmd in adapter.commands if cmd["op"] == "atlas.quantize_act"]
    assert adapter.nodes[pack["key"]] in selection.excluded
    assert pack["target"] == "host"
    assert any(cmd["target"] == "device" for cmd in adapter.commands)
    out = tmp_path / "application"
    publish_application(MixedProgram(adapter, _describe(adapter), "test"), design, out, clock=1,
                        binaries=binaries, runtime=data_root() / "runtime", onchip=True)
    published = json.loads((out / "deployment.json").read_text())
    assert len(published["provider"]["images"]) == 1
    assert published["window_required_bytes"] + published["window_image_reserve_bytes"] <= published["window"]["bytes"]
    placed = {row["sha256"] for row in published["provider"]["images"]}
    key, = (key for key, (image, *_) in selection._images.items() if sha256(image).hexdigest() in placed)
    bound = selection.bounds[key]
    assert bound < max(selection.bounds.values())
    assert published["max_polls"] == limits.host_poll_budget(bound)
    for invalid in (None, 0, True, limits.DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT + 1):
        selection.bounds[key] = invalid
        with pytest.raises(ValueError, match="valid launch bound"):
            publish_application(MixedProgram(adapter, _describe(adapter), "test"), design, out, clock=1,
                                binaries=binaries, runtime=data_root() / "runtime", onchip=True)


@pytest.mark.parametrize("limit, image_count", [(None, 2), (37, 1)])
def test_f2_refusal_precedes_placement(tmp_path, monkeypatch, limit, image_count):
    from atlas_mlir_native import compose_native

    class Probes(torch.nn.Module):
        def forward(self, x, y):
            return x.relu(), x + y

    args = (torch.ones((2, 16), dtype=torch.bfloat16), torch.zeros((2, 16), dtype=torch.bfloat16))
    imported = convert(torch.export.export(Probes(), args), args)
    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
    profile = tmp_path / "platform.json"
    profile.write_text(json.dumps(dict(name="test-f2", remote={"agfi": "agfi-test"},
                                      build={"guest_dram": {"base": 0x80000000, "capacity_bytes": 16 << 30,
                                                            "evidence": "test guest memory"}})))

    def prepare_session(export, out, *, image_selection):
        adapter = ApplicationSource(path, arguments=imported.arguments, values=args,
                                    image_selection=image_selection)
        return MixedProgram(adapter, _describe(adapter), "test"), {}

    monkeypatch.setattr(compose_native, "prepare_session", prepare_session)
    stages = SessionStages(profile, load_design(os.environ["MERLIN_OOT_DESIGN"]), {str(path): digest(path)})
    with codegen_options(CodegenOptions(execution_instruction_limit=limit)):
        bundle = stages.admit(tmp_path, tmp_path)
        adapter = bundle[0].adapter
        device = [cmd["op"] for cmd in adapter.commands if cmd["target"] == "device"]
        assert len(device) == image_count
        assert "aten.relu.default" in device
        stages.build(bundle)
    published = json.loads((tmp_path / "compiled/application/deployment.json").read_text())
    assert len(published["provider"]["images"]) == image_count


def test_refused_cast_tail_preserves_host_route(tmp_path, monkeypatch):
    from atlas_mlir_native import limits
    monkeypatch.setattr(limits, "DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT", 500_000)

    class CastAndRelu(torch.nn.Module):
        def forward(self, x, y):
            return x.to(torch.bfloat16), y.relu()

    args = (torch.ones(2 * 26_112 + 35), torch.ones((2, 16), dtype=torch.bfloat16))
    saved = torch.export.export(CastAndRelu(), args)
    imported = convert(saved, args)
    receipt = dict(atlas=dict(calls=[]))
    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
    design, binaries = load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir()
    original_proof = device_image.prove_instruction_budget
    proved = []

    def record(work, binaries):
        original_proof(work, binaries)
        proved.append((work / "virtual.mlir").read_text())

    def bind():
        return AuthoredSource(path, arguments=imported.arguments, values=args, receipt=receipt,
                              image_selection=ImageSelection(design, binaries))

    monkeypatch.setattr(device_image, "prove_instruction_budget", record)
    admitted = bind()
    cast, = (cmd["key"] for cmd in admitted.commands if cmd["target"] == "device"
             and vpu_match(admitted.nodes[cmd["key"]])[0].cast)
    cast_keys = [key for key in admitted.image_selection.candidates if key[0] == "cast"]
    assert [key[-1] for key in cast_keys] == [26_112, 35]
    assert len(proved) == len(admitted.image_selection.candidates) == 3
    tail = proved[admitted.image_selection.candidates[cast_keys[-1]][0]]
    refusals = []

    def refuse(work, binaries):
        if (work / "virtual.mlir").read_text() == tail:
            refusals.append(work)
            raise ValueError("injected cast tail proof refusal")
        original_proof(work, binaries)

    monkeypatch.setattr(device_image, "prove_instruction_budget", refuse)
    fallback = bind()
    assert len(refusals) == 1
    assert next(cmd["target"] for cmd in fallback.commands if cmd["key"] == cast) == "host"
    unproved = TypedSource(path, arguments=imported.arguments, values=args)
    assert next(cmd["target"] for cmd in unproved.commands if cmd["key"] == cast) == "host"
    assert fallback.returns == admitted.returns
    mixed = MixedProgram(fallback, _describe(fallback), "test")
    out = tmp_path / "application"
    publish_application(mixed, design, out, clock=1, binaries=binaries, runtime=data_root() / "runtime")
    published = json.loads((out / "deployment.json").read_text())
    assert len(published["provider"]["images"]) == 1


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
        assert (5980 in selection.bounds.values()) is admitted


@pytest.mark.parametrize("family", ["repeat_reshape", "permutation"])
def test_onchip_layout_overflow_retries_on_host(tmp_path, monkeypatch, family):
    class Layout(torch.nn.Module):
        def forward(self, x):
            if family == "repeat_reshape":
                return x.expand(1, 4, 8, 4, 16).reshape(1, 32, 4, 16)
            return x.transpose(0, 1)

    shape = (1, 4, 1, 4, 16) if family == "repeat_reshape" else (2, 3, 16)
    args = (torch.ones(shape, dtype=torch.bfloat16),)
    saved = torch.export.export(Layout(), args)
    capture = _repeat_reshape_sites if family == "repeat_reshape" else _permutation_sites
    bindings = capture(saved.graph.nodes)
    (site, binding), = bindings.items()
    sources = [(site, 0), (binding["operand"], 0)]
    if family == "repeat_reshape":
        sources.append((binding["expand"], 0))
    imported = _convert_exported_program(saved, args, conv_lowering=None, decompositions=decompositions(),
                                         source_results=tuple(sources))
    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
    selection = ImageSelection(load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir(), onchip=True)
    attempted = []

    def size_application(mixed, _out, *, clock, runtime, tiles, window_only):
        assert window_only
        adapter = mixed.adapter
        if not attempted:
            (op, (match, parts)), = adapter.layouts.items()
            attempted.append(op)
            authored_application._layout_phase(tiles, match, op, "proof", parts=parts)
            raise authored_application.DeviceWindowOverflow("injected linked window overflow")
        assert not adapter.layouts
        attempted.append(None)

    monkeypatch.setattr(authored_application, "_publish_application", size_application)
    adapter = AuthoredSource(path, arguments=imported.arguments, values=args,
                             receipt={"atlas": {"calls": [], f"{family}_sites": bindings}},
                             image_selection=selection)
    assert len(attempted) == 2, "an optional layout must retry after window overflow"
    op, retry = attempted
    assert retry is None and op in selection.excluded
    assert op not in adapter.layout_inputs
    command, = (cmd for cmd in adapter.commands if adapter.nodes[cmd["key"]] is op)
    assert command["target"] == "host"
    assert tuple(adapter.slots[key] for key in command["reads"]) == tuple(op.operands)


def test_estimated_host_poll_budget_and_rv64_size(tmp_path):
    for bound in (1, 13, 14, 999_999, limits.FROZEN_FUNCTIONAL_INSTRUCTION_LIMIT,
                  limits.DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT, limits.DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT + 2):
        polls = limits.host_poll_budget(bound)
        cycles = limits.POLL_MARGIN * limits.CYCLES_PER_INSTRUCTION * bound
        assert polls == max(10_000_000, -(-cycles // limits.CYCLES_PER_POLL))
    assert limits.host_poll_budget(limits.DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT) == 9_856_000_000
    for bad in (0, -1, 1.0, None, True, limits.HOST_SIZE_MAX // 77 + 1):
        with pytest.raises(ValueError):
            limits.host_poll_budget(bad)
    for polls, compiles in ((limits.host_poll_budget(80_361_999), True), (limits.HOST_SIZE_MAX, True),
                            (limits.HOST_SIZE_MAX + 1, False)):
        header, _ = authored_application._driver(dict(outputs=[], provider={}, max_polls=polls,
            host_map=dict(imem_address=0, csr_address=0, imem_bytes=4)), dict(address=0, bytes=0), [])
        (tmp_path / "capsule_combined.h").write_text('#include "atlas_host.h"\n')
        source = tmp_path / "polls.c"
        (tmp_path / "deployment_adapter.h").write_text(header)
        source.write_text('#include "deployment_adapter.h"\nsize_t polls(void) { return MERLIN_DEPLOYMENT_MAX_POLLS; }\n')
        built = subprocess.run(["riscv64-unknown-elf-gcc", "-march=rv64imafd", "-mabi=lp64d", "-std=c11",
                                "-I", data_root() / "runtime", "-Werror", "-c", source, "-o", tmp_path / "polls.o"],
                               capture_output=True)
        assert (built.returncode == 0) is compiles and polls > 0xFFFFFFFF


def test_provider_wait_covers_every_checked_placed_bound(tmp_path):
    from merlin.compiler.semantic.target_binding import NativeCompilationError
    from atlas_mlir_native.provider_deployment import _max_polls

    def placed(relative, name, bound, cap, admitted=True):
        (tmp_path / relative).mkdir(exist_ok=True)
        (tmp_path / relative / name).write_text(json.dumps(dict(instruction_bound=bound, max_instructions=cap,
                                                                admitted=admitted)))
        return relative

    cap = limits.DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT
    small = placed("small", "pointwise-instruction-bound.json", 370_000, limits.FROZEN_FUNCTIONAL_INSTRUCTION_LIMIT)
    placed("small", "restoration-instruction-bound.json", 410_000, limits.FROZEN_FUNCTIONAL_INSTRUCTION_LIMIT)
    resident = placed("resident", "layout-instruction-bound.json", cap, cap)
    saved = placed("saved", "row-loop-instruction-bound.json", 2 * cap, 2 * cap)
    assert _max_polls(tmp_path, [[small], []], 0) == limits.host_poll_budget(410_000)
    assert _max_polls(tmp_path, [[resident], [small, resident]], 2) == limits.host_poll_budget(cap + 2)
    assert _max_polls(tmp_path, [[small], [saved]], 0) == limits.host_poll_budget(2 * cap)
    (tmp_path / "unproved").mkdir()
    placed("above", "float-instruction-bound.json", cap + 1, cap)
    placed("refused", "quantizer-instruction-bound.json", 5, 10, admitted=False)
    placed("huge", "instruction-bound.json", limits.HOST_SIZE_MAX, limits.HOST_SIZE_MAX)
    for bad in ("unproved", "above", "refused", "huge"):
        with pytest.raises(NativeCompilationError):
            _max_polls(tmp_path, [[small], [bad]], 0)


def test_provider_and_counted_row_block_paths_refuse_above_the_frozen_cap(tmp_path, monkeypatch):
    import importlib
    import re
    from merlin.compiler.semantic.target_binding import NativeCompilationError
    from atlas_mlir_native import quantized_row_blocks_c
    from atlas_mlir_native.provider_deployment import deployment_requirements

    refused = re.escape(f"qualified only up to {limits.FROZEN_FUNCTIONAL_INSTRUCTION_LIMIT:,} instructions per launch, "
                        f"and the effective limit is {limits.DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT:,}")
    for call in (lambda: deployment_requirements([], tmp_path),
                 lambda: importlib.import_module("atlas_mlir_native.quantized_row_blocks"),
                 lambda: importlib.import_module("atlas_mlir_native.quantized_loop_c"),
                 lambda: importlib.import_module("atlas_mlir_native.quantized_loop_sizing"),
                 lambda: quantized_row_blocks_c.prepare_c_package(None, tmp_path, "rows", target_source=tmp_path)):
        with pytest.raises(NativeCompilationError, match=refused):
            call()
    monkeypatch.setattr(limits, "DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT", limits.FROZEN_FUNCTIONAL_INSTRUCTION_LIMIT)
    limits.require_frozen_instruction_limit("provider placement")


@pytest.mark.parametrize("limit", [None, 1_000_001])
def test_legacy_dispatch_refuses_before_loading_unavailable_merlin(monkeypatch, limit):
    from importlib.metadata import EntryPoint
    import sys
    from merlin.compiler.semantic.target_binding import NativeCompilationError

    class Unavailable:
        def find_spec(self, fullname, *args):
            if fullname in ("merlin.compiler.backend", "merlin.compiler.frontend.inputs",
                            "merlin.compiler.semantic.search.exploration"):
                pytest.fail(f"dispatch loaded {fullname} before checking its limit")

    monkeypatch.setattr(sys, "meta_path", [Unavailable(), *sys.meta_path])
    native = EntryPoint(name="atlas", value="atlas_mlir_native.binding:AtlasNativeBinding",
                        group="merlin.native_target_compilers")
    with codegen_options(CodegenOptions(execution_instruction_limit=limit)):
        message = f"effective limit is {limit or 128_000_000:,}.*1,000,000 or use an authored deployment"
        with pytest.raises(NativeCompilationError, match=message):
            native.load().application_adapter({}, original_source_sha256="", source=None, staged=None,
                                              compile_inputs=None)
        with pytest.raises(NativeCompilationError, match=message):
            from atlas_mlir_native.application import AtlasApplicationAdapter
            AtlasApplicationAdapter.deployment_requirements([], None)
        with pytest.raises(NativeCompilationError, match=message):
            from atlas_mlir_native.quantized_loop_sizing import selected_route
            selected_route(None, None)
        with pytest.raises(NativeCompilationError, match=message):
            from atlas_mlir_native.quantized_loop import compile_source
            compile_source(None, None, target_source=None, destination=None, limits=None)


@pytest.mark.parametrize("field", ["planned_words", "encoded_words"])
def test_encoded_imem_refusal_preserves_the_recorded_instruction_limit(field):
    from atlas_mlir_native.restoration_budget import tiled_refusal_limit

    recorded = limits.FROZEN_FUNCTIONAL_INSTRUCTION_LIMIT
    sizing = dict(reason="encoded_instruction_memory", physical_instruction_limit=recorded,
                  program_word_limit=32768, planned_words=32769)
    sizing[field] = 32769
    assert tiled_refusal_limit(sizing, frame_overflow=False) == recorded
    for count, words in ((32768, 32768), (32770, 32769), (1, 0), (32769.0, 32768)):
        sizing[field], sizing["program_word_limit"] = count, words
        with pytest.raises(ValueError, match="construction refusal"):
            tiled_refusal_limit(sizing, frame_overflow=False)


def test_generated_binding_waits_while_running_and_times_out_only_when_idle(tmp_path):
    polls = limits.host_poll_budget(1_000_001)
    launch = authored_application._cast_launch(0, dict(address=4, bytes=2), dict(address=8), dict(address=12))
    header, binding = authored_application._driver(dict(outputs=[], provider={}, max_polls=polls,
        host_map=dict(imem_address=0, csr_address=0, imem_bytes=4)), dict(address=0, bytes=0), [])
    (tmp_path / "capsule_combined.h").write_text('#include "atlas_host.h"\n')
    (tmp_path / "deployment_adapter.h").write_text(header)
    source = tmp_path / "wait.c"
    source.write_text('''
#include "deployment_adapter.h"
#include <assert.h>
#include <string.h>
#include <stdio.h>
typedef struct { atlas_host *host; atlas_tile_memory_io io; size_t polls; } atlas_authored_context;
static const uint32_t tile_image_0[] = {0x73};
static const atlas_host_buffer tile_buffers_0[] = {
  {4, 2, ATLAS_HOST_DEVICE_READ}, {8, 4, ATLAS_HOST_DEVICE_WRITE}, {12, 4, ATLAS_HOST_DEVICE_WRITE}
};
static size_t busy, samples, reads;
static uint32_t halt = 5;
static uint32_t read_status(void *ctx, uintptr_t addr) {
  atlas_host *host = ctx;
  if (addr == ATLAS_CSR_RETIRED) return 0;
  assert(addr == ATLAS_CSR_STATUS);
  if (!host->active) return 1;
  return ++samples <= busy ? 0 : halt;
}
static void write_word(void *ctx, uintptr_t addr, uint32_t word) {}
static int stage(void *ctx, uintptr_t addr, const uint8_t *src, size_t n) { return 0; }
static int fetch(void *ctx, uintptr_t addr, uint8_t *dst, size_t n) {
  assert(!((atlas_host *)ctx)->active);
  ++reads;
  memset(dst, 0, n);
  return 0;
}
''' + launch + '''
static int merlin_forward(atlas_authored_context *ctx, const void **in, void **out, void *work, size_t n) {
  uint8_t input[2] = {0}, output[4];
  return atlas_cast_0(ctx, input, output, sizeof input, sizeof output);
}
''' + binding + '''
int main(void) {
  atlas_host host = {.map.imem_capacity_bytes = 4, .mmio = {read_status, write_word, &host}, .memory.coherent = 1};
  atlas_tile_memory_io io = {stage, fetch, &host};
  size_t polls = MERLIN_DEPLOYMENT_MAX_POLLS;
  assert(merlin_deployment_bind(&host, io, polls - 1) != 0);
  assert(merlin_deployment_bind(&host, io, polls) == 0);
  for (busy = polls - 1; busy <= polls + 1; ++busy) {
    samples = reads = 0;
    fprintf(stderr, "busy=%zu budget=%zu\\n", busy, polls);
    assert(merlin_deployment_run() == ATLAS_HOST_OK);
    assert(samples == busy + 1 && reads == 2 && !host.active);
  }
  samples = reads = 0;
  halt = 3;
  assert(merlin_deployment_run() == ATLAS_HOST_BAD_HALT);
  assert(samples == busy + 1 && !reads && !host.active);
  samples = 0;
  busy = 1;
  halt = 1;
  assert(merlin_deployment_run() == ATLAS_HOST_TIMEOUT);
  assert(samples == busy + polls && !reads && host.active);
  assert(merlin_deployment_run() != 0);
}
''')
    runtime = data_root() / "runtime"
    subprocess.run(["cc", "-O2", "-I", runtime, source, runtime / "atlas_host.c", "-o", tmp_path / "wait"],
                   check=True)
    subprocess.run([tmp_path / "wait"], check=True, timeout=30)


@pytest.mark.parametrize(("requested", "effective"), [(256_000_000, 128_000_000), (510_000, 510_000)])
def test_authored_budget_is_capped_before_image_proof(monkeypatch, tmp_path, requested, effective):
    from types import SimpleNamespace
    from atlas_mlir_native import restoration_budget

    def bound(*args, max_instructions):
        assert max_instructions == effective
        return dict(admitted=True, instruction_bound=effective - 1)

    monkeypatch.setattr(restoration_budget, "instruction_bound", bound)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "{}")
    for name in ("virtual.mlir", "machine.mlir"):
        (tmp_path / name).touch()
    with codegen_options(CodegenOptions(execution_instruction_limit=requested)):
        assert limits.functional_instruction_limit() == effective
        assert limits.functional_instruction_limit(SimpleNamespace(functional_instruction_limit=100)) == 100
        with pytest.raises(ValueError, match="functional instruction budget"):
            device_image.prove_instruction_budget(tmp_path, tmp_path)
