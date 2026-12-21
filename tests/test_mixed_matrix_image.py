"""Compile an authored PyTorch program with two independent matrix contracts."""

from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_mixed_matrix_capture_runs_with_two_exact_results(tmp_path):
    spec = os.environ.get("MERLIN_OOT_DESIGN")
    runner = os.environ.get("MERLIN_PENGUIN_PERFMODEL")
    if not spec or not runner or not (Path(os.environ.get("ATLAS_OOT_BIN_DIR", ROOT / "build/bin")) / "atlas-opt").is_file():
        pytest.skip("set the Atlas spec and Penguin executable and build the native compiler")
    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m")
    pytest.importorskip("atlas_mlir_native")
    from m2m.api import convert
    from m2m.bundle import write_manifest, write_program
    from m2m.contract_tile import register_implementation, tile

    from atlas_mlir_native.mxu1_capture import abstract_tile, reference_tile
    from atlas_mlir_native.tile_reference import ordered_fp8_tile
    from merlin.common.digest import sha256_file, write_pretty_json
    from merlin.compiler.interface.tiles import RECIPE_SET, reference_recipe
    from merlin.contracts import load_design
    from merlin.oot.grading.probe import compile as compile_oot
    from merlin.oot.repository.hooks import lower
    from merlin.testgen.workload.tile_references import tile_result

    design_path = Path(spec).resolve()
    runner = Path(runner).resolve()
    design = load_design(design_path)
    mappings = ("mxu0_matmul", "mxu1_matmul")
    recipes = [reference_recipe(design, mapping) for mapping in mappings]
    first, second = [(design.name, recipe["mapping"], recipe["design_sha256"], recipe["contract_sha256"])
                     for recipe in recipes]
    register_implementation(*first, ordered_fp8_tile, fake=tile_result((32, 32), torch.bfloat16))
    register_implementation(*second, reference_tile, fake=abstract_tile)

    class Products(torch.nn.Module):
        def forward(self, activation, left, right):
            return tile(activation, left, *first), tile(activation, right, *second)

    rng = torch.Generator().manual_seed(202)
    codes = torch.tensor([0, 8, 30, 44, 53, 55, 56, 68, 162, 181, 184, 193], dtype=torch.uint8)
    inputs = tuple(codes[torch.randint(len(codes), (32, 32), generator=rng)].view(torch.float8_e4m3fn)
                   for _ in range(3))
    model = Products().eval()
    exported = torch.export.export(model, inputs)
    result = convert(exported, inputs)
    assert not result.opaque_calls
    expected = model(*inputs)
    bundle = tmp_path / "bundle"
    entry = write_program(bundle / "forward", mlir_text=result.mlir_text, arguments=result.arguments, outputs=expected)
    recipe = {"schema": RECIPE_SET, "contracts": recipes}
    recipe_path = bundle / "recipe.json"
    write_pretty_json(recipe_path, recipe)
    write_manifest(bundle, {"format": "as_authored", "workload": {"name": "mixed_matrix"},
                            "programs": [{"name": "forward", "dir": "forward",
                                          "census": {"integer_contractions": 0}, **entry}],
                            "quantization": {"recipe": {"path": recipe_path.name, "schema": RECIPE_SET,
                                                        "sha256": sha256_file(recipe_path)}}})
    output = tmp_path / "lowered"
    assert lower(ROOT, bundle, [design], output, check_level="final")["ok"]
    source = output / "forward/interface.mlir"
    compiled = tmp_path / "compiled"
    record = compile_oot(ROOT, source, compiled, context=source.with_name("context.json"), design=design_path)
    assert record["mappings"] == list(mappings)
    counts = record["device_image"]["instruction_counts"]
    assert counts["VMATMUL_MXU0"] == counts["VMATMUL_MXU1"] == 1

    def serialize(values):
        return tuple(value.contiguous().view(torch.uint8).numpy().tobytes() for value in values)

    def replay(changed):
        activation = torch.frombuffer(bytearray(changed), dtype=torch.float8_e4m3fn).reshape(32, 32)
        return serialize(model(activation, *inputs[1:]))

    arguments, goldens = serialize(inputs), serialize(expected)
    image, signature = check_pair(tmp_path, source, compiled, design, runner, arguments, goldens, replay, 0)
    assert "mxu0_matmul" in image.record["mappings"]
    check_early_pop(tmp_path, image, design, signature, runner, arguments, goldens)


def check_pair(tmp_path, source, compiled, design, runner, inputs, expected, replay, offset, *, live=0):
    from atlas_mlir.exactness.penguin_model import verify_runner
    from merlin.runtime.device_image import emit_image_call, image_binder, link_image_calls, load_image
    from tools.check_penguin_image import check

    linked = tmp_path / "linked.mlir"
    image = load_image(compiled / "compile.json", design)
    signature = emit_image_call(source, compiled / "compile.json", linked, design=design)
    binder = image_binder(ROOT, design=design, penguin=runner)
    invoke = link_image_calls(linked, design=design, bind=binder)
    digest = sha256(image.code).hexdigest()
    runner_digest = verify_runner(runner)

    def execute(name, arguments, goldens):
        timings = []
        actual = invoke(list(arguments), timings.append)
        timing, = timings
        assert timing["halt"] == "ecall" and timing["image_sha256"] == digest
        assert timing["numerics"] == "rtl" and timing["executable_sha256"] == runner_digest
        timing["golden_sha256"] = [sha256(g).hexdigest() for g in goldens]
        timing["output_sha256"] = [sha256(g).hexdigest() for g in actual]
        (tmp_path / f"{name}.json").write_text(json.dumps(timing, indent=2))
        return actual

    def grade(name, arguments, goldens, *, interlocked=True):
        result = check(image, arguments, goldens, tmp_path / name, runner=runner,
                       runner_sha256=runner_digest, interlocked=interlocked, design=design, signature=signature)
        assert result["completed"] and result["image_sha256"] == digest
        assert result["model"]["numerics"] == "rtl" and result["model"]["cycles"] > 0
        assert result["golden_sha256"] == [sha256(g).hexdigest() for g in goldens]
        assert result["passed"] == result["memory_exact"]
        return result

    actual = execute("invoke", inputs, expected)
    assert actual == expected
    exact = grade("exact", inputs, expected)
    assert exact["passed"]
    assert grade("strict", inputs, expected, interlocked=False)["passed"]

    activation = bytearray(inputs[live])
    activation[offset] ^= 0x80
    changed = (*inputs[:live], bytes(activation), *inputs[live + 1:])
    independent = replay(changed[live])
    assert independent != expected
    negative = execute("invoke-flip", changed, expected)
    assert negative == independent and negative != expected
    replayed = grade("replay", changed, independent)
    mismatch = grade("mismatch", changed, expected)
    assert replayed["passed"] and not mismatch["passed"]
    assert mismatch["actual_memory_sha256"] == replayed["expected_memory_sha256"]

    wrong = (bytes([expected[0][0] ^ 1]) + expected[0][1:], *expected[1:])
    assert actual != wrong
    corrupt = grade("corrupt", inputs, wrong)
    assert not corrupt["passed"]
    assert corrupt["actual_memory_sha256"] == exact["expected_memory_sha256"]
    return image, signature


def test_vector_image_checks_signature_and_live_input(tmp_path):
    import torch
    from merlin.compiler.frontend import ir
    from merlin.compiler.interface.unary import emit
    from merlin.compiler.placement import outlined
    from merlin.contracts import load_design
    from merlin.oot.grading.probe import compile as compile_oot
    from merlin.oot.repository import hooks, manifest
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region

    spec = Path(os.environ["MERLIN_OOT_DESIGN"])
    design = load_design(spec)
    typ = builtin.TensorType(builtin.bf16, (32, 32))
    block = Block(arg_types=[typ])
    empty, pack = emit(block.args[0], "scaled_e4m3_rne", scale_code=127)
    result = pack.results[0]
    block.add_ops([empty, pack, func.ReturnOp(result)])
    module = builtin.ModuleOp([])
    outlined.stamp(module, {design.name: design.sha256})
    entry = func.FuncOp("forward", ([typ], [result.type]))
    module.body.block.add_op(entry)
    attrs = {"unit": builtin.StringAttr(design.name), "mapping": builtin.StringAttr("pack_fp8"),
             "kind": builtin.StringAttr("elementwise"), "sites": builtin.ArrayAttr([]),
             "resident": builtin.DenseArrayBase.from_list(builtin.i64, []),
             "resident_results": builtin.DenseArrayBase.from_list(builtin.i64, [])}
    call = outlined.insert(module, list(entry.args), [result.type], Region(block), attrs)
    entry.body.block.add_ops((call, func.ReturnOp(*call.results)))
    outlined.verify(module, [design])
    source = tmp_path / "input.mlir"
    source.write_text(ir.print_generic(module))
    context = tmp_path / "context.json"
    config = hooks.context(hooks.load(ROOT, manifest.load(ROOT)))
    config["designs"] = {design.name: str(spec)}
    context.write_text(json.dumps(config))
    compiled = tmp_path / "compiled"
    compile_oot(ROOT, source, compiled, context=context, design=spec)

    def replay(data):
        values = torch.frombuffer(bytearray(data), dtype=torch.bfloat16)
        return (values.to(torch.float8_e4m3fn).view(torch.uint8).numpy().tobytes(),)

    data = torch.ones((32, 32), dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes()
    runner = Path(os.environ["MERLIN_PENGUIN_PERFMODEL"])
    check_pair(tmp_path, source, compiled, design, runner, (data,), replay(data), replay, 1)


def check_early_pop(tmp_path, image, design, signature, runner, inputs, expected):
    from dataclasses import replace
    import struct

    from atlas_mlir.exactness.penguin_model import verify_runner
    from merlin.contracts import isa
    from tools.check_delay_floors import check_floors
    from tools.check_penguin_image import check

    modes = design.isa["instructions"]
    words = [isa.decode(modes, w) for w, in struct.iter_unpack("<I", image.code)]
    pop = next(i for i, (name, _) in enumerate(words) if name == "VMATPOP_BF16_MXU0")
    delay = max(i for i, (name, _) in enumerate(words[:pop]) if name == "DELAY")
    code = bytearray(image.code)
    cycles = words[delay][1]["cycles"]
    struct.pack_into("<I", code, 4 * delay, isa.encode(modes, "DELAY", {"cycles": cycles - 1}))
    violation, = check_floors(design, code)
    assert violation["producer"] == "VMATMUL_MXU0" and violation["reader_word"] == pop
    assert violation["distance"] == violation["floor"] - 1
    result = check(replace(image, code=bytes(code)), inputs, expected, tmp_path / "early", runner=runner,
                   runner_sha256=verify_runner(runner), interlocked=False, design=design, signature=signature)
    assert not result["passed"] and not result["completed"]
    assert f"#{pop} vmatpop" in result["model"]["error"] and "RAW" in result["model"]["error"]


@pytest.mark.parametrize("mapping", ["mxu1_matmul", "bias", "scale", "relu"])
def test_standalone_witness(tmp_path, mapping):
    import torch
    from merlin.compiler.frontend import ir
    from merlin.compiler.interface.elementwise import witness
    from merlin.compiler.interface.tiles import tile_program
    from merlin.contracts import load_design
    from merlin.oot.grading.probe import compile as compile_oot
    from merlin.oot.repository import hooks, manifest
    from xdsl.dialects.arith import ConstantOp
    from xdsl.dialects.builtin import FloatAttr, bf16

    from atlas_mlir.exactness.penguin_model import verify_runner
    from test_hardware_goldens import goldens
    from tools.check_penguin_image import check

    spec = Path(os.environ["MERLIN_OOT_DESIGN"])
    design = load_design(spec)
    runner = Path(os.environ["MERLIN_PENGUIN_PERFMODEL"])
    hw = goldens.hardware()
    if mapping == "mxu1_matmul":
        text = tile_program(design, mapping, outlined=True)
        inputs = tuple((bytes(prefix) + bytes(28)) * 32 for prefix in
                       ([0x50, 0xd0, 0x09, 0x88], [0x50, 0x50, 0x09, 0x0a]))
    else:
        operation = {"scale": "multiply", "bias": "add", "relu": "clear_negative_bf16"}[mapping]
        module = ir.parse(witness(design, mapping, operation, 32))
        if mapping == "scale":
            literal, = (op for op in module.walk() if isinstance(op, ConstantOp))
            literal.properties["value"] = FloatAttr(2.0 ** -3, bf16)
        text = ir.print_generic(module)
        lanes = [0x3f80, 0x7f80, 0x8000, 0, 0x0080, 0xffc1, 0x000c, 0x0014]
        inputs = (torch.tensor(lanes * 128, dtype=torch.uint16).numpy().tobytes(),)
        if mapping == "bias":
            row = [0x3bc0, 0xff80, 0x8000, 0, *range(28)]
            inputs += (torch.tensor(row, dtype=torch.uint16).numpy().tobytes(),)

    def replay(data, alternate=False):
        if mapping == "mxu1_matmul":
            a, b = (torch.frombuffer(bytearray(x), dtype=torch.uint8).reshape(32, 32) for x in (data, inputs[1]))
            result = hw.accumulate(a, b, "mxu1", compile=False, ipt_variant="model47" if alternate else "numba")
        else:
            x = torch.frombuffer(bytearray(data), dtype=torch.uint16).reshape(32, 32)
            if mapping == "scale":
                result = hw.readout(x.int(), torch.tensor(-3))
            elif mapping == "bias":
                y = torch.tensor(row, dtype=torch.uint16)
                result = ((x.view(torch.bfloat16) + y.view(torch.bfloat16)).view(torch.int16)
                          if alternate else hw.vadd_trunc(x.int(), y.int()))
            else:
                result = (torch.relu(x.view(torch.bfloat16)).view(torch.int16)
                          if alternate else x.view(torch.int16).clamp_min(0))
        return (result.short().numpy().tobytes(),)

    source = tmp_path / "interface.mlir"
    source.write_text(text)
    context = tmp_path / "context.json"
    cfg = hooks.context(hooks.load(ROOT, manifest.load(ROOT)))
    cfg["designs"] = {design.name: str(spec)}
    context.write_text(json.dumps(cfg))
    compiled = tmp_path / "compiled"
    compile_oot(ROOT, source, compiled, context=context, design=spec)
    expected = replay(inputs[0])
    image, signature = check_pair(tmp_path, source, compiled, design, runner, inputs, expected, replay,
                                  0 if mapping == "mxu1_matmul" else 1)
    if mapping != "scale":
        wrong = replay(inputs[0], alternate=True)
        assert wrong != expected
        refused = check(image, inputs, wrong, tmp_path / "alternate", runner=runner,
                        runner_sha256=verify_runner(runner), interlocked=True, design=design, signature=signature)
        assert refused["completed"] and not refused["memory_exact"] and not refused["passed"]
