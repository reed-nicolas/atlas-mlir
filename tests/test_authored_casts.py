"""Bit-level qualification of the default authored floating-point conversions."""

import os

import numpy as np
import pytest

from atlas_mlir_native.families import source_family
from atlas_mlir_native.reference_eval.evaluator import Tensor, _convert, _device_site_rules


NARROW_WORDS = np.array([
    0x3F800000, 0x00000000, 0x80000000, 0x00000001, 0x00008000, 0x00008001,
    0x007FFFFF, 0x00800000, 0x3F807FFF, 0x3F808000, 0x3F808001, 0x3F818000,
    0xBF808000, 0xBF818000, 0x7F7F7FFF, 0x7F7F8000, 0xFF7FFFFF,
    0x7F800000, 0xFF800000, 0x7F800001, 0x7FC00001, 0xFF810000, 0xFFFFFFFF,
], dtype=np.uint32)

NARROW_EXPECTED = np.array([
    0x3F80, 0x0000, 0x8000, 0x0000, 0x0000, 0x0001, 0x0080, 0x0080, 0x3F80,
    0x3F80, 0x3F81, 0x3F82, 0xBF80, 0xBF82, 0x7F7F, 0x7F80, 0xFF80, 0x7F80,
    0xFF80, 0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0,
], dtype=np.uint16)


def test_narrowing_reference_includes_c10_special_values():
    row = source_family("aten.to.dtype", "f32_to_bf16")
    result = _convert(Tensor(NARROW_WORDS, "f32"), "bf16", cast_policy=row.cast[2])
    np.testing.assert_array_equal(result.raw, NARROW_EXPECTED)


def test_narrowing_is_the_identity_on_admitted_readout_words():
    row = source_family("aten.to.dtype", "f32_to_bf16")
    words = np.arange(1 << 16, dtype=np.uint32)
    admitted = (words & 0x7fff) < 0x7f80
    narrowed = _convert(Tensor(words << 16, "f32"), "bf16", cast_policy=row.cast[2]).raw
    assert admitted.sum() == 65_280
    np.testing.assert_array_equal(narrowed[admitted], words[admitted])
    assert (narrowed[~admitted] != words[~admitted]).sum() == 253


def test_widening_is_exact_on_every_bf16_word():
    row = source_family("aten.to.dtype", "bf16_to_f32")
    words = np.arange(1 << 16, dtype=np.uint32)
    widened = _convert(Tensor(words.astype(np.uint16), "bf16"), "f32", cast_policy=row.cast[2]).raw
    np.testing.assert_array_equal(widened, words << 16)


@pytest.mark.parametrize("name", ("f32_to_bf16", "bf16_to_f32"))
@pytest.mark.parametrize("target", ("aten.to.dtype", "aten._to_copy.default"))
def test_authored_cast_uses_the_shared_source_claim_check(name, target):
    row = source_family(target, name)
    src, dst, _ = row.cast
    ref = "value:x"
    operand = Tensor(np.zeros(3, np.uint32 if src == "f32" else np.uint16), src)
    def cast_to(dtype):
        args, kwargs = ([{"value_id": ref}, dtype], {}) if target == "aten.to.dtype" else (
            [{"value_id": ref}], {"dtype": dtype})
        actual = [operand, dtype] if target == "aten.to.dtype" else [operand]
        return dict(target=target, args=args, kwargs=kwargs,
                    results=[{"id": "value:cast", "dtype": dst, "shape": [3]}]), actual

    node, args = cast_to(dst)
    producers = {ref: {"results": [{"id": ref}]}}
    rules = {"device_source_sites": {"cast": name}}
    selected = _device_site_rules(node, rules, args, node["kwargs"], producers, {})
    assert selected["source_family"] == name
    with pytest.raises(ValueError, match="dtype differs from the selected row"):
        wrong, wrong_args = cast_to(src)
        _device_site_rules(wrong, rules, wrong_args, wrong["kwargs"], producers, {})
    with pytest.raises(ValueError, match="operand maps differ"):
        forged = {**rules, "device_source_operand_maps": {"cast": [[False]]}}
        _device_site_rules(node, forged, args, node["kwargs"], producers, {})


@pytest.mark.skipif(not os.getenv("ATLAS_PENGUIN_ROOT") or not os.getenv("ATLAS_OOT_BIN_DIR"),
                    reason="requires pinned Penguin and Atlas tools")
@pytest.mark.parametrize(("name", "cap"), (("f32_to_bf16", 52_224), ("bf16_to_f32", 43_520)))
@pytest.mark.usefixtures("frozen_instruction_cap")
def test_authored_cast_images_run_full_slices_and_tail(tmp_path, name, cap):
    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_at
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _cast_phase
    from atlas_mlir_native.authored_images import ImageSelection

    binaries = bin_dir()
    design = deployment_design(None)
    row = source_family("aten.to.dtype", name)
    if name == "f32_to_bf16":
        high = np.arange(65536, dtype=np.uint32) << 16
        low = np.array([0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF], dtype=np.uint32)
        rng = np.random.default_rng(20261212)
        words = np.concatenate([(high[:, None] | low).ravel(), high | rng.integers(0, 65536, high.size, dtype=np.uint32)])
        inputs = np.concatenate([words, rng.integers(0, 1 << 32, cap - words.size % cap + 35, dtype=np.uint32)])
        outputs = _convert(Tensor(inputs, "f32"), "bf16", cast_policy=row.cast[2]).raw
        assert inputs.size % cap == 35 and np.unique(outputs[-35:]).size == 35
        byte_in_slice = 2
        byte_in_result = 0
    else:
        inputs = np.arange(65536, dtype=np.uint16)
        outputs = inputs.astype(np.uint32) << 16
        byte_in_slice = 0
        byte_in_result = 2
    tiles = ImageSelection(design, binaries).candidates
    binary = penguin_identity()["binary"]
    _, launches, traffic = _cast_phase(tiles, row, (inputs.size,), "test_cast")
    discard, discarded_launches, discarded_traffic = _cast_phase(
        tiles, row, (inputs.size,), "discard_cast", discard=True)
    assert discarded_launches == launches and discarded_traffic == traffic
    assert "outputs[0]" not in discard and "NULL, " in discard
    assert len(launches) == -(-inputs.size // cap) and len(tiles) == 2
    assert tuple(key[-1] for key in tiles) == (cap, inputs.size % cap)
    by_index = {tile[0]: tile for tile in tiles.values()}
    observed = [0, 0]
    for start, index in zip(range(0, inputs.size, cap), launches, strict=True):
        _, image, ([source], (result, status)), _, _ = by_index[index]
        raw = inputs[start:start + cap].tobytes()
        expected = outputs[start:start + cap].tobytes()
        guard = bytes([0xA5]) * 32
        frame = guard + raw.ljust(source["bytes"], b"\0") + guard * ((result["bytes"] + 64) // 32)
        base = source["address"] - len(guard)
        out = result["address"] - base
        flag = status["address"] - base
        run, positive = run_at(image, base, frame, binary=binary, interlocked=True)
        assert run.halted and run.halt in ("ecall", "ebreak")
        assert positive[out:out + len(expected)] == expected
        assert positive[flag:flag + 32] == bytes(32)
        assert positive[:32] == positive[-32:] == guard
        for axis, kind in enumerate(("load", "store")):
            observed[axis] += sum(event["bytes"] for event in run.dma if event["op"] == kind)
        if start == 0:
            changed = bytearray(frame)
            changed[32 + byte_in_slice] ^= 1
            retry, negative = run_at(image, base, changed, binary=binary, interlocked=True)
            changed_output = bytearray(expected)
            changed_output[byte_in_result] ^= 1
            assert retry.halted and retry.halt in ("ecall", "ebreak")
            assert negative[out:out + len(expected)] == changed_output
            assert negative[flag:flag + 32] == bytes(32)
            assert negative[:32] == negative[-32:] == guard
    assert tuple(observed) == traffic


@pytest.mark.skipif(not os.getenv("ATLAS_PENGUIN_ROOT") or not os.getenv("ATLAS_OOT_BIN_DIR"),
                    reason="requires pinned Penguin and Atlas tools")
@pytest.mark.usefixtures("frozen_instruction_cap")
def test_ddr_cast_streams_every_slice_in_order_past_the_window(tmp_path):
    import ctypes as ct
    from hashlib import sha256
    import subprocess

    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.toolchain import bin_dir, data_root
    from atlas_mlir_native.authored_application import _cast_phase, _tile_source
    from atlas_mlir_native.authored_images import ImageSelection, ImageTiles
    from tools.run_model_images import EXACT, bind

    root = data_root()
    bind(EXACT, root)
    from penguin_runtime import PenguinFunctionalRuntime

    selection = ImageSelection(deployment_design(None), bin_dir())
    geometry = selection.geometry
    row = source_family("aten.to.dtype", "bf16_to_f32")
    count, stream = 170 * 512 + 77, ("cast", "bf16_to_f32", 101 * 512)
    pattern = lambda n: (np.arange(n, dtype=np.uint32) * 40503 % 65536).astype("<u2")
    values = pattern(count)

    def publish(name, refusals, size=count):
        tiles = ImageTiles(selection, building=True)
        tiles.layout_refusals = set(refusals)
        phase, launches, traffic = _cast_phase(tiles, row, (size,), "phase")
        _, images, ports, vpu, residency = zip(*tiles.values(), strict=True)
        plans = {}
        for raw, (inputs, outputs) in zip(images, ports, strict=True):
            plans[sha256(raw).hexdigest()] = dict(
                input_addresses=[p["address"] for p in inputs], input_payload_bytes=[p["bytes"] for p in inputs],
                output_addresses=[outputs[0]["address"]], resident_vmem=None,
                output_bytes=outputs[-1]["address"] + outputs[-1]["bytes"] - outputs[0]["address"])
        source = tmp_path / f"{name}.c"
        source.write_text('#include "atlas_host.h"\n#include <string.h>\n'
                          + _tile_source(geometry, images, ports, vpu, residency, tiles) + phase + '''
int run(atlas_host_read32 read32, atlas_host_write32 write32, atlas_tile_write write,
        atlas_tile_read read, const void *const *inputs, void *const *outputs) {
  atlas_host host;
  atlas_host_map map = {0x20000, 0x40000, 0x20000};
  atlas_host_mmio mmio = {read32, write32, 0};
  atlas_host_memory memory = {1, 0, 0};
  atlas_authored_context ctx = {.host = &host, .io = {write, read, 0}, .polls = 16};
  int status = atlas_host_init(&host, map, mmio, memory);
  return status ? status : phase(&ctx, inputs, outputs);
}
''')
        shared = source.with_suffix(".so")
        subprocess.run(["cc", "-shared", "-fPIC", "-I", root / "runtime", source,
                        root / "runtime/atlas_host.c", "-o", shared], check=True)
        return tiles, launches, traffic, (ct.CDLL(str(shared)).run, list(images), plans)

    def execute(entry, words):
        run, images, plans = entry
        deployment = dict(provider={}, calls=[dict(launches_per_invocation=0)])
        runtime = PenguinFunctionalRuntime(root, None, images, tmp_path / f"run-{len(list(tmp_path.iterdir()))}",
                                           image_plans=plans, memory_base=geometry.input_base,
                                           memory_bytes=1 << 20, trace_payloads=False, deployment=deployment)
        run.argtypes = [*map(type, runtime.callbacks), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
        result = np.zeros(words.size, dtype="<u4")
        assert run(*runtime.callbacks, (ct.c_void_p * 1)(words.ctypes.data),
                   (ct.c_void_p * 1)(result.ctypes.data)) == 0, runtime.errors
        return result, runtime.finish()

    streamed, launches, traffic, entry = publish("stream", ())
    tail = ("cast", "bf16_to_f32", 69 * 512 + 77)
    assert [key[-1] for key in streamed] == [101 * 512, 69 * 512 + 77] and streamed.layout_streams == {stream, tail}
    assert len(launches) == 2 and traffic == (175_104, 350_272)
    windowed, window_launches, _, reference = publish("window", (stream,))
    assert [key[-1] for key in windowed] == [85 * 512, 77] and len(window_launches) == 3
    expected = values.astype("<u4") << 16
    for program, slices in ((entry, 2), (reference, 3)):
        actual, record = execute(program, values)
        np.testing.assert_array_equal(actual, expected)
        assert len(record["launches"]) == slices
    changed = values.copy()
    changed[60_000] ^= 0x0100
    actual, _ = execute(entry, changed)
    assert np.flatnonzero(actual != expected).tolist() == [60_000]
    assert actual[60_000] == expected[60_000] ^ 0x0100_0000

    size, tail = 95_821, ("cast", "bf16_to_f32", 95_821 - 101 * 512)
    for name in ("layout", "proof"):
        if name == "proof":
            selection._refusals[tail] = "injected tail refusal"
        tiles, launches, _, program = publish(f"tail-{name}", (tail,) if name == "layout" else (), size)
        assert [key[-1] for key in tiles] == [85 * 512, size - 170 * 512] and len(launches) == 3
        actual, record = execute(program, pattern(size))
        np.testing.assert_array_equal(actual, pattern(size).astype("<u4") << 16)
        assert len(record["launches"]) == 3


@pytest.mark.skipif(not os.getenv("ATLAS_OOT_BIN_DIR"), reason="requires Atlas tools")
@pytest.mark.parametrize("refusal", ("every", "proof", "layout"))
def test_refused_ddr_cast_stream_steps_down_above_the_window(monkeypatch, refusal):
    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native import exact_float_application, exact_float_device, limits
    from atlas_mlir_native.authored_application import _cast_phase
    from atlas_mlir_native.authored_images import ImageSelection

    plan, frames, probed = exact_float_application.prepare_plan, [], []

    def recorded(source, **kwargs):
        schedule = plan(source, **kwargs)
        frame = kwargs.get("io_memory_bytes") or exact_float_device.prepare_source_plan(
            source, io_memory_base=kwargs["io_memory_base"]).descriptor()["io_memory_bytes"]
        frames.append((frame, len(schedule.launches)))
        return schedule

    def launches(prepare):
        tiles = ImageSelection(deployment_design(None), bin_dir()).candidates
        prepare(tiles)
        frames.clear()
        row = source_family("aten.to.dtype", "bf16_to_f32")
        return len(_cast_phase(tiles, row, (1 << 20,), "phase")[1])

    monkeypatch.setattr(limits, "DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT", 128_000_000)
    monkeypatch.setattr(exact_float_application, "prepare_plan", recorded)
    window = launches(lambda tiles: setattr(tiles, "admits", lambda key, build, **_: probed.append(key) or False))
    (floor, expected), *streams = frames
    assert window == expected and len(streams) > 1 and all(frame > floor for frame, _ in streams)
    if refusal == "every":
        return
    refuse = {"proof": lambda tiles: tiles.selection._refusals.update({probed[0]: "injected proof refusal"}),
              "layout": lambda tiles: tiles.layout_refusals.add(probed[0])}[refusal]
    assert streams[0][1] <= launches(refuse) < window


@pytest.mark.parametrize("refusal", (None, "extra_reader", "source_binding", "image"))
def test_fp32_cast_fold_requires_exact_edges_and_image_proof(tmp_path, refusal):
    from m2m.ir.decompositions import _elementwise
    from xdsl.dialects import arith, builtin, func
    from xdsl.ir import Block, Region
    from xdsl.printer import Printer

    from atlas_mlir_native.mixed_authored import AuthoredSource

    shape = (4, 8)
    bf16 = builtin.TensorType(builtin.bf16, shape)
    f32 = builtin.TensorType(builtin.f32, shape)
    block = Block(arg_types=(bf16, f32))
    left, right = block.args
    str_attr = builtin.StringAttr
    array = builtin.ArrayAttr

    def result_binding(name, position=0):
        return builtin.DictionaryAttr({
            "site": str_attr(name),
            "index": builtin.IntegerAttr(0, 64),
            "position": builtin.IntegerAttr(position, 64),
        })

    def row(name, target, inputs, kind, compute):
        def body(values, _):
            insn = compute(*values)
            return [insn], insn.results[0]
        ops, value = _elementwise(inputs, kind, body)
        ops[-1].attributes.update({
            "prov.aten": str_attr(target),
            "prov.original_sites": array([str_attr(name)]),
            "prov.source_results": array([result_binding(name)]),
        })
        block.add_ops(ops)
        return value

    widened = row("widen", "aten.to.dtype", [left], f32, lambda value: arith.ExtFOp(value, builtin.f32))
    summed = row("sum", "aten.add.Tensor", [widened, right], f32, arith.AddfOp)
    narrowed = row("narrow", "aten.to.dtype", [summed], bf16, lambda value: arith.TruncFOp(value, builtin.bf16))
    returns = [narrowed, summed, widened] if refusal == "extra_reader" else [narrowed]
    block.add_op(func.ReturnOp(*returns))
    source = func.FuncOp("forward", ([bf16, f32], [value.type for value in returns]), Region(block))
    source.attributes["prov.source_results"] = array([result_binding("left"), result_binding("right", 1)])
    path = tmp_path / "source.mlir"
    with path.open("w") as stream:
        Printer(stream=stream, print_generic_format=True).print_op(builtin.ModuleOp([source]))

    binding = {"atlas": {"calls": [], "fp32_binary_sites": {
        "sum": dict(family="fp32_add", maps=[[0, 1], [0, 1]], operands=["widen", "right"], types=["f32", "f32"]),
    }, "fp32_cast_sites": {
        "widen": dict(family="bf16_to_f32", shape=shape, operand="left", operand_single_use=True,
                      sole_reader="elsewhere" if refusal == "source_binding" else "sum"),
        "narrow": dict(family="f32_to_bf16", shape=shape, operand="sum",
                       operand_single_use=refusal != "source_binding"),
    }}}

    class Selection:
        onchip = False

        def __init__(self):
            self.excluded = set()
            self.optional = {}

        def allows(self, builder, *args, **_kwargs):
            return refusal != "image" or builder.__name__ != "_fp32_phase" or args[1].results[0].type == f32

    adapter = AuthoredSource(path, arguments=(), values=(), receipt=binding, image_selection=Selection())
    selected = [command for command in adapter.commands if command["target"] == "device"]
    if refusal is None:
        command, = selected
        assert command["op"] == "vpu.fp32_add" and command["reads"] == ["arg0", "arg1"]
        assert adapter.slots[command["writes"][0]].type == bf16
        assert len(adapter.fp32_casts[adapter.nodes[command["key"]]]) == 2
    else:
        assert [command["op"] for command in selected] == ["vpu.bf16_to_f32", "vpu.fp32_add", "aten.to.dtype"]
        assert not adapter.fp32_casts


@pytest.mark.parametrize("refusal", (None, "declined", "extra_reader", "source_binding", "producer"))
@pytest.mark.parametrize("producer", ("pv", "add"))
def test_readout_cast_fold_is_offered_for_its_sole_reader(tmp_path, monkeypatch, producer, refusal):
    from m2m.ir.decompositions import _elementwise
    from xdsl.dialects import arith, builtin, func
    from xdsl.ir import Block, Region
    from xdsl.printer import Printer

    from atlas_mlir_native import mixed_linalg
    from atlas_mlir_native.mixed_authored import AuthoredSource
    from atlas_mlir_native.source_ops import PVMatmulOp

    shape = (2, 3, 5)
    str_attr, array = builtin.StringAttr, builtin.ArrayAttr
    exponent = builtin.TensorType(builtin.i32, ())
    wide, narrow = builtin.TensorType(builtin.f32, shape), builtin.TensorType(builtin.bf16, shape)
    source_type, cast_type = (wide, narrow) if producer == "pv" else (narrow, wide)
    if producer == "pv":
        block = Block(arg_types=(builtin.TensorType(builtin.i8, (2, 3, 4)), exponent,
                                 builtin.TensorType(builtin.i8, (2, 5, 4)), exponent, wide))
        names = ("p", "pe", "v", "ve", "x")
    else:
        block = Block(arg_types=(narrow, narrow, narrow))
        names = ("a", "b", "x")

    def result_binding(name, position=0):
        return builtin.DictionaryAttr({
            "site": str_attr(name),
            "index": builtin.IntegerAttr(0, 64),
            "position": builtin.IntegerAttr(position, 64),
        })

    def generic(name, target, inputs, kind, compute):
        def body(values, _):
            insn = compute(*values)
            return [insn], insn.results[0]
        ops, value = _elementwise(inputs, kind, body)
        ops[-1].attributes.update({
            "prov.aten": str_attr(target),
            "prov.original_sites": array([str_attr(name)]),
            "prov.source_results": array([result_binding(name)]),
        })
        block.add_ops(ops)
        return value

    calls = []
    if producer == "pv":
        schema = "atlas::pv_matmul(Tensor p_codes, Tensor p_exp, Tensor vt_codes, Tensor v_exp, SymInt pop_shift=0) -> Tensor"
        pv = PVMatmulOp.build(operands=block.args[:4], result_types=[wide], attributes={
            "m2m.schema": str_attr(schema), "m2m.literal.pop_shift": str_attr("0"), "code_dtype": str_attr("uint8"),
            "exponent_dtype": str_attr("int32"), "weight_format": str_attr("atlas_e4m3"),
            "prov.original_sites": array([str_attr("pv")]), "prov.aten": str_attr("atlas.pv_matmul.default"),
        })
        block.add_op(pv)
        result = pv.results[0]
        calls.append(dict(target="atlas.pv_matmul.default", schema=schema, node_id="pv", literals={"pop_shift": 0},
                          operands=[dict(input_index=None, node_id=name, result_index=0) for name in names[:4]]))
        cast = lambda value: arith.TruncFOp(value, builtin.bf16)
    else:
        result = generic("add", "aten.add.Tensor", list(block.args[:2]), narrow, arith.AddfOp)
        cast = lambda value: arith.ExtFOp(value, builtin.f32)
    family = "f32_to_bf16" if producer == "pv" else "bf16_to_f32"
    casted = generic("cast", "aten.to.dtype", [block.args[-1] if refusal == "producer" else result], cast_type, cast)
    returns = [casted, result] if refusal in ("extra_reader", "producer") else [casted]
    block.add_op(func.ReturnOp(*returns))
    source = func.FuncOp("forward", ([arg.type for arg in block.args], [value.type for value in returns]), Region(block))
    source.attributes["prov.source_results"] = array([result_binding(name, i) for i, name in enumerate(names)])
    path = tmp_path / "source.mlir"
    with path.open("w") as stream:
        Printer(stream=stream, print_generic_format=True).print_op(builtin.ModuleOp([source]))

    binding = {"atlas": {"calls": calls, "fp32_cast_sites": {
        "cast": dict(family=family, shape=shape, operand="x" if refusal == "producer" else producer,
                     operand_single_use=refusal != "source_binding"),
    }}}

    class Selection:
        onchip = False

        def __init__(self):
            self.excluded = set()
            self.optional = {}

        def allows(self, *_args, **_kwargs):
            return True

    offered, choose = [], mixed_linalg.select_cover

    def select_cover(sites, rows, baseline):
        offered.extend(row for row in rows if row["id"].startswith("offer"))
        return list(baseline) if refusal == "declined" else choose(sites, rows, baseline)

    monkeypatch.setattr(mixed_linalg, "select_cover", select_cover)
    adapter = AuthoredSource(path, arguments=(), values=(), receipt=binding, image_selection=Selection())
    selected = [command for command in adapter.commands if command["target"] == "device"]
    assert len(offered) == (refusal in (None, "declined"))
    if refusal is None:
        command, = selected
        root = adapter.nodes[command["key"]]
        assert command["reads"] == [f"arg{i}" for i in range(len(names) - 1)]
        assert command["op"] == adapter.implementation(adapter.readout_casts[root], adapter._decls)
        assert adapter.slots[command["writes"][0]].type == cast_type
        assert list(adapter.readout_casts) == [root] and adapter.readout_casts[root].results[0].type == source_type
    else:
        assert len(selected) == 2 and not adapter.readout_casts


@pytest.mark.skipif(not os.getenv("ATLAS_PENGUIN_ROOT") or not os.getenv("ATLAS_OOT_BIN_DIR"),
                    reason="requires pinned Penguin and Atlas tools")
def test_fp32_image_widens_load_and_narrows_store_with_rne(tmp_path):
    from pathlib import Path

    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.families import FP32_ADD
    from atlas_mlir_native.fp32_image import compile_image
    from atlas_mlir_native.tile_abi import TileABI

    design, binaries = deployment_design(None), bin_dir()
    geometry = TileABI.selected(design, binaries)
    image, (inputs, (result, status)) = compile_image(
        FP32_ADD, geometry, 1, (2, 4), design, binaries, tmp_path / "folded", narrow=True)
    count = result["bytes"] // 2
    left = np.zeros(count, dtype="<u2")
    left[19:22] = [0x8000, 0x3f80, 0xbf80]
    right = np.resize(NARROW_WORDS[:19], count).astype("<u4")
    right[19:22] = [0x80000000, 0x3b800000, 0xbb800000]
    expected = np.resize(NARROW_EXPECTED[:19], count).astype("<u2")
    expected[2:count:19] = 0
    expected[19:22] = [0x8000, 0x3f80, 0xbf80]
    binary = Path(penguin_identity()["binary"])
    for changed in (False, True):
        if changed:
            left.view("u1")[20 * 2] ^= 1
            expected[20] = 0x3f82
        run = run_program(image, binary=binary, scratch=tmp_path, interlocked=True,
                          dram=[(port["address"], words.tobytes())
                                for port, words in zip(inputs, (left, right), strict=True)],
                          dump_dram=[(port["address"], port["bytes"]) for port in (result, status)])
        assert run.halted and run.dram == [expected.tobytes(), bytes(32)]
        assert sum(event["bytes"] for event in run.dma if event["op"] == "store") == result["bytes"] + 32
