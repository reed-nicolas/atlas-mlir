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



@pytest.fixture
def penguin_and_tools():
    for name in ("ATLAS_PENGUIN_ROOT", "ATLAS_OOT_BIN_DIR"):
        assert os.getenv(name), f"set {name} to the pinned Penguin checkout and the Atlas tools"


@pytest.mark.usefixtures("penguin_and_tools")
@pytest.mark.parametrize(("name", "cap"), (("f32_to_bf16", 102 * 512), ("bf16_to_f32", 425 * 512)))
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
        inputs = np.resize(NARROW_WORDS, 170 * 512 + 35)
        outputs = np.resize(NARROW_EXPECTED, inputs.size)
        byte_in_slice = 2
        byte_in_result = 0
    else:
        inputs = np.resize(np.arange(65536, dtype=np.uint16), cap + 35)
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
    assert tuple(key[-1] for key in tiles) == (cap, inputs.size - cap)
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


@pytest.mark.usefixtures("penguin_and_tools")
def test_ddr_cast_streams_every_slice_in_order_past_the_window(tmp_path, instruction_cap, monkeypatch):
    import ctypes as ct
    from hashlib import sha256
    import subprocess

    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.toolchain import bin_dir, data_root
    from atlas_mlir_native.authored_application import _cast_phase, _tile_source
    from atlas_mlir_native.authored_images import ImageSelection, ImageTiles
    from atlas_mlir_native.limits import functional_instruction_limit
    from atlas_mlir.exactness.sources import bind

    root = data_root()
    bind(root / "python/atlas_mlir/exactness", root)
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

    def execute(entry, words, name):
        run, images, plans = entry
        deployment = dict(provider={}, calls=[dict(launches_per_invocation=0)])
        runtime = PenguinFunctionalRuntime(root, None, images, tmp_path / f"run-{name}",
                                           max_instructions=functional_instruction_limit(),
                                           image_plans=plans, memory_base=geometry.input_base,
                                           memory_bytes=1 << 20, trace_payloads=False, deployment=deployment)
        run.argtypes = [*map(type, runtime.callbacks), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
        result = np.zeros(words.size, dtype="<u4")
        assert run(*runtime.callbacks, (ct.c_void_p * 1)(words.ctypes.data),
                   (ct.c_void_p * 1)(result.ctypes.data)) == 0, runtime.errors
        return result, runtime.finish()

    streamed, launches, traffic, entry = publish("stream", ())
    expected = values.astype("<u4") << 16
    changed = values.copy()
    changed[60_000] ^= 0x0100
    actual, record = execute(entry, values, "stream")
    np.testing.assert_array_equal(actual, expected)
    assert len(record["launches"]) == len(launches)
    actual, _ = execute(entry, changed, "changed")
    assert np.flatnonzero(actual != expected).tolist() == [60_000]
    assert actual[60_000] == expected[60_000] ^ 0x0100_0000
    assert len(launches) == 1
    assert record["launches"][0]["instructions"] <= max(streamed.bounds.values()) < 420_000
    if instruction_cap == "default":
        return
    from atlas_mlir_native import limits
    monkeypatch.setattr(limits, "DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT", 101 * 2_350 + 128)
    streamed, launches, traffic, entry = publish("split", ())
    actual, record = execute(entry, values, "split")
    np.testing.assert_array_equal(actual, expected)
    actual, _ = execute(entry, changed, "split-changed")
    np.testing.assert_array_equal(actual, changed.astype("<u4") << 16)
    tail = ("cast", "bf16_to_f32", 69 * 512 + 77)
    assert [key[-1] for key in streamed] == [101 * 512, 69 * 512 + 77] and streamed.layout_streams == {stream, tail}
    assert len(launches) == 2 and traffic == (175_104, 350_272)
    windowed, window_launches, _, reference = publish("window", (stream,))
    assert [key[-1] for key in windowed] == [85 * 512, 77] and len(window_launches) == 3
    actual, record = execute(reference, values, "window")
    np.testing.assert_array_equal(actual, expected)
    assert len(record["launches"]) == 3

    size, tail = 95_821, ("cast", "bf16_to_f32", 95_821 - 101 * 512)
    for name in ("layout", "proof"):
        if name == "proof":
            selection._refusals[tail] = "injected tail refusal"
        tiles, launches, _, program = publish(f"tail-{name}", (tail,) if name == "layout" else (), size)
        assert [key[-1] for key in tiles] == [85 * 512, size - 170 * 512] and len(launches) == 3
        actual, record = execute(program, pattern(size), name)
        np.testing.assert_array_equal(actual, pattern(size).astype("<u4") << 16)
        assert len(record["launches"]) == 3


@pytest.mark.usefixtures("penguin_and_tools")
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
        "widen": dict(family="bf16_to_f32", shape=shape, operand="left",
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


@pytest.mark.usefixtures("penguin_and_tools")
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


@pytest.mark.usefixtures("penguin_and_tools")
def test_fp32_product_uses_proved_ddr_width_and_retries_linked_overflow(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace

    from xdsl.dialects.builtin import TensorType, f32
    from xdsl.ir import Block

    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import run_program
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _fp32_phase
    from atlas_mlir_native.authored_images import ImageSelection, ImageTiles
    from atlas_mlir_native.families import FP32_MUL

    selection = ImageSelection(deployment_design(None), bin_dir())
    selection.geometry = replace(selection.geometry, input_slots=4, output_slots=3)
    count = 4 * 512 + 3
    left, right, result = Block(arg_types=[TensorType(f32, (count,))] * 3).args
    op = SimpleNamespace(inputs=(left, right), results=(result,))
    match = FP32_MUL, ((0,), (0,))
    tiles = ImageTiles(selection, building=True)
    _, launches, traffic = _fp32_phase(tiles, match, op, "multiply")
    assert launches == [0] and traffic == 5 * 512 * 12 + 32
    (key,) = tiles
    assert key in tiles.layout_streams and 1_000_000 < tiles.bounds[key] <= 128_000_000
    _, image, (inputs, outputs), _, _ = tiles[key]
    a = np.zeros(5 * 512, dtype="<f4")
    a[:count] = np.arange(1, count + 1)
    b = np.full_like(a, 2)
    for changed in (False, True):
        if changed:
            a.view("u1")[4 * (count - 1)] ^= 1
        run = run_program(image, scratch=tmp_path, interlocked=True, max_cycles=10_000_000,
                          dram=[(p["address"], x.tobytes()) for p, x in zip(inputs, (a, b), strict=True)],
                          dump_dram=[(p["address"], p["bytes"]) for p in outputs])
        assert run.halted and run.instructions <= tiles.bounds[key] < 1_900_000
        assert run.dram == [(a * b).tobytes(), bytes(32)]

    retry = ImageTiles(selection, building=False)
    retry.layout_refusals.add(key)
    _, launches, traffic = _fp32_phase(retry, match, op, "multiply")
    assert launches == [0, 0, 0] and traffic == 3 * (2 * 512 * 12 + 32)


@pytest.mark.usefixtures("penguin_and_tools")
def test_fp32_mul_launches_match_ieee_products():
    from m2m.ir.decompositions import _elementwise
    from xdsl.dialects import arith, builtin
    from xdsl.ir import Block

    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_at
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _fp32_phase
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.families import FP32_MUL

    special = np.array([
        0x00000000, 0x00000001, 0x00000003, 0x00400000, 0x007FFFFF, 0x00800000, 0x00800001, 0x00FFFFFF,
        0x0C000000, 0x1F800000, 0x20000000, 0x2F800001, 0x33FFFFFF, 0x34000000, 0x3F000000, 0x3F7FFFFF,
        0x3F800000, 0x3F800001, 0x3FC00000, 0x3FFFFFFF, 0x40490FDB, 0x4B000001, 0x5EFFFFFF, 0x5F000000,
        0x5F7FFFFF, 0x7E800000, 0x7F000000, 0x7F7FFFFE, 0x7F7FFFFF, 0x7F800000, 0x3F801000, 0x3FA00800,
    ], dtype=np.uint32)
    special = np.concatenate([special, special | 0x80000000])
    left, right = np.repeat(special, special.size), np.tile(special, special.size)
    rng = np.random.default_rng(20261213)
    words = rng.integers(0, 1 << 32, (2, 3115), dtype=np.uint32)
    exponents = rng.integers(64, 191, (2, 3115), dtype=np.uint32)
    exponents[1, :1536] = np.clip(103 - exponents[0, :1536].astype(np.int64) + rng.integers(0, 48, 1536), 0, 254)
    exponents[1, 2048:2560] = np.clip(254 - exponents[0, 2048:2560].astype(np.int64) + rng.integers(0, 3, 512), 0, 254)
    words = words & 0x807FFFFF | exponents << 23
    words[:, 1024:2048] &= 0xFFFFF800
    left, right = np.concatenate([left, words[0]]), np.concatenate([right, words[1]])
    zero_inf = ((left & 0x7FFFFFFF) == 0) & ((right & 0x7FFFFFFF) == 0x7F800000)
    zero_inf |= ((right & 0x7FFFFFFF) == 0) & ((left & 0x7FFFFFFF) == 0x7F800000)
    left, right = left[~zero_inf], right[~zero_inf]

    def multiply(a, b):
        with np.errstate(over="ignore", under="ignore"):
            return np.multiply(a.view(np.float32), b.view(np.float32), dtype=np.float32).view(np.uint32)

    expected = multiply(left, right)
    assert left.size % 1024 == 35 and np.unique(expected[-35:]).size == 35
    assert not np.isnan(expected.view(np.float32)).any()

    kind = builtin.TensorType(builtin.f32, (left.size,))
    operands = Block(arg_types=[kind, kind]).args

    def compute(values, _):
        product = arith.MulfOp(*values)
        return [product], product.result

    (_, op), _ = _elementwise(list(operands), kind, compute)
    tiles = ImageSelection(deployment_design(None), bin_dir()).candidates
    _, launches, traffic = _fp32_phase(tiles, (FP32_MUL, ((0,), (0,))), op, "test_mul")
    (key,) = tuple(tiles)
    _, image, ((first, second), (result, status)), _, _ = tiles[key]
    step = result["bytes"] // 4
    assert key == ("fp32_mul", step // 512, (4, 4), 4) and len(launches) == -(-left.size // step)
    assert second["address"] == first["address"] + first["bytes"] == result["address"] - second["bytes"]
    binary = penguin_identity()["binary"]
    guard = bytes([0xA5]) * 32
    out, flag = 32 + 2 * first["bytes"], 32 + 2 * first["bytes"] + result["bytes"]
    observed = [0, 0]
    for start in range(0, left.size, step):
        def frame(a, b):
            return (guard + a.tobytes().ljust(first["bytes"], b"\0") + b.tobytes().ljust(second["bytes"], b"\0")
                    + bytes(result["bytes"] + status["bytes"]) + guard)

        a, b, want = left[start:start + step], right[start:start + step], expected[start:start + step]
        padded = want.tobytes().ljust(result["bytes"], b"\0")
        run, memory = run_at(image, first["address"] - 32, frame(a, b), binary=binary, interlocked=True)
        assert run.halted and run.halt in ("ecall", "ebreak")
        assert memory[out:flag] == padded and memory[flag:flag + 32] == bytes(32)
        assert memory[:32] == memory[-32:] == guard
        for axis, direction in enumerate(("load", "store")):
            observed[axis] += sum(event["bytes"] for event in run.dma if event["op"] == direction)
        if start == 0:
            lane = 15 * special.size + 18
            changed = a.copy()
            changed.view(np.uint8)[4 * lane] ^= 1
            moved = multiply(changed, b)
            assert np.count_nonzero(moved != want) == 1 and moved[lane] != want[lane]
            run, memory = run_at(image, first["address"] - 32, frame(changed, b), binary=binary, interlocked=True)
            assert run.halted and memory[out:flag] == moved.tobytes().ljust(result["bytes"], b"\0")
            invalid = a.copy()
            invalid[lane] = 0x7FC00000
            run, memory = run_at(image, first["address"] - 32, frame(invalid, b), binary=binary, interlocked=True)
            assert run.halted and memory[flag:flag + 4] == (1).to_bytes(4, "little")
    assert sum(observed) == traffic
