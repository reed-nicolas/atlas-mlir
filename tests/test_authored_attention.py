"""Exercise the native attention callback's tile, head, and readout ABI."""

import ctypes
import os
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from atlas_mlir_native.authored_application import _attention, _attention_contract, _streamed_attention
from atlas_mlir_native.source_ops import PVMatmulOp
from xdsl.dialects.builtin import StringAttr, TensorType, f32, i8, i32
from xdsl.ir import Block


@pytest.mark.parametrize("shared", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("narrow", [False, True])
def test_two_head_tiled_attention_callback(tmp_path, narrow, shared):
    cc = shutil.which("cc")
    assert cc, "a host C compiler is required"
    lhs_scale, rhs_scale = [TensorType(i32, () if whole else (2, 1, 1)) for whole in shared]
    operands = Block(arg_types=[TensorType(i8, (2, 3, 3)), lhs_scale,
                                TensorType(i8, (2, 5, 3)), rhs_scale]).args
    op = PVMatmulOp.build(operands=operands, result_types=[TensorType(f32, (2, 3, 5))],
                          attributes={"m2m.literal.pop_shift": StringAttr("1")})
    with pytest.raises(ValueError, match="unsupported attention readout shift"):
        _attention_contract(op)
    op.attributes["m2m.literal.pop_shift"] = StringAttr("0")
    shape = _attention_contract(op)
    geometry = SimpleNamespace(tile_m=2, tile_n=4, tile_k=2, result_registers=2)
    c = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef struct { uint16_t result[8], scale[4]; size_t stages; } atlas_authored_context;
static float atlas_float(uint32_t bits) {
  float value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}
static uint16_t atlas_scale_word(int64_t exponent) {
  return (uint16_t)((exponent + 127) << 7);
}
static int atlas_scale_admitted(int64_t exponent) { return exponent >= -133 && exponent <= 127; }
static int atlas_readout_admitted(uint16_t word, uint16_t bias) {
  return (word & 0x7f80) != 0x7f80;
}
static int atlas_tile_0(atlas_authored_context *ctx, const uint8_t *a, const uint8_t *b,
                        size_t k, size_t start, size_t rows, size_t cols) {
  size_t end = start + 2 < k ? start + 2 : k;
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      size_t physical = (j / 2) * 4 + i * 2 + j % 2;
      float value = start ? atlas_float((uint32_t)ctx->result[physical] << 16) : 0;
      for (size_t p = start; p < end; ++p) value += a[i*k+p] * b[j*k+p];
      if (end == k) value *= atlas_float((uint32_t)ctx->scale[j] << 16);
      uint32_t bits;
      memcpy(&bits, &value, sizeof(bits));
      ctx->result[physical] = bits >> 16;
    }
  }
  return 0;
}
static int atlas_tile_1(atlas_authored_context *ctx, const uint8_t *a, const uint8_t *b,
                       size_t k, size_t start, size_t rows, size_t cols, const uint16_t *scale) {
  memcpy(ctx->scale, scale, sizeof(ctx->scale));
  ++ctx->stages;
  return atlas_tile_0(ctx, a, b, k, start, rows, cols);
}
"""
    source, library = tmp_path / "attention.c", tmp_path / "attention.so"
    source.write_text(c + _attention(geometry, shape, [(1, {1: 1, 0: 0}), (1, {0: 0})], "attention", narrow=narrow))
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    callback = ctypes.CDLL(str(library)).attention
    ptr = ctypes.c_void_p
    callback.argtypes = [ptr, ctypes.POINTER(ptr), ctypes.POINTER(ptr)]
    callback.restype = ctypes.c_int
    rng = np.random.default_rng(19)
    lhs = rng.integers(0, 5, (2, 3, 3), dtype=np.uint8)
    rhs = rng.integers(0, 5, (2, 5, 3), dtype=np.uint8)
    lhs_exp = np.array(-4 if shared[0] else [-4, 2], np.int32)
    rhs_exp = np.array(2 if shared[1] else [2, 1], np.int32)
    result = np.empty((2, 3, 5), np.uint16 if narrow else np.float32)
    class State(ctypes.Structure):
        _fields_ = [("result", ctypes.c_uint16 * 8), ("scale", ctypes.c_uint16 * 4), ("stages", ctypes.c_size_t)]

    state = State()
    inputs = (ptr * 4)(*(value.ctypes.data for value in (lhs, lhs_exp, rhs, rhs_exp)))
    assert callback(ctypes.byref(state), inputs, (ptr * 1)(result.ctypes.data)) == 0
    assert state.stages == (1 if all(shared) else 2)
    expected = (lhs.astype(np.float32) @ rhs.astype(np.float32).transpose(0, 2, 1))
    expected *= np.exp2(lhs_exp + rhs_exp)[..., None, None]
    if narrow:
        expected = expected.view(np.uint32) >> 16
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("shared, sizes, images", [
    ((False, False), [3, 1], {(3, 1): 1, (1, 0): 0}),
    ((True, True), [3, 3, 2], {(3, 1): 1, (3, 0): 2, (2, 0): 3}),
    ((True, True), [8], {(8, 1): 1}),
])
@pytest.mark.parametrize("narrow", [False, True])
def test_streamed_attention_callback(tmp_path, narrow, shared, sizes, images):
    cc = shutil.which("cc")
    assert cc, "a host C compiler is required"
    geometry = SimpleNamespace(tile_m=2, tile_n=4, tile_k=4, result_registers=2)
    shape = (2, 3, 5, 3, shared)
    c = [r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef struct { uint16_t result[64], scale[4]; size_t stages, launches; } atlas_authored_context;
static float atlas_float(uint32_t bits) {
  float value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}
static uint16_t atlas_scale_word(int64_t exponent) { return (uint16_t)((exponent + 127) << 7); }
static int atlas_scale_admitted(int64_t exponent) { return exponent >= -133 && exponent <= 127; }
static int atlas_readout_admitted(uint16_t word, uint16_t bias) { return (word & 0x7f80) != 0x7f80; }
static void atlas_compute(atlas_authored_context *ctx, size_t slot, const uint8_t *a, const uint8_t *b,
                          size_t k, size_t rows, size_t cols) {
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 4; ++j) {
      float value = 0;
      for (size_t p = 0; i < rows && j < cols && p < k; ++p) value += a[i * k + p] * b[j * k + p];
      value *= atlas_float((uint32_t)ctx->scale[j] << 16);
      uint32_t bits;
      memcpy(&bits, &value, sizeof(bits));
      ctx->result[slot * 8 + (j / 2) * 4 + i * 2 + j % 2] = bits >> 16;
    }
}
static inline int atlas_tile_0(atlas_authored_context *ctx, const uint8_t *a, const uint8_t *b,
                               size_t k, size_t start, size_t rows, size_t cols) {
  ++ctx->launches;
  atlas_compute(ctx, 0, a, b, k, rows, cols);
  return start;
}
"""]
    for (count, first), index in images.items():
        if count == 1:
            continue
        side = ", const uint16_t *scale" if first else ""
        load = "memcpy(ctx->scale, scale, sizeof(ctx->scale));\n  ++ctx->stages;" if first else ""
        c.append(f"""static int atlas_tiles_{index}(atlas_authored_context *ctx, const uint8_t *const *a,
                              const uint8_t *const *b, size_t k, const size_t *rows, const size_t *cols{side}) {{
  {load}
  ++ctx->launches;
  for (size_t tile = 0; tile < {count}u; ++tile) atlas_compute(ctx, tile, a[tile], b[tile], k, rows[tile], cols[tile]);
  return 0;
}}
""")
    source, library = tmp_path / "attention.c", tmp_path / "attention.so"
    source.write_text("".join(c) + _streamed_attention(geometry, shape, sizes, images, "attention", narrow=narrow))
    subprocess.run([cc, "-O2", "-Wall", "-Werror", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    callback = ctypes.CDLL(str(library)).attention
    ptr = ctypes.c_void_p
    callback.argtypes = [ptr, ctypes.POINTER(ptr), ctypes.POINTER(ptr)]
    callback.restype = ctypes.c_int
    rng = np.random.default_rng(23)
    lhs = rng.integers(0, 5, (2, 3, 3), dtype=np.uint8)
    rhs = rng.integers(0, 5, (2, 5, 3), dtype=np.uint8)
    lhs_exp = np.array(-4 if shared[0] else [-4, 2], np.int32)
    rhs_exp = np.array(2 if shared[1] else [2, 1], np.int32)
    result = np.empty((2, 3, 5), np.uint16 if narrow else np.float32)

    class State(ctypes.Structure):
        _fields_ = [("result", ctypes.c_uint16 * 64), ("scale", ctypes.c_uint16 * 4),
                    ("stages", ctypes.c_size_t), ("launches", ctypes.c_size_t)]

    state = State()
    inputs = (ptr * 4)(*(value.ctypes.data for value in (lhs, lhs_exp, rhs, rhs_exp)))
    assert callback(ctypes.byref(state), inputs, (ptr * 1)(result.ctypes.data)) == 0
    assert (state.stages, state.launches) == (1 if all(shared) else 2, len(sizes) * (1 if all(shared) else 2))
    expected = (lhs.astype(np.float32) @ rhs.astype(np.float32).transpose(0, 2, 1))
    expected *= np.exp2(lhs_exp + rhs_exp)[..., None, None]
    if narrow:
        expected = expected.view(np.uint32) >> 16
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("instruction_cap, admitted", [("frozen", 35), ("default", 4525)], indirect=["instruction_cap"])
def test_streamed_score_images_stay_within_the_proved_bounds(instruction_cap, admitted):
    from merlin.contracts import load_design

    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _tile_image
    from atlas_mlir_native.authored_images import ImageSelection

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    assert design_path, "set MERLIN_OOT_DESIGN to the selected Atlas spec"
    tiles = ImageSelection(load_design(design_path), bin_dir()).candidates
    geometry = tiles.selection.geometry
    key, build = _tile_image(tiles, 2, False, "qk_scale", 1, 3)
    assert tiles.admits(key, build)
    _, _, (inputs, outputs), _, sides = tiles.image(key, build)
    base = geometry.input_base
    assert [port["address"] for port in inputs] == [base + 1024 * i for i in range(13)]
    assert [port["address"] for port in outputs] == [base + 12 * 1024 + 64 + 2048 * i for i in range(3)]
    assert sides["loads"] == [dict(slot=0, address=base + 12 * 1024)]
    assert tiles.admits(*_tile_image(tiles, 2, False, "qk_scale", 1, admitted))
    assert not tiles.admits(*_tile_image(tiles, 2, False, "qk_scale", 1, admitted + 1))


def test_zero_mask_readout_image(tmp_path):
    from merlin.contracts import isa

    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import run_program
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _cast_phase, _tile_image
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.families import source_family
    from atlas_mlir_native.vpu_image import compile_image

    selection = ImageSelection(deployment_design(None), bin_dir())
    tiles = selection.candidates

    def run(image, ports, payload):
        inputs, outputs = ports
        assert [p["bytes"] for p in inputs] == list(map(len, payload))
        loads = [(p["address"], data) for p, data in zip(inputs, payload, strict=True)]
        dumps = [(p["address"], p["bytes"]) for p in outputs]
        result = run_program(image, dram=loads, dump_dram=dumps, interlocked=True, scratch=tmp_path)
        assert result.halt in {"ecall", "ebreak"} and not result.error
        return result.dram

    lhs = np.zeros((32, 32), np.uint8)
    lhs[:, 0] = [0x38, 0xb8, 0, 0x88] * 8
    rhs = np.zeros_like(lhs)
    rhs[:, 0] = [0x40, 0xc0, 0x38, 0x08] * 8
    scales = np.full(32, 0x3f80, "<u2")
    scales[3::4] = 0x0002
    frame = [lhs.tobytes(), rhs.tobytes(), scales.tobytes()]

    def scores(mode):
        _, image, (inputs, output), _, _ = tiles.image(*_tile_image(tiles, 1, False, mode, 1))
        data, = run(image, (inputs, [output]), frame)
        return np.frombuffer(data, "<u2")

    scaled = scores("qk_scale")
    assert {0, 0x8000, 0x3e80, 0xbe80} <= set(scaled)
    cast = source_family("aten.to.dtype", "f32_to_bf16")
    _cast_phase(tiles, cast, (32, 32), "cast")
    _, image, ports, _, _ = tiles["cast", cast.name, 1024]
    narrowed, status = run(image, ports, [(scaled.astype("<u4") << 16).tobytes()])
    assert status[:4] == bytes(4)
    assert narrowed == scaled.tobytes()
    add = source_family("aten.add.Tensor", "add")
    image, ports = compile_image(add, 1, selection.design, selection.geometry, bin_dir(), tmp_path / "add")
    expected, = run(image, ports, [narrowed, bytes(len(narrowed))])
    words = np.frombuffer(expected, "<u2")
    np.testing.assert_array_equal(words, np.where(scaled == 0x8000, 0, scaled))
    assert expected != narrowed

    key, build = _tile_image(tiles, 1, False, "qk_scale_zero", 1)
    _, image, (inputs, output), _, _ = tiles.image(key, build)
    actual, = run(image, (inputs, [output]), frame)
    assert actual == expected
    modes = selection.design.isa["instructions"]
    corrupt = np.frombuffer(image, "<u4").copy()
    for index in reversed(range(len(corrupt))):
        name, operands = isa.decode(modes, int(corrupt[index]))
        if name == "VLI_ALL":
            assert operands["immediate"] == 0
            corrupt[index] = isa.encode(modes, name, dict(operands, immediate=0x3f80))
            break
    else:
        pytest.fail("missing positive zero splat")
    wrong, = run(corrupt.tobytes(), (inputs, [output]), frame)
    assert wrong != expected
    assert tiles.admits(*_tile_image(tiles, 2, False, "qk_scale_zero", 1, 3))


@pytest.mark.parametrize("available, expected", [(600_064, None), (343_920, [3, 3, 2]), (343_856, "overflow")])
def test_ddr_layout_overflow_retries_smaller_attention_streams(monkeypatch, tmp_path, available, expected):
    """A longer DDR stream that passes the image gate but overflows the linked layout shrinks toward the window schedule."""
    from merlin.contracts import load_design

    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native import authored_application as app
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.soc import SOC

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    if not design_path:
        pytest.skip("set MERLIN_OOT_DESIGN to the selected Atlas spec")
    design = load_design(design_path)
    base = ImageSelection(design, bin_dir()).geometry.input_base
    ddr = SOC.memory_region("ddr").base
    profile = dict(profile="review", agfi="review", profile_sha256="0" * 64, base=ddr,
                   capacity_bytes=base - ddr + available, evidence="synthetic capacity regression")
    selection = ImageSelection(design, bin_dir(), target_memory=profile)
    first, _ = app._attention_groups(selection.candidates, 32, 8, "scale")
    assert max(first) > 3  # The gate admits a stream longer than the window schedule [3, 3, 2].
    attempts = []

    def publish(mixed, out, *, clock, runtime, tiles, host_root=None, host_phases=None):
        sizes, images = app._attention_groups(tiles, 32, 8, "scale")
        attempts.append(sizes)
        app._layout(SimpleNamespace(inputs=[], returns=[], constants={}), {}, tiles,
                    sequences=[list(images.values())], clock=100_000_000, workspace_bytes=131_072, calls=[])

    monkeypatch.setattr(app, "_packed_parameters", lambda *args: set())
    monkeypatch.setattr(app, "_publish_application", publish)
    mixed = SimpleNamespace(adapter=SimpleNamespace(image_selection=selection))

    def run():
        app.publish_application(mixed, design, tmp_path / "application", clock=1, binaries=bin_dir(),
                                runtime=None, target_memory=profile)

    if expected == "overflow":
        with pytest.raises(app.DeviceWindowOverflow):
            run()
        assert attempts[-1] == [3, 3, 2]
        return
    run()
    assert attempts[0] == first and 3 <= max(attempts[-1]) < max(first)
    if expected is not None:
        assert attempts[-1] == expected


@pytest.mark.parametrize("onchip, capacity, expected", [(True, 64, 3), (False, 64, 64),
                                                       (False, 5, 5), (False, 2, 2)])
def test_stream_search_proves_window_first(monkeypatch, onchip, capacity, expected):
    from atlas_mlir_native import authored_application as app

    probes = []
    geometry = SimpleNamespace(output_slots=128, input_slots=128, result_bytes=2048,
                               tile_n=32, register_bytes=1024)
    selection = SimpleNamespace(geometry=geometry, onchip=onchip)

    def admits(count, _, *, layout_optional=False):
        probes.append(count)
        return count <= capacity

    tiles = SimpleNamespace(selection=selection, admits=admits, image=lambda count, _: (count,))
    monkeypatch.setattr(app, "_tile_image", lambda tiles, panels, seeded, readout, mask, count: (count, None))
    sizes, _ = app._attention_groups(tiles, 32, 64, "scale")
    assert max(sizes) == expected
    assert probes[:3] == [2, 2, 3]  # First and resident-side variants, then the window maximum.
    if onchip or capacity < 3:
        assert max(probes) <= 3


def test_stream_search_keeps_refused_window_schedule(monkeypatch):
    from atlas_mlir_native import authored_application as app

    geometry = SimpleNamespace(output_slots=128, input_slots=128, result_bytes=2048,
                               tile_n=32, register_bytes=1024)
    tiles = SimpleNamespace(selection=SimpleNamespace(geometry=geometry, onchip=False),
                            admits=lambda *args, **kwargs: False)
    monkeypatch.setattr(app, "_tile_image", lambda *args: (None, None))
    assert app._attention_groups(tiles, 32, 64, "scale") is None


@pytest.mark.parametrize("high, limit, capacity, expected, probes", [
    (3, 3, 64, 3, [2, 3]),
    (3, 64, 5, 5, [2, 3, 5, 6]),
    (3, 64, 2, 2, [2, 3]),
    (1, 8, 1, 1, [2]),
    (1, 1, 1, 1, []),
])
def test_count_search_preserves_initial_interval(high, limit, capacity, expected, probes):
    from atlas_mlir_native.authored_application import _search_counts

    observed = []

    def admit(count):
        observed.append(count)
        return count <= capacity

    assert _search_counts(2, high, limit, admit) == expected
    assert observed == probes
