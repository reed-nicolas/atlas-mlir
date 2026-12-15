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
def test_two_head_tiled_attention_callback(tmp_path, shared):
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
    source.write_text(c + _attention(geometry, shape, [(1, {1: 1, 0: 0}), (1, {0: 0})], "attention"))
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
    result = np.empty((2, 3, 5), np.float32)
    class State(ctypes.Structure):
        _fields_ = [("result", ctypes.c_uint16 * 8), ("scale", ctypes.c_uint16 * 4), ("stages", ctypes.c_size_t)]

    state = State()
    inputs = (ptr * 4)(*(value.ctypes.data for value in (lhs, lhs_exp, rhs, rhs_exp)))
    assert callback(ctypes.byref(state), inputs, (ptr * 1)(result.ctypes.data)) == 0
    assert state.stages == (1 if all(shared) else 2)
    expected = (lhs.astype(np.float32) @ rhs.astype(np.float32).transpose(0, 2, 1))
    expected *= np.exp2(lhs_exp + rhs_exp)[..., None, None]
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("shared, sizes, images", [
    ((False, False), [3, 3, 2], {3: 1, 2: 2}),
    ((True, False), [7, 1], {7: 1, 1: 0}),
    ((True, True), [8], {8: 1}),
])
def test_streamed_attention_callback(tmp_path, shared, sizes, images):
    cc = shutil.which("cc")
    assert cc, "a host C compiler is required"
    geometry = SimpleNamespace(tile_m=2, tile_n=4, tile_k=4, result_registers=2)
    shape = (2, 3, 5, 3, shared)
    c = [r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef struct {
  uint16_t result[64];
  size_t launches;
  void (*nested)(void);
  const uint8_t *activation[8], *weight[8];
  size_t activation_rows[8], weight_rows[8], origin[8];
  uint16_t tile_scale[32];
} atlas_authored_context;
static float atlas_float(uint32_t bits) {
  float value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}
static uint16_t atlas_scale_word(int64_t exponent) { return (uint16_t)((exponent + 127) << 7); }
static int atlas_scale_admitted(int64_t exponent) { return exponent >= -133 && exponent <= 127; }
static int atlas_readout_admitted(uint16_t word, uint16_t bias) { return (word & 0x7f80) != 0x7f80; }
static void atlas_compute(atlas_authored_context *ctx, size_t slot, const uint8_t *a, const uint8_t *b,
                          size_t k, size_t rows, size_t cols, const uint16_t *scale) {
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 4; ++j) {
      float value = 0;
      for (size_t p = 0; i < rows && j < cols && p < k; ++p) value += a[i * k + p] * b[j * k + p];
      value *= atlas_float((uint32_t)scale[j] << 16);
      uint32_t bits;
      memcpy(&bits, &value, sizeof(bits));
      ctx->result[slot * 8 + (j / 2) * 4 + i * 2 + j % 2] = bits >> 16;
    }
}
static inline int atlas_tile_0(atlas_authored_context *ctx, const uint8_t *a, const uint8_t *b,
                               size_t k, size_t start, size_t rows, size_t cols, const uint16_t *scale) {
  ++ctx->launches;
  atlas_compute(ctx, 0, a, b, k, rows, cols, scale);
  return start;
}
"""]
    for count, index in images.items():
        if count == 1:
            continue
        c.append(f"""static int atlas_tiles_{index}(atlas_authored_context *ctx, const uint8_t *const *a,
                              const uint8_t *const *b, size_t k, const size_t *rows, const size_t *cols,
                              const uint16_t *scale) {{
  if (ctx->nested) ctx->nested();
  ++ctx->launches;
  for (size_t tile = 0; tile < {count}u; ++tile)
    atlas_compute(ctx, tile, a[tile], b[tile], k, rows[tile], cols[tile], scale + tile * 4);
  return 0;
}}
""")
    source, library = tmp_path / "attention.c", tmp_path / "attention.so"
    source.write_text("".join(c) + _streamed_attention(geometry, shape, sizes, images, "attention"))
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
    result = np.empty((2, 3, 5), np.float32)

    class State(ctypes.Structure):
        _fields_ = [("result", ctypes.c_uint16 * 64), ("launches", ctypes.c_size_t),
                    ("nested", ctypes.CFUNCTYPE(None)), ("operands", ptr * 16),
                    ("extents", ctypes.c_size_t * 24), ("scales", ctypes.c_uint16 * 32)]

    state = State()
    inputs = (ptr * 4)(*(value.ctypes.data for value in (lhs, lhs_exp, rhs, rhs_exp)))
    outputs = (ptr * 1)(result.ctypes.data)
    rhs_exp.flat[-1] += 256
    assert callback(ctypes.byref(state), inputs, outputs) == -3
    rhs_exp.flat[-1] -= 256
    state.launches = 0
    nested = State()
    other = np.empty_like(result)
    other_exp = np.asarray(rhs_exp + 1, dtype=np.int32)
    other_inputs = (ptr * 4)(lhs.ctypes.data, lhs_exp.ctypes.data, rhs.ctypes.data, other_exp.ctypes.data)
    statuses = []

    @ctypes.CFUNCTYPE(None)
    def reenter():
        statuses.append(callback(ctypes.byref(nested), other_inputs, (ptr * 1)(other.ctypes.data)))

    state.nested = reenter
    assert callback(ctypes.byref(state), inputs, outputs) == 0
    assert statuses == [0 for size in sizes if size > 1]
    assert state.launches == len(sizes)
    expected = lhs.astype(np.float32) @ rhs.astype(np.float32).transpose(0, 2, 1)
    expected *= np.exp2(lhs_exp + rhs_exp)[..., None, None]
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(other, expected * 2)


def test_one_tile_per_head_shares_a_launch(monkeypatch):
    from atlas_mlir_native import authored_application as app
    from atlas_mlir_native.tile_abi import TileABI

    geometry = TileABI(32, 32, 32, 1024, 2, 128, 128, 131072, 0x90000000)
    selection = SimpleNamespace(geometry=geometry, onchip=False)
    tiles = SimpleNamespace(selection=selection, admits=lambda *args, **kwargs: True, image=lambda key, _: (key,))
    monkeypatch.setattr(app, "_attention_contract", lambda op: (2, 3, 5, 32, (False, False)))
    _, launches = app._attention_phase(tiles, None, None, "attention")
    assert launches == [(1, False, "scale", 1, 2)]


@pytest.mark.parametrize("mapping", ["mxu0_matmul", "mxu1_matmul"])
def test_adjacent_attention_tiles_keep_their_operands_and_scales(tmp_path, mapping):
    from merlin.contracts import load_design

    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _tile_image
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.reference_eval import device

    design = load_design(os.environ["MERLIN_OOT_DESIGN"])
    tiles = ImageSelection(design, bin_dir(), mapping=mapping).candidates
    _, image, (inputs, outputs), _, _ = tiles.image(*_tile_image(tiles, 1, False, "qk_scale", 1, 2))
    base = inputs[0]["address"]
    frame = bytearray(outputs[0]["address"] - base)
    assert len(inputs) == 6
    # E4M3 panels (1, 1) and (2, 4), scaled by 1 and 2 before the score divide.
    for i, (lhs, rhs, scale) in enumerate(((0x38, 0x38, 0x3f80), (0x40, 0x48, 0x4000))):
        payloads = bytes([lhs]) * 1024, bytes([rhs]) * 1024, scale.to_bytes(2, "little") * 32
        for port, data in zip(inputs[3 * i:3 * i + 3], payloads, strict=True):
            offset = port["address"] - base
            assert port["bytes"] == len(data)
            frame[offset:offset + len(data)] = data

    model, _ = device.penguin()

    def execute():
        run = model.run_program(image, dram=[(base, frame)], interlocked=True, scratch=tmp_path,
                                dump_dram=[(outputs[0]["address"], 4096)])
        assert run.halted and run.halt in ("ecall", "ebreak"), (run.stop, run.error)
        return np.frombuffer(run.dram[0], "<u2").reshape(2, 2, 32, 16)

    expected = np.full((2, 2, 32, 16), 0x4080, dtype="<u2")  # 4
    expected[1] = 0x4280  # 64
    np.testing.assert_array_equal(execute(), expected)
    frame[inputs[5]["address"] - base + 1] ^= 1  # 2 to 8 in channel zero of the second tile
    expected[1, 0, :, 0] = 0x4380  # 256
    np.testing.assert_array_equal(execute(), expected)


@pytest.mark.parametrize("mapping", ["mxu0_matmul", "mxu1_matmul"])
def test_streamed_score_scale_all_bf16_words(tmp_path, mapping):
    from merlin.contracts import load_design

    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _tile_image
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.reference_eval import device

    design = load_design(os.environ["MERLIN_OOT_DESIGN"])
    tiles = ImageSelection(design, bin_dir(), mapping=mapping).candidates
    _, image, (inputs, outputs), _, _ = tiles.image(*_tile_image(tiles, 1, False, "qk_scale", 1, 64))
    model, _ = device.penguin()
    base = inputs[0]["address"]
    frame = bytearray(outputs[0]["address"] - base)
    sides = [p["address"] - base for p in inputs if p["layout"] == "channels"]
    assert len(sides) == 64
    # Multiplying by a dot product of one preserves finite words and signed zeros.
    # NaN payloads may canonicalize before the nine score operations reject them.
    for port in inputs:
        if port["dtype"] == "fp8_e4m3fn":
            offset = port["address"] - base
            frame[offset:offset + 1024:32] = bytes([0x38]) * 32
    for words in np.arange(65536, dtype="<u2").reshape(-1, 64, 32):
        for offset, row in zip(sides, words, strict=True):
            frame[offset:offset + 64] = row.tobytes()
        run = model.run_program(image, dram=[(base, frame)], interlocked=True, scratch=tmp_path,
                                dump_dram=[(outputs[0]["address"], 64 * 2048)])
        assert run.halted and run.halt in ("ecall", "ebreak"), (run.stop, run.error)
        result = np.frombuffer(run.dram[0], "<u2").reshape(64, 2, 32, 16)
        actual = result.transpose(0, 2, 1, 3).reshape(64, 32, 32)
        magnitude = words & 0x7fff
        normal = (magnitude >= 0x0200) & (magnitude < 0x7f80)
        expected = np.where(normal, words - 0x180, words)
        live = normal | (magnitude == 0)
        np.testing.assert_array_equal(actual[:, 0][live], expected[live])
        assert np.all((actual[:, 0][~live] & 0x7fff) >= 0x7f80)
        assert np.all(actual == actual[:, :1])


def test_streamed_score_images_stay_within_the_proved_bounds(instruction_cap):
    from merlin.contracts import load_design

    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _search_counts, _tile_image
    from atlas_mlir_native.authored_images import ImageSelection

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    assert design_path, "set MERLIN_OOT_DESIGN to the selected Atlas spec"
    tiles = ImageSelection(load_design(design_path), bin_dir()).candidates
    geometry = tiles.selection.geometry
    key, build = _tile_image(tiles, 2, False, "qk_scale", 1, 3)
    assert tiles.admits(key, build)
    _, _, (inputs, outputs), _, sides = tiles.image(key, build)
    base = geometry.input_base
    assert [port["address"] for port in inputs] == [base + 4160 * t + 1024 * i for t in range(3) for i in range(5)]
    assert [port["address"] for port in outputs] == [base + 3 * 4160 + 2048 * i for i in range(3)]
    assert sides["loads"] == [dict(slot=0, address=base + 2 * 4160 + 4096)]

    def admits(count):
        return tiles.admits(*_tile_image(tiles, 2, False, "qk_scale", 1, count))

    if instruction_cap == "frozen":
        admitted = _search_counts(1000, 1100, 1100, admits)
        assert 1000 <= admitted < 1100
    else:
        admitted = (tiles.selection.memory.end - base) // (4160 + 2048)
    assert admits(admitted)
    assert not admits(admitted + 1)


@pytest.mark.parametrize("expected", [None, [3, 3, 2], "overflow"])
def test_ddr_layout_overflow_retries_smaller_attention_streams(monkeypatch, tmp_path, expected):
    """A longer DDR stream that passes the image gate but overflows the linked layout shrinks toward the window schedule."""
    from merlin.contracts import load_design

    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native import authored_application as app
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.soc import SOC

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    assert design_path, "set MERLIN_OOT_DESIGN to the selected Atlas spec"
    design = load_design(design_path)
    probe = ImageSelection(design, bin_dir())
    base = probe.geometry.input_base
    available = 600_064
    if expected is not None:
        # Fit the three-tile window plus both images exactly, then remove one cache line.
        available = 3 * (64 * 1024 + 64 + 2048) + 131_072
        for size in (3, 2):
            _, image, *_ = probe.candidates.image(*app._tile_image(probe.candidates, 32, False, "scale", 1, size))
            available += (len(image) + 15) // 16 * 16
        if expected == "overflow":
            available -= 64
    ddr = SOC.memory_region("ddr").base
    profile = dict(profile="review", agfi="review", profile_sha256="0" * 64, base=ddr,
                   capacity_bytes=base - ddr + available, evidence="synthetic capacity regression")
    selection = ImageSelection(design, bin_dir(), target_memory=profile)
    first, _ = app._attention_groups(selection.candidates, 32, 8, False)
    assert max(first) > 3  # The gate admits a stream longer than the window schedule [3, 3, 2].
    attempts = []

    def publish(mixed, out, *, clock, runtime, tiles, window_only=False, host_root=None, host_phases=None):
        sizes, images = app._attention_groups(tiles, 32, 8, False)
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
    sizes, _ = app._attention_groups(tiles, 32, 64, False)
    assert max(sizes) == expected
    assert probes[:2] == [2, 3]
    if onchip or capacity < 3:
        assert max(probes) <= 3


def test_stream_search_keeps_refused_window_schedule(monkeypatch):
    from atlas_mlir_native import authored_application as app

    geometry = SimpleNamespace(output_slots=128, input_slots=128, result_bytes=2048,
                               tile_n=32, register_bytes=1024)
    tiles = SimpleNamespace(selection=SimpleNamespace(geometry=geometry, onchip=False),
                            admits=lambda *args, **kwargs: False)
    monkeypatch.setattr(app, "_tile_image", lambda *args: (None, None))
    assert app._attention_groups(tiles, 32, 64, False) is None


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
