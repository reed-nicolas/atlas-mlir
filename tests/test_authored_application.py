"""Check the physical ports for a two-panel contraction."""

from dataclasses import asdict
from pathlib import Path

import pytest
from xdsl.dialects import arith, builtin, math

from atlas_mlir_native.authored_application import _native_object_flags, _tile_ports
from atlas_mlir_native.tile_abi import TileABI


def test_native_fma_requires_host_support(monkeypatch):
    triple = "x86_64-linux-gnu"
    arg = arith.ConstantOp(builtin.FloatAttr(1.0, builtin.f32))
    fma = math.FmaOp(arg, arg, arg)
    monkeypatch.setattr(Path, "read_text", lambda self: "flags : avx fma\nflags : avx")
    assert _native_object_flags(triple, [arg]) == ("-relocation-model=pic",)
    with pytest.raises(ValueError, match="requires verified x86-64 AVX and FMA support"):
        _native_object_flags(triple, [fma])
    monkeypatch.setattr(Path, "read_text", lambda self: "flags : avx fma")
    assert _native_object_flags(triple, [fma]) == ("-relocation-model=pic", "-mattr=+fma")


def test_reindexed_k64_operand_swap_is_refused():
    geometry = TileABI(32, 32, 32, 1024, 2, 128, 128, 131072, 0x90000000)
    inputs = [dict(index=i, address=geometry.input_base + 2048 * i, dtype="fp8_e4m3fn",
                   layout="row_major", bytes=1024) for i in range(4)]
    output = dict(index=0, address=geometry.input_base + 8192, dtype="bf16",
                  layout="bf16_column_halves", bytes=2048)
    abi = dict(schema="atlas.oot.tile-abi.v1", entry="forward", geometry=asdict(geometry),
               inputs=inputs, outputs=[output])
    assert _tile_ports(abi, geometry, 2, False) == (inputs, output)
    inputs[2]["address"], inputs[3]["address"] = inputs[3]["address"], inputs[2]["address"]
    with pytest.raises(ValueError, match="ordered operand"):
        _tile_ports(abi, geometry, 2, False)


def test_mixed_image_outputs_keep_the_full_bf16_tile_and_protect_fp8_padding():
    from atlas_mlir.exactness.model_runtime import active_dram_prefix, check_immutable_memory, output_ranges
    from atlas_mlir_native.authored_application import _layout

    base = 0x90000000
    inputs = [dict(address=base, bytes=2048)]
    outputs = [dict(address=base + 2048, bytes=1024), dict(address=base + 4096, bytes=2048)]
    _, (plan,), *_ = _layout([], [], {}, {}, [bytes(4)], [(inputs, outputs)],
                             clock=1, workspace_bytes=64, calls=[], onchip=False)
    assert active_dram_prefix(plan, base, 8192) == 6144
    ranges = output_ranges(plan, base, 8192)
    assert ranges == ((2048, 3072), (4096, 6144))
    changed = bytearray(8192)
    changed[6143] = 1
    check_immutable_memory(bytes(8192), changed, ranges)
    changed[3072] = 1
    with pytest.raises(AssertionError, match="outside"):
        check_immutable_memory(bytes(8192), changed, ranges)
    for sizes in ([1024], [1024, 0], [1024, True], [1024, 8192]):
        with pytest.raises(AssertionError, match="footprint"):
            output_ranges(dict(plan, output_payload_bytes=sizes), base, 8192)
    # The window starts at the lowest port, which a looped image does not name first.
    behind = [dict(address=base + 2048, bytes=1024), dict(address=base, bytes=64)]
    placement, *_ = _layout([], [], {}, {}, [bytes(4)], [(behind, outputs[1:])],
                            clock=1, workspace_bytes=64, calls=[], onchip=False)
    assert placement["window"]["address"] == base
    # In a later image of the run it can also be an output.
    placement, *_ = _layout([], [], {}, {}, [bytes(4), bytes(4)], [(behind[:1], outputs[1:]), (behind[:1], inputs)],
                            clock=1, workspace_bytes=64, calls=[], onchip=False)
    assert placement["window"]["address"] == base


def test_fused_host_operations_round_each_bf16_result(tmp_path):
    from atlas_mlir_native.authored_host import static_host_ir
    from merlin.infra.processes import run
    from merlin.runtime.artifact import llvm_tool

    source, output = tmp_path / "host.mlir", tmp_path / "canonical.mlir"
    source.write_text("""#id = affine_map<(d0) -> (d0)>
    func.func @forward(%a: tensor<4xbf16>, %b: tensor<4xbf16>, %c: tensor<4xbf16>) -> tensor<4xbf16> {
      %e = tensor.empty() : tensor<4xbf16>
      %r = linalg.generic {indexing_maps = [#id, #id, #id, #id], iterator_types = ["parallel"]}
          ins(%a, %b, %c : tensor<4xbf16>, tensor<4xbf16>, tensor<4xbf16>) outs(%e : tensor<4xbf16>) {
      ^bb0(%x: bf16, %y: bf16, %z: bf16, %o: bf16):
        %m = arith.mulf %x, %y : bf16
        %s = arith.addf %m, %z : bf16
        linalg.yield %s : bf16
      } -> tensor<4xbf16>
      return %r : tensor<4xbf16>
    }""")
    buffered, _ = static_host_ir(source)
    run([llvm_tool("mlir-opt"), buffered, "--canonicalize", "-o", output], timeout=60, log=tmp_path / "opt.log")
    assert output.read_text().count("arith.truncf") == 2


def test_a_host_region_takes_one_pointer_list_and_records_it(tmp_path):
    import json

    from atlas_mlir_native.authored_application import _host_objects
    from atlas_mlir_native.authored_host import compile_static_host
    from merlin.runtime.abi import POINTER_LIST_ABI
    from merlin.runtime.host_phase import HostProfile

    source, directory = tmp_path / "host.mlir", tmp_path / "rv64"
    directory.mkdir()
    source.write_text("""func.func @forward(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
      return %b, %a : tensor<4xf32>, tensor<4xf32>
    }""")
    rv64, params, temporary = compile_static_host(source, directory, HostProfile.load(Path(__file__).parents[1]))
    assert (len(params), temporary) == (4, 0)
    assert "llvm.func @forward(%arg0: !llvm.ptr, %arg1: !llvm.ptr)" in (directory / "host.llvm.mlir").read_text()
    record = json.loads((directory / "compile.json").read_text())
    assert record["abi"] == POINTER_LIST_ABI
    # A region of an earlier build, with one C argument for each pointer, does not reach the driver.
    (directory / "compile.json").write_text(json.dumps(dict(record, abi="merlin.c")))
    with pytest.raises(ValueError, match=POINTER_LIST_ABI):
        _host_objects(directory, rv64, "atlas_phase_0", [], {})


def test_the_optimizer_makes_a_host_fill_one_admitted_call(tmp_path):
    import json

    from atlas_mlir.deployment_link import PHASE_CALLS, phase_stack_usage
    from atlas_mlir_native.authored_host import compile_static_host
    from merlin.runtime.host_phase import HostProfile

    source, directory = tmp_path / "host.mlir", tmp_path / "rv64"
    directory.mkdir()
    source.write_text("""func.func @forward(%a: tensor<64xf32>) -> tensor<64xf32> {
      %zero = arith.constant 0.0 : f32
      %e = tensor.empty() : tensor<64xf32>
      %r = linalg.fill ins(%zero : f32) outs(%e : tensor<64xf32>) -> tensor<64xf32>
      return %r : tensor<64xf32>
    }""")
    rv64, *_ = compile_static_host(source, directory, HostProfile.load(Path(__file__).parents[1]))
    assert json.loads((directory / "compile.json").read_text())["llvm_opt_pipeline"] == "default<O2>"
    assert phase_stack_usage(rv64, "forward", admitted=PHASE_CALLS)[1] == {"memset"}


def test_bf16_tile_moves_in_one_copy_as_column_halves(tmp_path):
    import ctypes
    import subprocess

    import numpy as np

    from atlas_mlir_native.authored_application import _TRANSFER

    source, library = tmp_path / "transfer.c", tmp_path / "transfer.so"
    source.write_text("""#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef struct atlas_host atlas_host;
typedef struct {
  void *context;
  int (*write)(void *, uintptr_t, const uint8_t *, size_t);
  int (*read)(void *, uintptr_t, uint8_t *, size_t);
} atlas_tile_memory_io;
""" + _TRANSFER % 2048 + """
static uint8_t window[2048];
static int calls;
static int put(void *c, uintptr_t at, const uint8_t *from, size_t n) { (void)c; memcpy(window + at, from, n); return ++calls, 0; }
static int get(void *c, uintptr_t at, uint8_t *to, size_t n) { (void)c; memcpy(to, window + at, n); return ++calls, 0; }
int move(uint8_t *tile, uint8_t *device, uint8_t *back) {
  atlas_authored_context ctx = {0, {0, put, get}, 1};
  if (transfer(&ctx, 0, tile, 1, 32, 32)) return -1;
  memcpy(device, window, sizeof window);
  return transfer(&ctx, 0, back, 0, 32, 32) ? -1 : calls;
}
""")
    subprocess.run(["cc", "-O2", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    move = ctypes.CDLL(str(library)).move
    pointer = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    for calls, offset in ((2, 0), (4, 1)):  # word aligned, then not
        tile = np.zeros(2048 + offset, np.uint8)[offset:].reshape(32, 2, 32)
        tile[:] = np.random.default_rng(offset).integers(0, 256, tile.shape)
        device, back = np.zeros_like(tile), np.zeros(2048 + offset, np.uint8)[offset:].reshape(tile.shape)
        assert move(pointer(tile), pointer(device), pointer(back)) == calls
        assert np.array_equal(device.reshape(2, 32, 32), tile.transpose(1, 0, 2))
        assert np.array_equal(back, tile)


def _launch(inputs):
    """A launch over INPUTS and three stored ports, of which the host reads the last and the first."""
    from atlas_mlir_native.launch_link import Launch

    base = 0x90000000
    reads = [dict(address=base + 4096 * i, **port) for i, port in enumerate(inputs)]
    stored = [dict(address=base + 4096 * (len(inputs) + i), bytes=size, layout=layout) for i, (size, layout) in
              enumerate([(2048, "bf16_column_halves"), (1024, "row_major"), (1024, "row_major")])]
    return Launch(("image",), bytes(8), (dict(inputs=reads, outputs=stored),), tuple(enumerate(reads)),
                  ((0, stored[2]), (1, stored[0])))


_PORTS = [dict(bytes=1024, layout="row_major"), dict(bytes=2048, layout="bf16_column_halves"),
          dict(bytes=64, logical_bytes=4, layout="row_major"), dict(bytes=1024, layout="bf16_column_halves")]


def test_a_launch_moves_each_operand_in_order_with_its_own_size(tmp_path):
    import ctypes
    import subprocess

    import numpy as np

    from atlas_mlir.toolchain import data_root
    from atlas_mlir_native.authored_application import _MOVE, _TRANSFER, _placed_source

    launch = _launch(_PORTS * 3)
    source, library = tmp_path / "launch.c", tmp_path / "launch.so"
    source.write_text("""#include "atlas_host.h"
#include <string.h>
""" + _TRANSFER % 2048 + _MOVE + _placed_source("phase", launch, 32) + """
static uint64_t (*trace)[3], (*begun)[3];
static uint8_t *bytes;
static int calls, refused, limit;
static int note(uint64_t kind, uintptr_t at, size_t n) {
  uint64_t row[3] = {kind, at, n};
  if (calls < limit) memcpy(trace[calls], row, sizeof row);
  return calls++ == refused;
}
static int put(void *c, uintptr_t at, const uint8_t *from, size_t n) { (void)c; if (calls < limit) memcpy(bytes + calls * 2048, from, n); return note(0, at, n); }
static int get(void *c, uintptr_t at, uint8_t *to, size_t n) { (void)c; if (calls < limit) memcpy(to, bytes + calls * 2048, n); return note(2, at, n); }
uint64_t atlas_host_now(const atlas_host *h) { (void)h; return 0; }
atlas_host_result atlas_host_ensure_loaded(atlas_host *h, const uint32_t *w, size_t n) { (void)h; (void)w; (void)n; return ATLAS_HOST_OK; }
atlas_host_result atlas_host_start(atlas_host *h, const atlas_host_buffer *b, size_t n) {
  (void)h;
  for (size_t i = 0; i < n && i < (size_t)limit; ++i) {
    uint64_t row[3] = {b[i].address, b[i].size_bytes, b[i].access};
    memcpy(begun[i], row, sizeof row);
  }
  note(1, 0, n);
  return ATLAS_HOST_OK;
}
atlas_host_result atlas_host_wait(atlas_host *h, size_t n) { (void)h; (void)n; return ATLAS_HOST_OK; }
int run(const void *const *in, void *const *out, uint64_t (*rows)[3], uint64_t (*ports)[3], uint8_t *data, int size, int refuse, int *made) {
  static atlas_host host;
  atlas_authored_context ctx = {&host, {put, get, 0}, 1};
  trace = rows, begun = ports, bytes = data, calls = 0, limit = size, refused = refuse;
  int status = phase(&ctx, in, out);
  *made = calls;
  return status;
}
""")
    subprocess.run(["cc", "-O2", "-Wall", "-Werror", "-Wno-unused-function", "-shared", "-fPIC", "-I",
                    str(data_root() / "runtime"), str(source), "-o", str(library)], check=True)
    run = ctypes.CDLL(str(library)).run
    pointers = lambda arrays: (ctypes.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))
    halves = lambda a, size: a[:size].reshape(32, 2, -1).transpose(1, 0, 2).ravel()
    random = np.random.default_rng(0)
    given = [random.integers(0, 256, 2048, np.uint8) for _ in launch.inputs]
    made = [np.zeros(2048, np.uint8) for _ in launch.outputs]
    count = len(given) + 1 + len(made)
    trace, begun = np.zeros((count, 3), np.uint64), np.zeros((count, 3), np.uint64)
    data = random.integers(0, 256, (count, 2048), np.uint8)

    def call(refuse):
        calls = ctypes.c_int()
        status = run(pointers(given), pointers(made), *(a.ctypes.data_as(ctypes.c_void_p) for a in (trace, begun, data)),
                     count, refuse, ctypes.byref(calls))
        return status, calls.value

    assert call(-1) == (0, count)
    size = lambda port: port.get("logical_bytes", port["bytes"])
    row = lambda kind, port: [kind, port["address"], size(port)]
    stored = launch.stored
    moves = [*(row(0, port) for _, port in launch.inputs), [1, 0, len(given) + 3], *(row(2, port) for _, port in launch.outputs)]
    assert trace.tolist() == moves
    read, written = 0, 1  # as atlas_host_access has them
    assert begun[:len(given) + 3].tolist() == [*([port["address"], port["bytes"], read] for _, port in launch.inputs),
                                              *([port["address"], port["bytes"], written] for port in stored)]
    for (_, port), tile, sent in zip(launch.inputs, given, data):
        n = size(port)
        assert np.array_equal(sent[:n], halves(tile, n) if port["layout"] == "bf16_column_halves" else tile[:n])
    assert np.array_equal(made[0][:1024], data[-2][:1024]) and not made[0][1024:].any()
    assert np.array_equal(halves(made[1], 2048), data[-1])
    for refuse in [*range(len(given)), *range(len(given) + 1, count)]:  # A refused move ends the launch, and no other follows it.
        trace[:] = 0
        assert call(refuse) == (-2, refuse + 1)
        assert trace.tolist() == moves[:refuse + 1] + [[0, 0, 0]] * (count - refuse - 1)


def test_the_code_of_a_launch_does_not_grow_with_its_ports():
    import re

    from atlas_mlir_native.authored_application import _placed_source

    sources = [_placed_source("phase", _launch(_PORTS * n), 32) for n in (1, 2000)]
    small, large = (re.sub(r"\{.*\}|\d+", "", source) for source in sources)
    assert small == large and small.count("move(ctx, ") == 2
    assert sources[0].count(";") == sources[1].count(";")  # also in the braces that the line above leaves out
