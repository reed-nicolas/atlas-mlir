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
  if (transfer(&ctx, 0, tile, 1, 32, 32, 32)) return -1;
  memcpy(device, window, sizeof window);
  return transfer(&ctx, 0, back, 0, 32, 32, 32) ? -1 : calls;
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


@pytest.mark.parametrize("unread, fill", [((0, 0), False), ((256, 1540), False), ((256, 1540), True), ((1024, 2048), True)])
def test_a_launch_moves_each_operand_in_order_with_its_own_size(tmp_path, unread, fill):
    """The host leaves out the last bytes of a result, by whole rows of column halves. The check can fill them."""
    import ctypes
    import subprocess

    import numpy as np

    from atlas_mlir.toolchain import data_root
    from atlas_mlir_native.authored_application import _MOVE, _TRANSFER, _placed_source

    launch = _launch(_PORTS * 3)
    source, library = tmp_path / "launch.c", tmp_path / "launch.so"
    source.write_text("""#include "atlas_host.h"
#include <string.h>
""" + _TRANSFER % 2048 + _MOVE + _placed_source("phase", launch, 32, unread) + """
static uint64_t (*trace)[3];
static uint8_t *bytes;
static int calls, refused;
static int note(uint64_t kind, uintptr_t at, size_t n) {
  uint64_t row[3] = {kind, at, n};
  memcpy(trace[calls], row, sizeof row);
  return calls++ == refused;
}
static int put(void *c, uintptr_t at, const uint8_t *from, size_t n) { (void)c; memcpy(bytes + calls * 2048, from, n); return note(0, at, n); }
static int get(void *c, uintptr_t at, uint8_t *to, size_t n) { (void)c; memcpy(to, bytes + calls * 2048, n); return note(2, at, n); }
uint64_t atlas_host_now(const atlas_host *h) { (void)h; return 0; }
atlas_host_result atlas_host_ensure_loaded(atlas_host *h, const uint32_t *w, size_t n) { (void)h; (void)w; (void)n; return ATLAS_HOST_OK; }
atlas_host_result atlas_host_start(atlas_host *h, const atlas_host_buffer *b, size_t n) { (void)h; note(1, b[n - 1].address, n); return ATLAS_HOST_OK; }
atlas_host_result atlas_host_wait(atlas_host *h, size_t n) { (void)h; (void)n; return ATLAS_HOST_OK; }
int run(const void *const *in, void *const *out, uint64_t (*rows)[3], uint8_t *data, int refuse) {
  static atlas_host host;
  atlas_authored_context ctx = {&host, {put, get, 0}, 1};
  trace = rows, bytes = data, calls = 0, refused = refuse;
  int status = phase(&ctx, in, out);
  return status ? status : calls;
}
""")
    subprocess.run(["cc", "-O2", "-Wall", "-Werror", "-Wno-unused-function", "-shared", "-fPIC", "-I",
                    str(data_root() / "runtime"), *["-DATLAS_FILL_UNREAD"] * fill, str(source), "-o", str(library)], check=True)
    run = ctypes.CDLL(str(library)).run
    pointers = lambda arrays: (ctypes.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))
    halves = lambda a, size: a[:size].reshape(32, 2, -1).transpose(1, 0, 2).ravel()
    random = np.random.default_rng(0)
    given = [random.integers(0, 256, 2048, np.uint8) for _ in launch.inputs]
    made = [np.zeros(2048, np.uint8) for _ in launch.outputs]
    # The second result has 32 rows of two halves with 32 bytes each.
    first, rows = 1024 - unread[0], 32 - unread[1] // 64
    count = len(given) + 1 + (2 if rows == 32 else 3)
    trace, data = np.zeros((count, 3), np.uint64), random.integers(0, 256, (count, 2048), np.uint8)
    call = lambda refuse: run(pointers(given), pointers(made), trace.ctypes.data_as(ctypes.c_void_p),
                              data.ctypes.data_as(ctypes.c_void_p), refuse)
    assert call(-1) == count
    size = lambda port: port.get("logical_bytes", port["bytes"])
    row = lambda kind, port: [kind, port["address"], size(port)]
    stored = launch.stored
    assert trace.tolist() == [*(row(0, port) for _, port in launch.inputs), [1, stored[-1]["address"], len(given) + 3],
                              [2, stored[2]["address"], first], *([[2, stored[0]["address"], 2048]] if rows == 32 else [
                                  [2, stored[0]["address"] + half, 32 * rows] for half in (0, 1024)])]
    for (_, port), tile, sent in zip(launch.inputs, given, data):
        n = size(port)
        assert np.array_equal(sent[:n], halves(tile, n) if port["layout"] == "bf16_column_halves" else tile[:n])
    left, table = 255 if fill else 0, made[1].reshape(32, 2, 32)
    results = data[len(given) + 1:]
    assert np.array_equal(made[0][:first], results[0][:first]) and not made[0][1024:].any()
    assert (made[0][first:1024] == left).all() and (table[rows:] == left).all()
    sent = results[1].reshape(2, 32, 32) if rows == 32 else results[1:3].reshape(2, 64, 32)
    assert np.array_equal(table[:rows], sent[:, :rows].transpose(1, 0, 2))
    for refuse in (0, len(given) - 1, count - 2, count - 1):  # A refused move ends the launch.
        assert call(refuse) == -2


def test_the_code_of_a_launch_does_not_grow_with_its_ports():
    import re

    from atlas_mlir_native.authored_application import _placed_source

    small, large = (re.sub(r"\{.*\}|\d+", "", _placed_source("phase", _launch(_PORTS * n), 32, (0, 64))) for n in (1, 2000))
    assert small == large


def test_a_host_region_reads_the_rows_that_its_slices_and_concats_keep():
    from atlas_mlir_native.authored_application import _used_rows
    from merlin.compiler.frontend import ir

    tile = "tensor<32x32xbf16>"
    names = ["left", "right", "top", "bottom", "whole", "strided", "dropped", "unused"]
    module = ir.parse(f"""
func.func @forward({", ".join(f"%{name}: {tile}" for name in names)}) -> (tensor<24x64xbf16>, tensor<4x32xbf16>, tensor<16x32xbf16>, tensor<32xbf16>, {tile}) {{
  %wide = tensor.concat dim(1) %left, %right : ({tile}, {tile}) -> tensor<32x64xbf16>
  %rows = tensor.extract_slice %wide[0, 0] [24, 64] [1, 1] : tensor<32x64xbf16> to tensor<24x64xbf16>
  %tall = tensor.concat dim(0) %top, %bottom : ({tile}, {tile}) -> tensor<64x32xbf16>
  %some = tensor.extract_slice %tall[33, 0] [4, 32] [1, 1] : tensor<64x32xbf16> to tensor<4x32xbf16>
  %step = tensor.extract_slice %strided[0, 0] [16, 32] [2, 1] : {tile} to tensor<16x32xbf16>
  %line = tensor.extract_slice %dropped[3, 0] [1, 32] [1, 1] : {tile} to tensor<32xbf16>
  %head = tensor.extract_slice %whole[0, 0] [2, 32] [1, 1] : {tile} to tensor<2x32xbf16>
  func.return %rows, %some, %step, %line, %whole : tensor<24x64xbf16>, tensor<4x32xbf16>, tensor<16x32xbf16>, tensor<32xbf16>, {tile}
}}""")
    seen = {}
    used = [_used_rows(value, seen) for value in ir.entry_function(module).body.block.args]
    # The second tile of the tall one gives its rows 1 to 4, and the first tile stands wholly before them.
    assert dict(zip(names, used)) == dict(left=24, right=24, top=32, bottom=5, whole=32, strided=32, dropped=32, unused=0)


def test_the_host_reads_the_rows_of_a_result_that_any_of_its_steps_needs():
    """A tile can go to the output, to host regions, and to later images of the same launch."""
    from atlas_mlir_native.authored_application import _result_rows, _used_rows
    from atlas_mlir_native.launch_link import symbol
    from merlin.compiler.frontend import ir

    tile = "tensor<32x32xbf16>"
    head = ir.entry_function(ir.parse(f"""
func.func @forward(%a: {tile}, %b: {tile}, %rate: tensor<f32>) -> (tensor<9x32xbf16>, tensor<20x32xbf16>, tensor<f32>) {{
  %0 = tensor.extract_slice %a[0, 0] [9, 32] [1, 1] : {tile} to tensor<9x32xbf16>
  %1 = tensor.extract_slice %b[0, 0] [20, 32] [1, 1] : {tile} to tensor<20x32xbf16>
  func.return %0, %1, %rate : tensor<9x32xbf16>, tensor<20x32xbf16>, tensor<f32>
}}""")).body.block
    entry = ir.entry_function(ir.parse(f"""
func.func private @make() -> ({", ".join([tile] * 6)}, tensor<f32>)
func.func private @more({tile}) -> {tile}
func.func private @host({tile}, {tile}, tensor<f32>) -> {tile}
func.func @forward() -> ({tile}, {tile}, {tile}) {{
  %t:7 = func.call @make() : () -> ({", ".join([tile] * 6)}, tensor<f32>)
  %next = func.call @more(%t#3) : ({tile}) -> {tile}
  %far = func.call @more(%t#4) : ({tile}) -> {tile}
  %x = func.call @host(%t#0, %t#1, %t#6) : ({tile}, {tile}, tensor<f32>) -> {tile}
  %y = func.call @host(%t#1, %t#5, %t#6) : ({tile}, {tile}, tensor<f32>) -> {tile}
  func.return %t#0, %t#1, %t#2 : {tile}, {tile}, {tile}
}}""")).body.block
    make, following, *_ = entry.ops
    assert symbol(make) == "make"
    count = lambda joined: [_result_rows(v, [make, following], entry.last_op, joined, {"host": head.args}, {})
                            for v in make.results]
    # The output keeps 12, 5, and 7 rows of its tiles. The regions read 9 rows of the first and 20 of the second.
    assert count([12, 5, 7]) == [12, 20, 7, 0, 32, 20, 1]
    assert count([]) == [32, 32, 32, 0, 32, 20, 1]
    assert _used_rows(head.args[2], {}) == 1


def test_the_window_ends_where_the_constants_of_the_images_start(tmp_path):
    from hashlib import sha256

    from atlas_mlir.exactness.check_model import memory_windows, resident_arena
    from atlas_mlir.exactness.model_runtime import active_dram_prefix, constant_spans
    from atlas_mlir_native.authored_application import _layout

    base, end, arena = 0x90000000, 0xC0000000, bytes(range(256)) * 32
    first = end - len(arena)

    def layout(*inputs):
        ports = [dict(address=a, bytes=n) for a, n in inputs], [dict(address=base + 4096, bytes=2048)]
        return _layout([], [], {}, {}, [bytes(4)], [ports], clock=1, workspace_bytes=64, calls=[], onchip=False, arena=arena)

    deployment, (plan,), *_ = layout((base, 1024), (first, 1024), (first + 1024, 1024), (first + 4096, 2048))
    assert deployment["window"] == deployment["provider"]["window"] == dict(address=base, bytes=first - base)
    row = dict(address=first, bytes=8192, sha256=sha256(arena).hexdigest())
    assert deployment["resident"] == dict(row, path="handoff/resident.bin", loads=[dict(row, name="constants")])
    assert [r["address"] for r in deployment["provider"]["reservations"]] == [base, base + 4096]
    memory_windows(deployment)
    (tmp_path / "handoff").mkdir()
    (tmp_path / "handoff/resident.bin").write_bytes(arena)
    assert resident_arena(deployment, tmp_path) == arena
    # The simulated launch sees its live ports, and each run of its constants, but nothing between them.
    assert active_dram_prefix(plan, base, end - base, first - base) == 6144
    assert constant_spans(plan, first, end) == [(first, first + 2048), (first + 4096, first + 6144)]
    # A live port that the workspace overlaps would still pass the check of the kit, which keeps the two memories apart.
    deployment["provider"]["reservations"][1]["bytes"] = 2049
    with pytest.raises(AssertionError, match="reservation overlaps a published buffer"):
        memory_windows(deployment)
    for port in ((first - 32, 1024), (end - 32, 1024)):
        with pytest.raises(ValueError, match="leaves the device window"):
            layout((base, 1024), port)


@pytest.mark.parametrize("address, length, refused", [
    (0, 2048, False), (6144, 32, True), (1 << 20, 1024, False), ((1 << 20) + 1024, 32, True), ((1 << 20) - 32, 64, True)])
def test_a_launch_with_constants_reads_nothing_between_its_live_ports_and_them(monkeypatch, address, length, refused):
    from collections import Counter
    from hashlib import sha256

    from atlas_mlir.exactness import check_model
    monkeypatch.syspath_prepend(str(Path(check_model.__file__).parent))
    from penguin_runtime import PenguinFunctionalRuntime, dma_window

    base, start = 0x90000000, 0x90000000 + (1 << 20)
    runtime = object.__new__(PenguinFunctionalRuntime)
    runtime.dma_window, runtime.starts = dma_window(base, (1 << 20) + 4096, 1 << 20, memory="dram"), 1
    runtime.dma_beyond_active = runtime.dma_transfers = 0
    runtime.dma_bytes, runtime.dma_spans, runtime.dma_sequence = Counter(), {}, sha256()
    row = dict(op="load", mem="dram", addr=base + address, vmem=0, bytes=length, cycle=0)
    if refused:
        with pytest.raises(AssertionError, match="neither a live port nor a constant"):
            runtime.check_dma([row], 6144, [(start, start + 1024)])
    else:
        runtime.check_dma([row], 6144, [(start, start + 1024)])
        assert runtime.dma_bytes == {"load": length}


def test_each_constant_piece_of_the_images_has_one_place(monkeypatch):
    from types import SimpleNamespace

    from atlas_mlir_native import launch_link
    from merlin.compiler.frontend import ir

    tile = "tensor<32x32xf8E4M3FN>"
    port = lambda address, **row: dict(dict(address=address, bytes=1024, dtype="fp8_e4m3fn", layout="row_major"), **row)
    base = 0x90000000
    single = dict(inputs=[port(base), port(base + 4096)], outputs=[port(base + 8192)])
    ranged = dict(inputs=[port(base), port(base + 4096), port(base + 5120)], outputs=[port(base + 8192)],
                  loop=dict(rhs_base=base + 4096, rhs_bytes=2048))
    other = dict(inputs=[port(base), port(base + 4096, layout="other")], outputs=[port(base + 8192)])
    images = {name: (SimpleNamespace(code=b"", abi=dict(abi, geometry=dict(input_base=base))), None)
              for name, abi in dict(one=single, two=ranged, three=other, four=single, stuck=single).items()}
    entry = ir.entry_function(ir.parse(f"""
func.func private @one({tile}, {tile}) -> {tile}
func.func private @two({tile}, {tile}, {tile}) -> {tile}
func.func private @three({tile}, {tile}) -> {tile}
func.func private @four({tile}, {tile}) -> {tile}
func.func private @stuck({tile}, {tile}) -> {tile}
func.func @forward(%x: {tile}, %a: {tile}, %b: {tile}, %c: {tile}) -> {tile} {{
  %0 = func.call @one(%x, %a) : ({tile}, {tile}) -> {tile}
  %1 = func.call @two(%0, %a, %b) : ({tile}, {tile}, {tile}) -> {tile}
  %2 = func.call @three(%1, %a) : ({tile}, {tile}) -> {tile}
  %3 = func.call @four(%2, %a) : ({tile}, {tile}) -> {tile}
  %4 = func.call @stuck(%3, %c) : ({tile}, {tile}) -> {tile}
  func.return %4 : {tile}
}}""")).body.block
    monkeypatch.setattr(launch_link, "_can_move", lambda name, image, design: None if name == "stuck" else set())
    calls = list(entry.ops)[:-1]
    slots, groups = launch_link.ConstantSlots(entry.args[1:], 0xC0000000), [calls[:2], *([call] for call in calls[2:])]
    for group in groups:
        slots.add(group, images, None)
    # A tile, the range of a loop with this tile, and the tile in another layout. The fourth image reads the first place.
    assert slots.bytes == 3 * 4096 and slots.base == 0xC0000000 - 3 * 4096
    places = [slots.places(group, images, None) for group in groups]
    at = base + 4096
    assert places == [[{at: slots.base}, {at: slots.base + 4096}], [{at: slots.base + 8192}], [{at: slots.base}], [{}]]
    # An image alone leaves no hole where its constants stood, and one that cannot move keeps its addresses.
    monkeypatch.setattr(launch_link, "join_images", lambda *_: b"")
    alone = launch_link.link_launch(groups[2], images, None, slots)
    assert launch_link.port_addresses(alone.ports[0]) == [base, slots.base, base + 4096]
    assert [v for v, _ in alone.inputs] == [calls[3].arguments[0]] and [v for v, _ in alone.constants] == [entry.args[1]]
    stuck = launch_link.link_launch(groups[3], images, None, slots)
    assert launch_link.port_addresses(stuck.ports[0]) == launch_link.port_addresses(single)
    assert [v for v, _ in stuck.inputs] == [calls[3].results[0], entry.args[3]] and not stuck.constants
