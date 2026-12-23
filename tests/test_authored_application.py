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
