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
