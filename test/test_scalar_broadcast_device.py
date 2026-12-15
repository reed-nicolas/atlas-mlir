"""Immutable scalar gather uses one checked device loop with exact raw bits."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from atlas_mlir_native.binding import DRAM_BASE, TILE_BYTES, TARGET_IDENTITY
from atlas_mlir_native.scalar_broadcast import compile_source, prepare_c_package, prepare_source, virtual_program
from merlin.compiler.semantic.model import ConstantBinding, IndexMap, KernelRequest, SemanticNode, TensorType, pointwise_identity_maps

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("ATLAS_OOT_BIN_DIR", ROOT / "build/bin"))


def request(raw=b"\x00\x00\x80\x3f", shape=(3, 257), dtype="f32", encoding="f32-le-raw"):
    scalar = SemanticNode("scalar", "constant", (), TensorType((), dtype, "raw-bit-pattern"), effect="constant")
    output = SemanticNode("broadcast", "gather", (scalar.id,), replace(scalar.type, shape=shape),
                          index_maps=(IndexMap(len(shape), (), ()), pointwise_identity_maps(len(shape), 1)[0]))
    return KernelRequest((scalar, output), (output.id,), ("external",), (), TARGET_IDENTITY, "diagnostic",
                         constants=(ConstantBinding(scalar.id, encoding, raw.hex()),))


class ScalarBroadcastRecognitionTest(unittest.TestCase):
    def test_bits_and_private_tail(self):
        for raw, dtype, encoding in ((b"\x34\x12\xc0\x7f", "f32", "f32-le-raw"),
                                     (b"\x00\x80", "bf16", "bf16-le-raw"),
                                     (b"\xff", "i8", "i8"),
                                     (b"\x01\x00\x00\x00\x00\x00\xf0\x7f", "f64", "f64-le-raw")):
            with self.subTest(dtype=dtype):
                plan = prepare_source(request(raw, dtype=dtype, encoding=encoding))
                self.assertEqual(plan.tile, raw * (1024 // len(raw)))
                self.assertGreaterEqual(plan.physical_bytes, plan.output_bytes)
                self.assertLess(plan.physical_bytes - plan.output_bytes, 1024)

    def test_refuses_dynamic_source_and_changed_maps_or_type(self):
        source = request()
        scalar, output = source.nodes
        changed = (replace(source, nodes=(replace(scalar, op="input", effect="input"), output),
                           input_storages=((scalar.id, "external"),), constants=()),
                   replace(source, nodes=(scalar, replace(output, attrs=(("extra", 1),)))),
                   replace(source, nodes=(scalar, replace(output, index_maps=(IndexMap(2, (), ()), IndexMap(2, ((0, 1), (1, 0)), (0, 0)))))),
                   replace(source, nodes=(scalar, replace(output, type=replace(output.type, dtype="bf16")))))
        for region in changed:
            with self.assertRaises(ValueError):
                prepare_source(region)

    def test_selected_window_is_enforced(self):
        with self.assertRaisesRegex(RuntimeError, "I/O window"):
            virtual_program(prepare_source(request(shape=(131072,))))


class ScalarBroadcastCompilationTest(unittest.TestCase):
    def test_checked_loop_c_export_and_publication_replay(self):
        source = request()
        with tempfile.TemporaryDirectory(prefix="atlas-scalar-broadcast-") as directory:
            compiled = Path(directory) / "compiled"
            compile_source(None, source, target_source=ROOT, destination=compiled, limits=None)
            machine = (compiled / "atlas-machine.mlir").read_text()
            self.assertIn("atlas.generated", machine)
            self.assertIn("atlas.virtual_cfg_contract", machine)
            self.assertIn("atlas.virtual_buffer_contract", machine)
            self.assertIn('"atlas.branch"', machine)
            record, files = prepare_c_package(source, compiled, "broadcast", target_source=ROOT)
            self.assertEqual(record["input_node_ids"], [])
            self.assertEqual(record["launches_per_invocation"], 1)
            package = Path(directory) / "c"
            package.mkdir()
            for name, payload in files.items():
                path = package / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
            with self.subTest(compiler="cc"):
                subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                                str(package / "broadcast.c"), "-I", str(package)], check=True, capture_output=True)
            # Even a self-consistently rehashed native manifest cannot replace the source loop.
            virtual = compiled / "atlas-virtual.mlir"
            virtual.write_text(virtual.read_text().replace("%count = arith.constant 4", "%count = arith.constant 3"))
            manifest = json.loads((compiled / "manifest.json").read_text())
            import hashlib
            manifest["stage_artifacts"][virtual.name] = hashlib.sha256(virtual.read_bytes()).hexdigest()
            (compiled / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "virtual source differs"):
                prepare_c_package(source, compiled, "broadcast", target_source=ROOT)

    def test_pin_shape_compiles_with_constant_image_size(self):
        from atlas_mlir_native.options import CodegenOptions, codegen_options

        sizes = []
        with codegen_options(CodegenOptions(io_memory_bytes=16 * 1024 * 1024)):
            for shape in ((3, 257), (1, 64, 5632)):
                with tempfile.TemporaryDirectory(prefix="atlas-broadcast-shape-") as directory:
                    compiled = Path(directory) / "compiled"
                    compile_source(None, request(shape=shape), target_source=ROOT, destination=compiled, limits=None)
                    sizes.append(len((compiled / "program.bin").read_bytes()) // 4)
        self.assertEqual(sizes, [41, 41])

    def test_raw_nan_payload_signed_zero_and_tail_on_penguin(self):
        from penguin_model import run_at

        with tempfile.TemporaryDirectory(prefix="atlas-broadcast-model-") as directory:
            for raw, dtype, encoding in ((b"\x34\x12\xc0\x7f", "f32", "f32-le-raw"),
                                         (b"\x00\x80", "bf16", "bf16-le-raw"),
                                         (b"\xfe", "i8", "i8")):
                with self.subTest(dtype=dtype):
                    source = request(raw, shape=(1031,), dtype=dtype, encoding=encoding)
                    plan = prepare_source(source)
                    compiled = Path(directory) / dtype
                    compile_source(None, source, target_source=ROOT, destination=compiled, limits=None)
                    initial = bytearray((i * 17 + 23) % 256 for i in range(TILE_BYTES + plan.physical_bytes + 64))
                    initial[:1024] = plan.tile
                    run, actual = run_at((compiled / "program.bin").read_bytes(), DRAM_BASE, initial,
                                         interlocked=True, vmem_fill=0xcd, max_cycles=100_000_000)
                    self.assertTrue(run.halted and run.halt == "ecall", run.error)
                    expected = bytearray(initial)
                    expected[TILE_BYTES:TILE_BYTES + plan.physical_bytes] = plan.tile * plan.tiles
                    self.assertEqual(actual, bytes(expected))
                    self.assertEqual(actual[TILE_BYTES:TILE_BYTES + plan.output_bytes], raw * 1031)


if __name__ == "__main__":
    unittest.main()
