"""Functional SSA, allocation-aware fusion and the checked Merlin compiler entry."""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("ATLAS_OOT_BIN_DIR", ROOT / "build/bin")).resolve()
EXAMPLE = ROOT / "examples/handoff/merlin_tile/continuation.mlir"


@unittest.skipUnless((BIN / "atlas-opt").is_file(), "build atlas-opt and atlas-emit")
class AtlasTileTests(unittest.TestCase):
    def opt(self, source, *flags, check=True):
        return subprocess.run([BIN / "atlas-opt", *flags, "-"], input=source, text=True,
                              capture_output=True, check=check)

    def test_shared_weight_and_ordered_continuation(self):
        virtual = self.opt(EXAMPLE.read_text(), "--lower-atlas-tile-to-virtual").stdout
        self.assertEqual(virtual.count('"atlas.virtual_input_fp8"'), 4)
        self.assertEqual(virtual.count('"atlas.virtual_mxu_accumulate"'), 1)
        optimized = self.opt(virtual, "--reuse-atlas-immutable-weights").stdout
        self.assertEqual(optimized.count('"atlas.virtual_input_fp8"'), 3)
        machine = self.opt(optimized, "--atlas-compile-unscheduled").stdout
        self.assertEqual(machine.count('kind = "accumulate"'), 1)
        self.assertEqual(machine.count('"atlas.mxu_pop"'), 1)
        explicit = self.opt(optimized.replace(", atlas.retain_bf16_accumulators", ""),
                            "--atlas-compile-unscheduled").stdout
        self.assertEqual(explicit.count('"atlas.mxu_pop"'), 2)

    def test_both_returned_partials_survive(self):
        source = EXAMPLE.read_text().replace(" -> tensor<32x32xbf16> {",
                                             " -> (tensor<32x32xbf16>, tensor<32x32xbf16>) {")
        source = source.replace("return %second : tensor<32x32xbf16>",
                                "return %second, %first : tensor<32x32xbf16>, tensor<32x32xbf16>")
        machine = self.opt(source, "--lower-atlas-tile-to-virtual",
                           "--reuse-atlas-immutable-weights", "--atlas-compile-unscheduled").stdout
        self.assertEqual(machine.count('"atlas.mxu_pop"'), 2)

    def test_packed_independent_tiles_share_one_weight_transfer(self):
        source = """module {
  func.func @rows(%a0: tensor<32x32xf8E4M3FN>, %a1: tensor<32x32xf8E4M3FN>, %w: tensor<32x32xf8E4M3FN>)
      -> (tensor<32x32xbf16>, tensor<32x32xbf16>) {
    %r0 = "atlas_tile.mxu1_matmul"(%a0, %w) : (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16>
    %r1 = "atlas_tile.mxu1_matmul"(%a1, %w) : (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16>
    return %r0, %r1 : tensor<32x32xbf16>, tensor<32x32xbf16>
  }
}
"""
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            report = Path(tmp) / "abi.json"
            virtual = self.opt(source, f"--lower-atlas-tile-to-virtual=abi-report={report} "
                                       "authored-readout=scale load-sides=1").stdout
            abi = json.loads(report.read_text())
        self.assertEqual(virtual.count('"atlas.virtual_dma_load_fp8"'), 4)
        self.assertEqual(virtual.count('"atlas.virtual_mxu_reset"'), 2)
        self.assertEqual(virtual.count('"atlas.virtual_dma_store_bf16"'), 2)
        self.assertIn("atlas.output_dram_bytes = 4096 : i64", virtual)
        first, second = abi["outputs"]
        self.assertEqual(second["address"] - first["address"], first["bytes"])
        self.assertEqual(first["address"], abi["inputs"][-1]["address"] + abi["inputs"][-1]["bytes"])
        refused = self.opt(source, "--lower-atlas-tile-to-virtual=authored-readout=qk_scale", check=False)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("invalid authored contraction readout", refused.stderr)

    def test_other_tile_width_is_rejected_by_registered_dialect(self):
        wrong = EXAMPLE.read_text().replace("32x32xf8", "32x16xf8")
        result = self.opt(wrong, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error", result.stderr)

    @unittest.skipUnless(os.environ.get("MERLIN_OOT_DESIGN"), "set MERLIN_OOT_DESIGN to the selected Atlas spec")
    def test_manifest_entry_preserves_abi_and_refuses_contract_changes(self):
        from merlin.compiler.interface.tiles import contract_digest, tile_program
        from merlin.contracts import load_design
        from merlin.oot.grading.probe import _check_record
        from merlin.oot.repository.composition import resolve
        from merlin.oot.repository import hooks, manifest

        design_path = Path(os.environ["MERLIN_OOT_DESIGN"]).resolve()
        design = load_design(design_path)
        text = tile_program(design, "mxu1_matmul", seeded=True)
        with tempfile.TemporaryDirectory() as scratch:
            temporary = Path(scratch)
            source = temporary / "input.mlir"
            source.write_text(text)
            cfg = hooks.context(hooks.load(ROOT, manifest.load(ROOT)))
            cfg["designs"] = {design.name: str(design_path)}
            context = temporary / "context.json"
            context.write_text(json.dumps(cfg))
            out = temporary / "build"
            command = [sys.executable, ROOT / "tools/compile.py", source, "--context", context, "--out"]
            subprocess.run([*command, out], check=True)
            self.assertFalse(_check_record(resolve(ROOT), out))
            abi = json.loads((out / "abi.json").read_text())
            self.assertEqual([r["bytes"] for r in abi["inputs"]], [1024, 1024, 2048])
            self.assertEqual(abi["outputs"][0]["address"], 0x90001800)
            record = json.loads((out / "compile.json").read_text())
            self.assertEqual(record["device_image"]["instruction_counts"]["VMATMUL_ACC_MXU1"], 1)
            self.assertEqual(sum(record["device_image"]["instruction_counts"].values()),
                             record["device_image"]["word_count"])
            self.assertEqual(record["input_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(record["device_image"]["sha256"], hashlib.sha256((out / "program.bin").read_bytes()).hexdigest())

            fake_bin = temporary / "bin"
            fake_bin.mkdir()
            (fake_bin / "atlas-opt").symlink_to(BIN / "atlas-opt")
            fake_emit = fake_bin / "atlas-emit"
            fake_emit.write_text(
                f"#!{sys.executable}\n"
                "import subprocess, sys\n"
                "if sys.argv[1] != '--tile-abi':\n"
                "    for channel in range(8):\n"
                "        print(f'{0x0093827b | (channel << 12):08x}', flush=True)\n"
                f"sys.exit(subprocess.call([{str(BIN / 'atlas-emit')!r}, *sys.argv[1:]]))\n"
            )
            fake_emit.chmod(0o755)
            unsafe = temporary / "unsafe"
            result = subprocess.run([*command, unsafe, "--native-bin", fake_bin], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("DMA ring order check failed at word 7", result.stderr)
            self.assertFalse(unsafe.exists())

            wrong = text.replace(contract_digest(design, "mxu1_matmul"), "0" * 64)
            source.write_text(wrong)
            rejected = temporary / "rejected"
            result = subprocess.run([*command, rejected], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("contract", result.stderr)
            self.assertFalse(rejected.exists())
            native = self.opt(wrong, "--allow-unregistered-dialect",
                              "--convert-merlin-input-to-atlas-tile", check=False)
            self.assertNotEqual(native.returncode, 0)
            self.assertIn("unimplemented Atlas", native.stderr)

    @unittest.skipUnless(os.environ.get("MERLIN_OOT_DESIGN"), "set MERLIN_OOT_DESIGN to the selected Atlas spec")
    def test_bound_contracts_compile_through_the_image_gate(self):
        from merlin.compiler.frontend import ir
        from merlin.compiler.interface.materialize import stamp
        from merlin.compiler.interface.tiles import SCALED, TILE, signature, tile_op
        from merlin.contracts import load_design, write_design
        from merlin.oot.grading.probe import _check_record
        from merlin.oot.repository.composition import resolve
        from merlin.oot.repository import hooks, manifest
        from xdsl.dialects import builtin, func
        from xdsl.ir import Block, Region
        sys.path.insert(0, str(ROOT / "python"))
        from atlas_mlir_native.contracts import PRODUCT, QUANTIZE

        design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]).resolve())

        def program(mapping, scaled, operands, configuration=None, void=False, order=None, returns=None,
                    symbol="forward", design=design):
            inputs, _ = signature(design, mapping, scaled=scaled, operands=operands)
            block = Block(arg_types=inputs)
            arguments = [block.args[i] for i in order or range(len(inputs))]
            op = tile_op(design, mapping, arguments, name=SCALED if scaled else TILE, configuration=configuration)
            results = [] if void else [op.results[i] for i in returns or range(len(op.results))]
            block.add_ops((op, func.ReturnOp(*results)))
            outputs = [result.type for result in results]
            module = builtin.ModuleOp([func.FuncOp(symbol, (inputs, outputs), Region(block))])
            stamp(module, "forward", {design.name: design.sha256})
            return ir.print_generic(module)

        code = builtin.DictionaryAttr({"scale_code": builtin.IntegerAttr(120, 64)})
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as scratch:
            temporary = Path(scratch)
            write_design(design, temporary / "design")
            cfg = hooks.context(hooks.load(ROOT, manifest.load(ROOT)), designs={design.name: str(temporary / "design")})

            def compile(name, text, context=cfg, binaries=BIN):
                (temporary / f"{name}.mlir").write_text(text)
                (temporary / f"{name}.json").write_text(json.dumps(context))
                return subprocess.run([sys.executable, ROOT / "tools/compile.py", temporary / f"{name}.mlir",
                                       "--context", temporary / f"{name}.json", "--out", temporary / name,
                                       "--native-bin", binaries], capture_output=True, text=True)

            self.assertEqual(compile("quantize", program(QUANTIZE, False, 1, code)).returncode, 0)
            self.assertFalse(_check_record(resolve(ROOT), temporary / "quantize"))
            self.assertIn("atlas_tile.vpu_quantize_static", (temporary / "quantize/tile.mlir").read_text())
            abi = json.loads((temporary / "quantize/abi.json").read_text())
            self.assertEqual([p["bytes"] for p in abi["inputs"]], [2048])
            self.assertEqual([p["bytes"] for p in abi["outputs"]], [1024, 32])
            counts = json.loads((temporary / "quantize/compile.json").read_text())["device_image"]["instruction_counts"]
            self.assertTrue(all(counts.get(name) for name in ("VLOAD", "VFP8PACK", "VSTORE")))
            self.assertIn("arith.constant 120", (temporary / "quantize/virtual.mlir").read_text())
            unencodable = program(QUANTIZE, False, 1, code).replace("120 : i64", "255 : i64")
            converted = self.opt(unencodable, "--allow-unregistered-dialect", "--convert-merlin-input-to-atlas-tile",
                                 check=False)
            self.assertNotEqual(converted.returncode, 0)
            self.assertNotIn("atlas_tile", converted.stdout)

            # The PACK builder and the scaled contraction read the converted tile stage, not the Merlin input.
            staged = temporary / "staged-bin"
            staged.mkdir()
            (staged / "atlas-emit").symlink_to(BIN / "atlas-emit")
            (staged / "atlas-opt").write_text(
                f'#!/bin/sh\n"{BIN / "atlas-opt"}" "$@" || exit $?\n'
                'case "$*" in *convert-merlin-input-to-atlas-tile*)\n'
                "  sed -i -e 's/scale_code = 120/scale_code = 121/' \\\n"
                "    -e 's/mxu1_scaled_matmul/mxu1_unscaled/' tile.mlir;;\n"
                "esac\n")
            (staged / "atlas-opt").chmod(0o755)
            self.assertEqual(compile("restaged", program(QUANTIZE, False, 1, code), binaries=staged).returncode, 0)
            self.assertIn("arith.constant 121", (temporary / "restaged/virtual.mlir").read_text())
            self.assertIn("tile stage", compile("unstaged", program(PRODUCT, True, 4), binaries=staged).stderr)

            self.assertEqual(compile("biased", program(PRODUCT, True, 5)).returncode, 0)
            abi = json.loads((temporary / "biased/abi.json").read_text())
            self.assertEqual([p["bytes"] for p in abi["inputs"]], [1024, 1024, 64, 64])
            self.assertEqual([p["bytes"] for p in abi["outputs"]], [2048])
            record = json.loads((temporary / "biased/compile.json").read_text())
            self.assertFalse(_check_record(resolve(ROOT), temporary / "biased"))
            self.assertIn("atlas_tile.mxu1_scaled_matmul", (temporary / "biased/tile.mlir").read_text())
            counts = record["device_image"]["instruction_counts"]
            self.assertEqual((counts["VMATMUL_MXU1"], counts["VMUL_BF16"], counts.get("VADD_BF16", 0)), (1, 1, 1))

            import numpy as np
            import torch
            from atlas_mlir.torchao import activate
            from atlas_mlir_native.reference_eval import device
            activate()
            import reference.ref_numerics as rn
            from algos.granularity import scale_exp
            from scripts.tile_flow.hw_fixtures import contraction_nt
            model, _ = device.penguin()

            def execute(name, data):
                abi = json.loads((temporary / name / "abi.json").read_text())
                ports = [*abi["inputs"], *abi["outputs"]]
                run = model.run_program((temporary / name / "program.bin").read_bytes(), interlocked=True,
                                        scratch=temporary, dram=list(zip((p["address"] for p in abi["inputs"]), data)),
                                        dump_dram=[(port["address"], port["bytes"]) for port in ports])
                self.assertTrue(run.halted and run.halt in ("ecall", "ebreak"), (run.stop, run.error))
                return run.dram[:len(abi["inputs"])], run.dram[len(abi["inputs"]):]

            values = torch.from_numpy(np.random.default_rng(3).uniform(-3, 3, (32, 32)).astype(np.float32))
            values = values.to(torch.bfloat16)
            values[0, 0] = 3.0
            (consumed,), (codes, scale) = execute("quantize", [values.view(torch.int16).numpy().tobytes()])
            consumed = torch.from_numpy(np.frombuffer(consumed, np.int16).copy()).view(torch.bfloat16)
            exponent = int(scale_exp(consumed, None, "ref"))
            self.assertEqual(exponent, 120 - 127)
            np.testing.assert_array_equal(np.frombuffer(codes, np.uint8), rn.e4m3_vpack(
                consumed, torch.tensor(exponent, dtype=torch.int32)).numpy().reshape(-1))
            self.assertEqual(list(np.frombuffer(scale, np.uint8)), [exponent + 127] + [0] * 31)

            # Dot 1 with bias 0x3bc0: the declared Merlin reference, the emitted VADD, and contraction_nt truncate.
            _, (result,) = execute("biased", [bytes([0x10]) * 1024, bytes([0x38]) * 1024,
                                              np.full(32, 0x3F80, "<u2").tobytes(), np.full(32, 0x3BC0, "<u2").tobytes()])
            self.assertEqual(set(np.frombuffer(result, "<u2").tolist()), {0x3F80})
            witness = contraction_nt(torch.full((32, 32), 0x10, dtype=torch.uint8), torch.tensor(0, dtype=torch.int32),
                                     torch.full((32, 32), 0x38, dtype=torch.uint8),
                                     torch.zeros((32, 1), dtype=torch.int32), "mxu1",
                                     bias=torch.full((32,), 0x3BC0, dtype=torch.int16).view(torch.bfloat16),
                                     compile=False)
            self.assertEqual(set(witness.reshape(-1).tolist()), {0x3F80})
            from merlin.verification.reference import storage_dtype
            from merlin.verification.tile import evaluator

            def stored(value, word):
                dtype = np.dtype(storage_dtype(str(value.type.element_type))).newbyteorder("<")
                return np.full(value.type.get_shape(), word, f"<u{dtype.itemsize}").view(dtype)

            op, = [op for op in ir.parse((temporary / "biased.mlir").read_text()).walk() if "mapping" in op.attributes]
            env = {id(value): stored(value, word) for value, word in zip(op.operands, (0x10, 127, 0x38, 0, 0x3BC0))}
            reference, = evaluator([design])(op, env)
            self.assertEqual(set(reference.view("<u2").reshape(-1).tolist()), {0x3F80})

            self.assertEqual(compile("product", program(PRODUCT, True, 4)).returncode, 0)
            abi = json.loads((temporary / "product/abi.json").read_text())
            self.assertEqual([p["bytes"] for p in abi["outputs"]], [2048])

            void = compile("void", program(PRODUCT, True, 5, void=True))
            self.assertIn("canonical", void.stderr)
            self.assertFalse((temporary / "void").exists())
            unstamped = program(PRODUCT, True, 4).replace(design.sha256 + '"}', "0" * 64 + '"}')
            self.assertIn("pinned to the selected Atlas design", compile("unstamped", unstamped).stderr)
            probes = {"exchanged": program(PRODUCT, True, 5, order=(2, 1, 0, 3, 4)),
                      "reordered": program(QUANTIZE, False, 1, code, returns=(1, 0)),
                      "renamed": program(PRODUCT, True, 4, symbol="main")}
            refusals = {name: "canonical" in compile(name, text).stderr and not (temporary / name).exists()
                        for name, text in probes.items()}
            self.assertEqual(refusals, dict.fromkeys(probes, True))
            probes["void"] = program(PRODUCT, True, 5, void=True)
            native = {name: "canonical" in self.opt(text, "--allow-unregistered-dialect",
                                                    "--convert-merlin-input-to-atlas-tile", check=False).stderr
                      for name, text in probes.items()}
            self.assertEqual(native, dict.fromkeys(probes, True))
            refused = compile("readout", program(PRODUCT, True, 4), dict(cfg, atlas_authored_readout="bias"))
            self.assertIn("declares its own readout", refused.stderr)
            numerics = copy.deepcopy(design.numerics)
            numerics["reductions"][design.software["mappings"][PRODUCT]["reduction"]]["policy"]["scale"]["bias_add"] = \
                "binary32_nearest_even"
            rounding = dataclasses.replace(design, numerics=numerics)
            write_design(rounding, temporary / "rounding")
            undeclared = dict(cfg, designs={design.name: str(temporary / "rounding")})
            self.assertIn("unimplemented Atlas",
                          compile("undeclared", program(PRODUCT, True, 5, design=rounding), undeclared).stderr)

    @unittest.skipUnless(os.environ.get("MERLIN_OOT_DESIGN"), "set MERLIN_OOT_DESIGN to the selected Atlas spec")
    def test_connected_dispatch_runs_its_members_in_order_in_one_image(self):
        import ml_dtypes
        import numpy as np
        from merlin.compiler.frontend import ir
        from merlin.compiler.interface.materialize import connect, stamp
        from merlin.compiler.interface.tiles import SCALED, signature, tile_op
        from merlin.contracts import load_design, write_design
        from merlin.oot.grading.probe import _check_record
        from merlin.oot.repository.composition import resolve
        from merlin.oot.repository import hooks, manifest
        from merlin.verification.tile import evaluator
        from xdsl.dialects import builtin, func
        from xdsl.ir import Block, Region
        sys.path.insert(0, str(ROOT / "python"))
        from atlas_mlir_native.contracts import PRODUCT, QUANTIZE, RELU, contract_tables
        from atlas_mlir_native.reference_eval.device import penguin

        design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]).resolve())
        weights = signature(design, PRODUCT, scaled=True, operands=5)[0][2:]
        block = Block(arg_types=[*signature(design, QUANTIZE, scaled=False, operands=1)[0], *weights, *weights])
        value, members = block.args[0], []
        for layer in range(2):
            code = builtin.DictionaryAttr({"scale_code": builtin.IntegerAttr(120 + layer, 64)})
            members.append(tile_op(design, QUANTIZE, [value], configuration=code))
            members.append(tile_op(design, PRODUCT, [*members[-1].results, *block.args[1 + 3 * layer:4 + 3 * layer]],
                                   name=SCALED))
            members.append(tile_op(design, RELU, [members[-1].results[0]]))
            value = members[-1].results[0]
        block.add_ops((*members, func.ReturnOp(value)))
        module = builtin.ModuleOp([func.FuncOp("forward", (block.arg_types, [value.type]), Region(block))])
        dispatch = connect(module.body.block.first_op, members, {})
        stamp(module, "forward", {design.name: design.sha256})

        rng = np.random.default_rng(7)
        arguments = [rng.uniform(-2, 2, (32, 32)).astype(ml_dtypes.bfloat16)]
        for _ in range(2):
            codes = rng.integers(0, 2, (32, 32)) << 7 | rng.integers(5, 9, (32, 32)) << 3 | rng.integers(0, 8, (32, 32))
            arguments += [codes.astype(np.uint8).view(ml_dtypes.float8_e4m3fn),
                          rng.integers(-6, -3, (32, 1)).astype(np.int32),
                          rng.uniform(-1, 1, 32).astype(ml_dtypes.bfloat16)]
        body = dispatch.regions[0].blocks[0]
        env = {id(arg): array for arg, array in zip(body.args, arguments, strict=True)}
        evaluate = evaluator([design], contract_tables(design))
        for op in list(body.ops)[:-1]:
            env.update((id(result), array) for result, array in zip(op.results, evaluate(op, env), strict=True))
        expected = env[id(list(body.ops)[-1].operands[0])].view(np.uint16)

        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as scratch:
            temporary = Path(scratch)
            write_design(design, temporary / "design")
            cfg = hooks.context(hooks.load(ROOT, manifest.load(ROOT)), designs={design.name: str(temporary / "design")})
            (temporary / "chain.mlir").write_text(ir.print_generic(module))
            (temporary / "chain.json").write_text(json.dumps(cfg))
            run = subprocess.run([sys.executable, ROOT / "tools/compile.py", temporary / "chain.mlir",
                                  "--context", temporary / "chain.json", "--out", temporary / "chain"],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertFalse(_check_record(resolve(ROOT), temporary / "chain"))
            counts = json.loads((temporary / "chain/compile.json").read_text())["device_image"]["instruction_counts"]
            self.assertEqual([counts[name] for name in ("VFP8PACK", "VMATMUL_MXU1", "VRELU")], [2, 2, 2])
            abi = json.loads((temporary / "chain/abi.json").read_text())
            self.assertEqual([(p["member"], p["operand"]) for p in abi["inputs"]],
                             [(0, 0), (1, 2), (1, 3), (1, 4), (4, 2), (4, 3), (4, 4)])
            self.assertEqual([p["bytes"] for p in abi["inputs"] if p["operand"] == 4], [64, 64])
            self.assertEqual([p["bytes"] for p in abi["outputs"]], [2048])

            # Stage the operands as the deployment host does: scale words and the 32 bias words.
            staged = {}
            for port in abi["inputs"]:
                array = arguments[1 + 3 * (port["member"] // 3) + port["operand"] - 2] if port["member"] else arguments[0]
                if port["operand"] == 3:
                    array = ((120 + port["member"] // 3 + array.reshape(-1)) << 7).astype(np.uint16)
                staged[port["address"]] = np.ascontiguousarray(array).tobytes()
            base = abi["inputs"][0]["address"]
            memory = bytearray(abi["outputs"][0]["address"] - base)
            for address, data in staged.items():
                memory[address - base:address - base + len(data)] = data
            model, _ = penguin()

            def launch(memory):
                run = model.run_program((temporary / "chain/program.bin").read_bytes(), dram=[(base, bytes(memory))],
                                        dump_dram=[(abi["outputs"][0]["address"], 2048)], interlocked=True,
                                        binary=Path(model.penguin_identity()["binary"]), scratch=temporary)
                self.assertEqual(run.halt, "ecall")
                return np.frombuffer(run.dram[0], np.uint16)

            actual = launch(memory).reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32)
            self.assertTrue(np.array_equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
