"""Source-attributed cap448 MXU1 BF16 continuation and native byte checks."""
from hashlib import sha256
import json
from pathlib import Path
import random
import struct
import tempfile
import unittest

from merlin.contracts import isa

from atlas_mlir.deploy_authored import deployment_design
from atlas_mlir.toolchain import bin_dir
from atlas_mlir_native.device_image import checked_image
from atlas_mlir_native.layout import pack_bf16_pair_halves, unpack_bf16_pair_halves
from atlas_mlir_native.mxu1_lane import mxu1_cap448_lane
from atlas_mlir_native.tile_abi import MAPPING, TileABI
from penguin_model import run_at


class MXU1Cap448ScalarTest(unittest.TestCase):
    def test_cap448_zero_ties_seed_and_old_domain(self):
        zero = (0,) * 32
        self.assertEqual(mxu1_cap448_lane(zero, zero), 0)
        # A sum that cancels below eight bits is normalized to the exact sum.
        self.assertEqual(mxu1_cap448_lane((0x7e, 0xfe, 0x08) + zero[3:],
                                         (0x7e, 0x7e, 0x30) + zero[3:]), 0x3c00)
        self.assertEqual(mxu1_cap448_lane((0x7e,)*32, (0x38,)*32), 0x4660)  # 14336
        self.assertEqual(mxu1_cap448_lane(zero, zero, 0x3f81), 0x3f81)
        a = (0x18,) + zero[1:]
        self.assertEqual(mxu1_cap448_lane(a, a, 0x3f80), 0x3f80)
        self.assertEqual(mxu1_cap448_lane(a, a, 0x3f81), 0x3f82)
        for bad in (1, 0x80, 0x7f, 0xff):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mxu1_cap448_lane((bad,) + zero[1:], zero)
        for seed in (0x8000, 1, 0x7f80, 0x7fc0):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                mxu1_cap448_lane(zero, zero, seed)


class MXU1Cap448NativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = deployment_design(None)
        cls.geometry = TileABI.selected(cls.design, bin_dir())

    def test_seeded_scalar_against_penguin(self):
        from atlas_mlir_native.model_executor import _compile

        rng = random.Random(831)
        palette = [0] + [sign | exponent << 3 | mantissa for sign in (0, 128)
                         for exponent in range(1, 16) for mantissa in range(7 if exponent == 15 else 8)]
        cases = []
        for _ in range(200):
            a, w = ([rng.choice(palette) for _ in range(32)] for _ in range(2))
            seed = rng.choice([0, 0x3f80, 0xbf80, 0x7f7f, 0xff7f, 0x0080, 0x8080,
                               rng.randrange(1, 255) << 7 | rng.randrange(128)])
            cases.append((a, w, seed))
        cases.append(([0x7e, 0xfe, 0x08]+[0]*29, [0x7e, 0x7e, 0x30]+[0]*29, 0))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _compile(self.design, self.geometry, 1, True, root)
            compiled = root / "compiled"
            abi = json.loads((compiled / "abi.json").read_text())
            base = self.geometry.input_base
            for start in range(0, len(cases), 32):
                batch = cases[start:start + 32]
                memory = bytearray(37 * 2048)
                for index, (a, w, seed) in enumerate(batch):
                    for row, vector in zip(abi["inputs"][:2], (a, w), strict=True):
                        at = row["address"] - base + 32 * index
                        memory[at:at+32] = bytes(vector)
                    at = abi["inputs"][2]["address"] - base
                    offset = (index // 16) * 1024 + (index * 16 + index % 16) * 2
                    struct.pack_into("<H", memory, at + offset, seed)
                run, actual = run_at((compiled / "program.bin").read_bytes(), base, memory, interlocked=True)
                self.assertTrue(run.halted and run.halt == "ecall", run.error)
                at = abi["outputs"][0]["address"] - base
                output = struct.unpack("<1024H", unpack_bf16_pair_halves(actual[at:at+2048]))
                for index, (a, w, seed) in enumerate(batch):
                    self.assertEqual(mxu1_cap448_lane(tuple(a), tuple(w), seed), output[index*33], start+index)

    def test_native_k64_and_bf16_seed(self):
        from atlas_mlir_native.model_executor import _compile

        for seeded in (False, True):
            with self.subTest(seeded=seeded), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                _compile(self.design, self.geometry, 2, seeded, root)
                compiled = root / "compiled"
                receipt = json.loads((compiled / "compile.json").read_text())
                self.assertEqual(receipt["mapping"], MAPPING)
                self.assertEqual(receipt["design_sha256"], self.design.sha256)
                machine = (compiled / "machine.mlir").read_text()
                self.assertIn('atlas.timing_state = "timed"', machine)
                self.assertNotIn('atlas.dram_contract', machine)
                abi = json.loads((compiled / "abi.json").read_text())
                image = (compiled / "program.bin").read_bytes()
                self.assertEqual(sha256(image).hexdigest(), receipt["device_image"]["sha256"])
                words = [f"{word:08x}" for word, in struct.iter_unpack("<I", image)]
                products = {"VMATMUL_MXU1": int(not seeded), "VMATMUL_ACC_MXU1": 1 + int(seeded)}
                checked_image(self.design, words, products, mapping=MAPPING)
                modes = self.design.isa["instructions"]
                for index in reversed(range(len(words))):
                    name, fields = isa.decode(modes, int(words[index], 16))
                    if name == "VMATMUL_ACC_MXU1":
                        words[index] = format(isa.encode(modes, "VMATMUL_MXU1", fields), "08x")
                        break
                with self.assertRaisesRegex(ValueError, "wrong accumulator source"):
                    checked_image(self.design, words, products, mapping=MAPPING)

                rng = random.Random(1927)
                palette = (0, 0x08, 0x18, 0x38, 0x40, 0x70, 0x78, 0x7e,
                           0x88, 0xb8, 0xc0, 0xf0, 0xf8, 0xfe)
                operands = [bytes(rng.choice(palette) for _ in range(1024)) for _ in range(4)]
                output = [0x4901 if seeded else 0] * 1024
                if seeded:
                    operands.append(pack_bf16_pair_halves(struct.pack("<1024H", *output)))
                base = self.geometry.input_base
                initial = bytearray((i*17+43) % 256 for i in range(37*2048))
                for row, raw in zip(abi["inputs"], operands, strict=True):
                    at = row["address"] - base
                    self.assertEqual(len(raw), row["bytes"])
                    initial[at:at+len(raw)] = raw
                for lhs, rhs in (operands[:2], operands[2:4]):
                    output = [mxu1_cap448_lane(lhs[r*32:r*32+32], rhs[c*32:c*32+32], output[r*32+c])
                              for r in range(32) for c in range(32)]
                expected = initial.copy()
                at = abi["outputs"][0]["address"] - base
                expected[at:at+2048] = pack_bf16_pair_halves(struct.pack("<1024H", *output))
                run, actual = run_at(image, base, initial, interlocked=True)
                self.assertTrue(run.halted and run.halt == "ecall", run.error)
                self.assertEqual(actual, bytes(expected))


if __name__ == "__main__":
    unittest.main()
