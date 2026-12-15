"""Independent integer RNE oracle versus the selected primitive expression DAG."""

from dataclasses import replace
import ctypes as ct
import struct
from pathlib import Path
import random
import tempfile
import unittest

from atlas_mlir_native.binding import TARGET_IDENTITY
from atlas_mlir_native.qualified_rne_add import input_spec, prepare_plan, prepare_source
from merlin.compiler.semantic.model import KernelRequest, SemanticNode, TensorType, pointwise_identity_maps
from atlas_mlir_native import exact_float_device as device
from penguin_model import run_at

ROOT = Path(__file__).resolve().parents[1]


def source_request(dtype="bf16", shape=(32, 32), *, repeated=False):
    tensor = TensorType(shape, dtype, "raw-bit-pattern")
    inputs = (SemanticNode("a", "input", (), tensor, effect="input"),)
    if not repeated:
        inputs += (SemanticNode("b", "input", (), tensor, effect="input"),)
    result = SemanticNode("sum", dtype + "_add", ("a", "a" if repeated else "b"), tensor,
                          (("numeric_semantics", f"ieee754-{dtype}-add-rne-v1"),),
                          index_maps=pointwise_identity_maps(len(shape), 2))
    return KernelRequest((*inputs, result), (result.id,), ("external",),
                         tuple((node.id, "external") for node in inputs), TARGET_IDENTITY, "diagnostic")


def integer_rne_add(left, right):
    """Exact integer-aligned BF16 sum, then one independent ties-even rounding."""
    def component(code):
        magnitude = code & 0x7FFF
        return ((128 + (magnitude & 127)) * (-1 if code & 0x8000 else 1),
                (magnitude >> 7) - 134) if magnitude else (0, -133)

    a, ae = component(left)
    b, be = component(right)
    exponent = min(ae, be)
    total = (a << (ae - exponent)) + (b << (be - exponent))
    if not total:
        return 0x8000 if left == right == 0x8000 else 0
    sign = 0x8000 if total < 0 else 0
    magnitude = abs(total)
    shift = magnitude.bit_length() - 8
    if shift > 0:
        significand, remainder = divmod(magnitude, 1 << shift)
        half = 1 << (shift - 1)
        significand += remainder > half or remainder == half and bool(significand & 1)
    else:
        significand = magnitude << -shift
    if significand == 256:
        significand = 128
        shift += 1
    return sign | ((exponent + shift + 134) << 7) | (significand - 128)


def evaluate_body(body, pairs):
    assert body == prepare_plan(prepare_source(source_request()).request).body_request()
    plan = device.prepare_plan(source_request())
    initial = bytearray([0xa5]) * (plan.workspace_bytes + 64)
    for index, address in enumerate(plan.input_addresses):
        words = [pair[index] for pair in pairs] + [0] * (1024 - len(pairs))
        struct.pack_into("<1024H", initial, address - plan.io_memory_base, *words)
    run, actual = run_at(RneAddTest.binary, plan.io_memory_base, initial, interlocked=True, max_cycles=100_000_000)
    assert run.halted and run.halt == "ecall", (run.stop, run.halt, run.error)
    offset = plan.output_address - plan.io_memory_base
    assert actual[:offset] == initial[:offset] and actual[-64:] == initial[-64:]
    assert actual[plan.status_address - plan.io_memory_base:plan.workspace_bytes] == bytes(32)
    return struct.unpack_from("<1024H", actual, offset)[:len(pairs)]


class RneAddTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.compiled = cls.root / "compiled"
        cls.manifest = device.compile_source(None, source_request(), target_source=ROOT,
                                             destination=cls.compiled, limits=None)
        cls.binary = (cls.compiled / "program.bin").read_bytes()
        cls.package = device.prepare_c_package(source_request(), cls.compiled, "packed", target_source=ROOT)

    def test_source_precision_is_explicit_and_domain_is_bounded(self):
        import numpy as np

        for dtype in ("f32", "bf16"):
            precision = prepare_source(source_request(dtype, (3, 7)))
            self.assertEqual(precision.record()["arithmetic"], "ieee754-bf16-add-rne-v1")
            self.assertEqual(prepare_plan(precision.request).tile_shape, (32, 32))
            self.assertTrue(precision.record()["qualification"].startswith(
                "conditional_source_equivalence" if dtype == "bf16" else "diagnostic_precision_change"))
        input_spec().encode(np.array([0, -0.0, 2.0**-32, -(2.0**32)], dtype=np.float32))
        for value in (2.0**-33, 2.0**33, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                input_spec().encode(np.array([value], dtype=np.float32))
        source = source_request()
        for node in (replace(source.nodes[-1], op="bf16_sub"),
                     replace(source.nodes[-1], attrs=(("numeric_semantics", "chop"),))):
            with self.assertRaises(ValueError):
                prepare_source(replace(source, nodes=(*source.nodes[:-1], node)))
        repeated = prepare_source(source_request(repeated=True))
        self.assertEqual(len(repeated.operand_specs), 1)
        self.assertEqual(len([node for node in prepare_plan(repeated.request).body_request().nodes
                              if node.effect == "input"]), 1)

    def test_body_uses_only_existing_provider_admitted_primitives(self):
        from atlas_mlir_native.binding import _bf16_tile_request

        body = prepare_plan(prepare_source(source_request()).request).body_request()
        self.assertTrue(_bf16_tile_request(body))
        self.assertNotIn("rne_add_bf16", {node.op for node in body.nodes})
        self.assertEqual({node.op for node in body.nodes if node.effect == "pure"},
                         {"add_bf16_rne", "sub_bf16_rne", "mul_bf16_zero", "max_bf16",
                          "recip_bf16_bounded", "tanh_bf16"})

    def test_pointwise_requires_explicit_add_policy_and_preserves_streaming(self):
        from atlas_mlir_native.pointwise import (
            is_pointwise_request, prepare_execution_plan, prepare_source as pointwise_source,
        )
        from atlas_mlir_native.qualified_rne_add import RNE_ADD_POLICY

        for dtype in ("f32", "bf16"):
            source = source_request(dtype, (128, 2048))
            precision = pointwise_source(source, rne_add_policy=RNE_ADD_POLICY)
            self.assertTrue(is_pointwise_request(precision.request))
            full, device, streaming = prepare_execution_plan(precision.request)
            self.assertIsNotNone(streaming)
            self.assertEqual(full.body_request().digest(), device.body_request().digest())
            with self.assertRaisesRegex(ValueError, "RNE add precision policy"):
                pointwise_source(source, rne_add_policy="chop")
        self.assertEqual(pointwise_source(source_request("f32")).request.nodes[-1].op,
                         "add_bf16_rne")

    def test_edge_cases_ties_cancellation_and_signed_zero(self):
        pairs = [(a, b) for a in (0, 0x8000) for b in (0, 0x8000)]
        for exponent in (-32, -1, 0, 1, 31):
            base = (exponent + 127) << 7
            half_ulp = (exponent - 8 + 127) << 7
            for fraction in (0, 1, 2, 63, 64, 126, 127):
                code = base | fraction
                pairs += [(code, half_ulp), (code, half_ulp - 1), (code, half_ulp + 1),
                          (code | 0x8000, half_ulp | 0x8000),
                          (code, code | 0x8000), (code, (code - 1) | 0x8000),
                          (code | 0x8000, code - 1), (code, 0), (0x8000, code)]
        # Tiny tie operands below the stated input floor are excluded.
        pairs = [(a, b) for a, b in pairs if all(
            not code & 0x7FFF or 0x2F80 <= code & 0x7FFF <= 0x4F80 for code in (a, b))]
        body = prepare_plan(prepare_source(source_request()).request).body_request()
        actual = evaluate_body(body, pairs)
        self.assertEqual(actual, tuple(integer_rne_add(a, b) for a, b in pairs))
        self.assertEqual(actual[:4], (0, 0, 0, 0x8000))

    def test_random_bounded_pairs_and_exponent_gap_extremes(self):
        rng = random.Random(812749)
        codes = [0, 0x8000, *(sign | code for sign in (0, 0x8000)
                            for code in range(0x2F80, 0x4F81))]
        pairs = [(rng.choice(codes), rng.choice(codes)) for _ in range(4096)]
        pairs += [(a, b) for a in (0x2F80, 0x2FFF, 0x4F00, 0x4F80, 0xAF80, 0xCFFF, 0xCF80)
                  for b in (0x2F80, 0x2FFF, 0x4F00, 0x4F80, 0xAF80, 0xCFFF, 0xCF80)]
        body = prepare_plan(prepare_source(source_request()).request).body_request()
        for offset in range(0, len(pairs), 1024):
            chunk = pairs[offset:offset + 1024]
            with self.subTest(offset=offset):
                actual = evaluate_body(body, chunk)
                for i, ((a, b), code) in enumerate(zip(chunk, actual, strict=True)):
                    self.assertEqual(code, integer_rne_add(a, b), (offset + i, hex(a), hex(b), hex(code)))

    def test_every_significand_at_and_around_midpoint(self):
        pairs = []
        for exponent in (-24, -1, 0, 24, 31):
            for fraction in range(128):
                code = ((exponent + 127) << 7) | fraction
                half = (exponent - 8 + 127) << 7
                for delta in (-1, 0, 1):
                    smaller = half + delta
                    if smaller < 0x2F80:
                        continue
                    for left_sign in (0, 0x8000):
                        for right_sign in (0, 0x8000):
                            pairs.append((code | left_sign, smaller | right_sign))
        body = prepare_plan(prepare_source(source_request()).request).body_request()
        for offset in range(0, len(pairs), 1024):
            chunk = pairs[offset:offset + 1024]
            actual = evaluate_body(body, chunk)
            for (a, b), code in zip(chunk, actual, strict=True):
                self.assertEqual(code, integer_rne_add(a, b), (hex(a), hex(b), hex(code)))

    def test_opposite_sign_residual_above_half_must_not_become_an_even_tie(self):
        # Real prefill residual pairs: the exact positive residual has nine
        # significand bits and chopping it incorrectly manufactured a tie.
        pairs = []
        for a, b in ((0xB8FF, 0x3D09), (0x387F, 0xBCC9)):
            pairs.extend(((a, b), (b, a), (a ^ 0x8000, b ^ 0x8000), (b ^ 0x8000, a ^ 0x8000)))
        body = prepare_plan(prepare_source(source_request()).request).body_request()
        actual = evaluate_body(body, pairs)
        for (a, b), observed in zip(pairs, actual, strict=True):
            self.assertEqual(observed, integer_rne_add(a, b), (hex(a), hex(b), hex(observed)))

    def test_native_compilation_and_source_c_package(self):
        self.assertEqual(self.manifest["engine"], "merlin_native")
        precision = prepare_source(source_request())
        pure = [node for node in prepare_plan(precision.request).body_request().nodes if node.effect == "pure"]
        virtual = (self.compiled / "atlas-virtual.mlir").read_text()
        self.assertEqual(virtual.count('"atlas.virtual_vpu_binary"') + virtual.count('"atlas.virtual_vpu_unary"'), len(pure))
        self.assertEqual(self.package.description["input_node_ids"], ["a", "b"])
        self.assertEqual(precision.record()["output_conversion"], "bf16-bit-preserving")

    def test_penguin_through_generated_bf16_source_c(self):
        from test_float_input_layout import compile_float_dispatch

        rng = random.Random(62184)
        codes = [0, 0x8000, *(sign | code for sign in (0, 0x8000) for code in range(0x2F80, 0x4F81))]
        pairs = [(a, b) for a in (0, 0x8000) for b in (0, 0x8000)]
        pairs += [(0x3F80, 0x3B80), (0x3F81, 0x3B80), (0xBF81, 0xBB80), (0x3F80, 0xBF80)]
        pairs += [(rng.choice(codes), rng.choice(codes)) for _ in range(1024 - len(pairs))]
        plan = device.prepare_plan(source_request())
        inputs = [struct.pack("<1024H", *(pair[i] for pair in pairs)) for i in (0, 1)]
        wanted = struct.pack("<1024H", *(integer_rne_add(a, b) for a, b in pairs))
        initial = bytearray([0xa5]) * 262144
        for base, raw in zip(plan.input_addresses, inputs, strict=True):
            at = base - plan.io_memory_base
            initial[at:at + len(raw)] = raw
        expected = initial.copy()
        expected[plan.output_address - plan.io_memory_base:plan.workspace_bytes] = wanted + bytes(32)
        library, callback = compile_float_dispatch(self.root, self.package, len(initial))
        calls, errors = [], []

        @callback
        def run(image, words, memory, size):
            try:
                self.assertEqual(ct.string_at(image, words * 4), self.binary)
                self.assertEqual(ct.string_at(memory, size), bytes(initial))
                result, actual = run_at(self.binary, plan.io_memory_base, initial,
                                        interlocked=True, max_cycles=100_000_000)
                self.assertTrue(result.halted and result.halt == "ecall", result.error)
                self.assertEqual(actual, bytes(expected))
                ct.memmove(memory, actual, size)
                calls.append(result.instructions)
            except Exception as error:
                errors.append(error)

        values = [ct.create_string_buffer(raw) for raw in inputs]
        args = (ct.c_void_p * 2)(*(ct.addressof(buf) for buf in values))
        guard = bytes([0xa7]) * 16
        output = ct.create_string_buffer(guard + bytes(2048) + guard)
        status = library.invoke(args, ct.byref(output, 16), run)
        if errors:
            raise errors[0]
        self.assertEqual(status, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(output.raw[:-1], guard + wanted + guard)
        self.assertEqual([buf.raw[:-1] for buf in values], inputs)


if __name__ == "__main__":
    unittest.main()
