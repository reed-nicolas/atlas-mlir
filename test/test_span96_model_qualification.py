"""span96 row-sum and partial-sum callbacks against penguin-perfmodel's rtl-math, without emitted execution.

The callbacks are Merlin reference evaluators (merlin.compiler.semantic.reference), so this module is listed in
test/merlin-frontend-api-tests.txt. The EXP, mask, reciprocal, and normalization comparisons need no Merlin and run by
default in test_span96_penguin.py, whose setup and comparison this class reuses.
"""
import unittest

import test_span96_penguin


class Span96PenguinQualification(test_span96_penguin.Span96PenguinArithmetic):
    test_exhaustive_exp_and_masks = None  # runs in test_span96_penguin.py
    test_all_denominators_and_normalization_cartesian = None  # runs in test_span96_penguin.py

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from atlas_mlir_native.bf16_domains import build_bf16_primitive_request
        from atlas_mlir_native.reference import evaluate_bf16_add_nonnegative, evaluate_bf16_row_sum_nonnegative
        from merlin.compiler.semantic.reference import TensorValue

        cls.request = staticmethod(build_bf16_primitive_request)
        cls.row_port = staticmethod(evaluate_bf16_row_sum_nonnegative)
        cls.add_port = staticmethod(evaluate_bf16_add_nonnegative)
        cls.value = TensorValue

    def check_callback(self, name, op, callback, inputs, expected):
        np = self.np
        node = self.request(op).nodes[-1]
        inputs = [np.asarray(x, dtype=np.uint16).reshape(-1) for x in inputs]
        expected = np.asarray(expected, dtype=np.uint16).reshape(-1)
        actual = []
        for start in range(0, len(expected), 1024):
            length = min(1024, len(expected) - start)
            operands = tuple(self.value(node.type, tuple(int(x) for x in
                             np.pad(values[start:start + length], (0, 1024 - length)))) for values in inputs)
            actual.extend(callback(node, operands).elements[:length])
        self.compare(name, expected, actual)

    def test_directed_row_sum_subnormals(self):
        np = self.np
        rows = [np.full(32, x, np.uint16) for x in self.exps]
        for subnormal in range(1, 128):
            for position in range(32):
                row = np.full(32, subnormal, np.uint16)
                row[position] = 0x3f80
                rows.append(row)
            row = np.zeros(32, np.uint16)
            row[0] = subnormal
            rows.append(row)
        rows.extend(np.random.default_rng(7319).choice(self.exps, (1024, 32)))
        rows = np.asarray(rows, np.uint16)
        expected = np.repeat(np.asarray(self.rtl.row_sum(rows), np.uint16), 32, axis=-1)
        self.check_callback("row_sum_subnormal_trees", "row_sum_bf16_nonnegative", self.row_port, [rows], expected)

    def test_directed_add_partial_sums(self):
        np = self.np
        lhs = np.tile(np.arange(0x4481, dtype=np.uint16), 5)
        rhs = np.repeat(np.array([0, 1, 128, 0x3f80, 0x4200], np.uint16), 0x4481)
        rng = np.random.default_rng(7319)
        lhs = np.concatenate((lhs, rng.integers(0, 0x4481, 8192, dtype=np.uint16)))
        rhs = np.concatenate((rhs, rng.integers(0, 0x4481, 8192, dtype=np.uint16)))
        self.check_callback("add_partial_sums", "add_bf16_nonnegative", self.add_port,
                            [lhs, rhs], self.rtl.binary("add", lhs, rhs))


if __name__ == "__main__":
    unittest.main()
