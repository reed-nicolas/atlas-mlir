import os
import tempfile
import unittest
from pathlib import Path

from test_softmax_primitives import build_cases, panels, request_for


@unittest.skipUnless(
    os.environ.get("MERLIN_NATIVE_ROOT") and os.environ.get("ATLAS_OOT_BIN_DIR"),
    "select Merlin and Atlas tools",
)
class SoftmaxPrimitivesTest(unittest.TestCase):
    def test_native_compilation_and_independent_lane_references(self):
        from atlas_mlir_native.reference import (
            evaluate_bf16_binary_rne,
            evaluate_bf16_max,
            evaluate_bf16_recip,
        )

        from merlin.compiler.semantic.reference import TensorValue, evaluate_graph

        callbacks = {
            ("max_bf16", "raw-bit-pattern"): evaluate_bf16_max,
            ("recip_bf16_wide", "raw-bit-pattern"): evaluate_bf16_recip,
            **{(op, "raw-bit-pattern"): evaluate_bf16_binary_rne for op in ("add_bf16_rne", "sub_bf16_rne")},
        }
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as directory:
            build_cases(Path(directory))
        for name, operation, inputs, expected in panels():
            with self.subTest(name=name):
                request = request_for(operation)
                (result,) = evaluate_graph(
                    request,
                    {node.id: TensorValue(node.type, tuple(codes)) for node, codes in zip(request.nodes, inputs)},
                    primitives=callbacks,
                )
                self.assertEqual(result.elements, tuple(expected))
