import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from test_looped_mnk import ROOT


class RuntimePackagingTest(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("MERLIN_NATIVE_ROOT") and os.environ.get("ATLAS_OOT_BIN_DIR"),
        "select Merlin and Atlas tools",
    )
    def test_application_regions_share_the_complete_runtime_header_bundle(self):
        from atlas_mlir_native.application import AtlasApplicationAdapter
        from test_application_c_package import ApplicationLayoutPolicyTest
        from test_looped_mnk import build_snapshot
        from merlin.compiler.semantic.model import KernelRequest, SemanticNode, TensorType, pointwise_identity_maps
        from merlin.compiler.semantic.search.exploration import SearchLimits
        from atlas_test_fixtures.batched_c import source_graph

        policy = ApplicationLayoutPolicyTest().policy()
        adapter = AtlasApplicationAdapter(policy, original_source_sha256=policy["source_sha256"])
        contraction = replace(source_graph(()), target_identity=policy["target_identity"])
        tensor = TensorType((2, 4), "f32", "raw-bit-pattern")
        pointwise = KernelRequest(
            (SemanticNode("a", "input", (), tensor, effect="input"),
             SemanticNode("b", "input", (), tensor, effect="input"),
             SemanticNode("y", "f32_add", ("a", "b"), tensor,
                          (("numeric_semantics", "ieee754-f32-add-rne-v1"),),
                          index_maps=pointwise_identity_maps(2, 2))),
            ("y",), ("external",), (("a", "external"), ("b", "external")),
            policy["target_identity"], "diagnostic",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = build_snapshot(root)
            segments = root / "segments"
            segments.mkdir()
            exports = []
            for name, request in (("contract", contraction), ("add", pointwise)):
                (selected,) = adapter.plan(request).selected
                compiled = adapter.compile_region(snapshot, request, selected, name, segments, ROOT, SearchLimits())
                self.assertEqual(compiled, adapter.export_region(request, selected, name, segments, ROOT))
                runtime_files = {path for path in compiled.files if path.startswith("runtime/")}
                self.assertEqual(set(compiled.shared_files), runtime_files)
                self.assertIn("runtime/atlas_host_layout.h", compiled.shared_files)
                exports.append(compiled)
            for path in exports[0].shared_files:
                self.assertEqual(exports[0].files[path], exports[1].files[path])
                self.assertEqual(exports[0].files[path], (ROOT / path).read_bytes())
