import dataclasses
import json
import os
import tempfile
import unittest
from pathlib import Path


def source_request():
    from atlas_mlir_native.binding import BF16_CUBE_ATTRS
    from test_vpu_tanh_reference_legacy import source_request as tanh_request

    source = tanh_request()
    arg, output = source.nodes
    return dataclasses.replace(source, nodes=(
        dataclasses.replace(arg, attrs=(BF16_CUBE_ATTRS[0],)),
        dataclasses.replace(output, op="cube_bf16", attrs=BF16_CUBE_ATTRS),
    ))


class CubeReferenceTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("MERLIN_NATIVE_ROOT") and os.environ.get("ATLAS_OOT_BIN_DIR"),
                         "select Merlin and Atlas tools")
    def test_native_rule_emits_cube_and_refuses_a_changed_policy(self):
        from atlas_mlir_native.binding import AtlasNativeBinding
        from test_looped_mnk import ROOT, build_snapshot

        from merlin.compiler.semantic.search.exploration import SearchLimits
        from merlin.compiler.semantic.target_binding import NativeCompilationError, verify_native_publication

        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as directory:
            root = Path(directory)
            snapshot = build_snapshot(root)
            source = source_request()
            compiled = root / "compiled"
            manifest = AtlasNativeBinding.compile(
                snapshot, source, fixed_inputs={"x": 3}, fixed_outputs=(35,),
                target_source=ROOT, destination=compiled, limits=SearchLimits(),
            )
            verify_native_publication(compiled, manifest, engine="merlin_native",
                                      request_digest=source.digest(), target_identity=source.target_identity)
            program = json.loads((compiled / "physical-program.json").read_text())
            self.assertEqual([row["fields"]["kind"] for row in program["instructions"]
                              if row["operation"] == "atlas.vpu_unary"], ["cube"])
            changed = dataclasses.replace(source.nodes[-1], attrs=())
            with self.assertRaises(NativeCompilationError):
                AtlasNativeBinding.compile(
                    snapshot, dataclasses.replace(source, nodes=(source.nodes[0], changed)),
                    fixed_inputs={"x": 3}, fixed_outputs=(35,), target_source=ROOT,
                    destination=root / "invalid", limits=SearchLimits(),
                )
