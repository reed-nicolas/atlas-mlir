import unittest

from test_virtual_lowering import run
from test_virtual_mxu_extended import VirtualMXUTools
from test_virtual_mxu_lowering import instructions


class VirtualMXUExtendedTest(VirtualMXUTools, unittest.TestCase):
    def test_unrolled_prefetch_keeps_ordered_cfg_boundaries_and_verified_machine(self) -> None:
        from atlas_mlir_native.looped_tiling import _virtual, prepare_plan
        from test_looped_mnk import source_request

        # Eighteen K tiles exercise the unrolled body and its one-tile tail.
        plan = prepare_plan(source_request(33, 65, 545))
        for factor in (4, 8):
            virtual = _virtual(plan, (0x90000000, 0x90010000), 0x90020000,
                               k_unroll=factor)
            body = virtual.split("  ^ku_body(", 1)[1].split("  ^ku_tail(", 1)[0]
            first_compute = body.index('"atlas.virtual_mxu_load_weight"')
            self.assertEqual(body[:first_compute].count('"atlas.virtual_dma_load_fp8"'), 8)
            pipelines = ("--atlas-compile-unscheduled", "--atlas-compile") if factor == 4 else ("--atlas-compile-unscheduled",)
            for pipeline in pipelines:
                with self.subTest(factor=factor, pipeline=pipeline):
                    lowered = run("atlas-opt", virtual, pipeline)
                    self.assertEqual(lowered.returncode, 0, lowered.stderr)
                    for option in ("--verify-atlas-machine-stream", "--verify-atlas-generated-schedule",
                                   "--verify-atlas-timing"):
                        checked = run("atlas-opt", lowered.stdout, option)
                        self.assertEqual(checked.returncode, 0, checked.stderr)
                    entries = instructions(lowered.stdout)
                    # A final readout for the first step, repeated body, and
                    # tail remains. Only intra-block raw copies disappear.
                    self.assertEqual(sum(row["operation"] == "atlas.mxu_pop" for row in entries), 3)
                    self.assertEqual(sum(row["operation"] == "atlas.mxu_push" and
                                         row["fields"]["kind"] == "acc_bf16" for row in entries), 2)
