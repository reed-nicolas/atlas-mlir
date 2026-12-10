"""Check the source-to-Penguin path for the unfused mixed-region example."""

import json
from pathlib import Path
import subprocess
import sys


def test_fp8_mlps_mixed_regions(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    script = repo / "examples/merlin_models/fp8_mlps/run.py"
    out = tmp_path / "mixed"
    subprocess.run([sys.executable, script, out], check=True, timeout=300)

    graph = json.loads((out / "regions.json").read_text())
    regions = graph["regions"]
    assert [region["target"] for region in regions] == ["host", "device"] * 4 + ["host"]
    assert all(region["op_names"] == ["merlin_iface.tile"] for region in regions[1::2])
    floor, = [region for region in regions if "math.floor" in region["op_names"]]
    assert floor is regions[4]
    assert set(regions[3]["outputs"]) & set(floor["inputs"])
    assert set(floor["outputs"]) & set(regions[5]["inputs"])
    for region in regions[0:8:2]:
        assert "tensor.extract" in region["op_names"]
        assert "arith.bitcast" in region["op_names"]
        assert "atlas.quantize_act" not in region["op_names"]
        assert (out / region["directory"] / "host.llvm.mlir").is_file()

    receipt = json.loads((out / "verification.json").read_text())
    assert receipt["result"] == "EXACT"
    assert [case["bf16_words"] for case in receipt["cases"]] == [1024, 1024]
    assert len({case["output_sha256"] for case in receipt["cases"]}) == 2
