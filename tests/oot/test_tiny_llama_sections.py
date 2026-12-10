"""Checkpoint integration for the fixed-shape TinyLlama attention example."""

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_attention_prefill(tmp_path):
    required = ("TINYLLAMA_CONFIG", "TINYLLAMA_EXPORT", "MERLIN_OOT_DESIGN", "ATLAS_PENGUIN_ROOT")
    if missing := [name for name in required if not os.environ.get(name)]:
        pytest.skip("attention integration requires " + ", ".join(missing))

    root = Path(__file__).resolve().parents[2]
    script = root / "examples/merlin_models/tiny_llama/sections.py"
    out = tmp_path / "attention"
    subprocess.run([sys.executable, script, "--config", os.environ["TINYLLAMA_CONFIG"],
                    "--export", os.environ["TINYLLAMA_EXPORT"], "--spec", os.environ["MERLIN_OOT_DESIGN"],
                    "--out", out], check=True, timeout=1500)

    graph = json.loads((out / "regions.json").read_text())
    regions = graph["regions"]
    assert [region["index"] for region in regions] == list(range(len(regions)))
    assert [region["target"] for region in regions][0] == "host"
    device = [r for r in regions if r["target"] == "device"]
    assert Counter(op["operator"] for r in device for op in r["operations"]) == {
        "atlas.qlinear": 4, "atlas.qk_matmul": 1, "atlas.pv_matmul": 1, "aten.add.Tensor": 2,
    }
    assert {site for r in device for op in r["operations"] if op["operator"] == "aten.add.Tensor"
            for site in op["sites"]} == {"add", "add_1"}
    assert {target: len({site for r in regions if r["target"] == target
                         for op in r["operations"] for site in op["sites"]})
            for target in ("device", "host")} == {"device": 8, "host": 42}
    host_ops = Counter(op["operator"] for r in regions if r["target"] == "host" for op in r["operations"])
    assert host_ops["atlas.quantize_act"] == 8
    assert set(device[-1]["outputs"]) == set(graph["returns"])
    exact = json.loads((out / "exact.json").read_text())
    assert exact["result"] == "EXACT"
    assert len(exact["cases"]) == 2
    expected_launches = sum(region["launches"] for region in device)
    assert expected_launches == 242
    assert [case["result"] for case in exact["cases"]] == ["EXACT"] * 2
    assert [case["launch_count"] for case in exact["cases"]] == [expected_launches] * 2
    hashes = [case["outputs"][0]["sha256"] for case in exact["cases"]]
    assert len(set(hashes)) == 2
    mutation = exact["mutation"]
    assert mutation["input_change"]["before"] ^ mutation["input_change"]["after"] == 0x80
    assert mutation["launch_count"] == expected_launches
    assert mutation["result"] == "MISMATCH"
    assert mutation["first_mismatch"] is not None
