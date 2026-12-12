"""Write an atlas-torchao bundle of two FP8 MLPs with a host-only prefix sum (cumsum) in the middle, in BF16, to OUT_DIR."""
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch import nn

from atlas_mlir.torchao import activate


class MLPScanMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 32, bias=True)
        self.fc2 = nn.Linear(32, 32, bias=True)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        h = torch.cumsum(h, dim=-1)
        return torch.relu(self.fc2(h))


def build():
    return MLPScanMLP().to(torch.bfloat16)


def main(root):
    activate()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    cases = [(torch.randn(32, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)),)
             for seed in (41, 42)]
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    result = export_module(build, cases, cases, algo="atlas_v1_awq_tile_static", out_dir=root)
    fresh = json.loads((root / "fx/fresh_process_verification.json").read_text())
    fx_manifest = json.loads((root / "fx/fx_manifest.json").read_text())
    checks = {
        "bundle verification": result["ok"],
        "fresh-process capture": fresh["status"] == "passed" and fresh["cases"] == len(cases),
        "FP8 codes and scales preserved": fresh["code_scale_bytes_preserved"] and fresh["all_outputs_byte_identical"],
        "capture names this export": fx_manifest["provenance"]["export_manifest_sha256"]
        == hashlib.sha256((root / "export/manifest.json").read_bytes()).hexdigest(),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit("export_example2: failed " + ", ".join(failed))
    make_bundle_manifest(root)
    print(f"export_example2: wrote {root}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
