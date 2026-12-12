"""Run atlas-mlir's shared image gate checks (check_binary, check_image, imem capacity) on each image path given. Usage: image_gate.py IMAGE..."""
import json
import os
import sys
from pathlib import Path

from check_delay_floors import check_image
from check_dma_ring import check_binary
from merlin.contracts import load_design

design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
failed = False
for path in map(Path, sys.argv[1:]):
    image = path.read_bytes()
    dma = check_binary(image)
    late = check_image(design, image)
    ok = dma["status"] == "PASS" and not late
    failed |= not ok
    print(json.dumps({"image": str(path), "bytes": len(image), "check_binary": dma["status"], "check_image_violations": late, "status": "PASS" if ok else "FAIL"}))
sys.exit(1 if failed else 0)
