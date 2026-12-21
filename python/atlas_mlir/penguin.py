"""Build and verify the pinned Penguin runner in its clean checkout."""

from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
import tempfile

REVISION = "6184baa9c659e76b5cc6c053dfd2dac0b04f77b9"
BUILD = ["cargo", "build", "--locked", "--release", "--features", "rtl-numerics", "--target-dir", "target"]
RUNNER = Path("target/release/npu-model-rs")


def _check_source(root):
    git = ["git", "-C", str(root)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION or subprocess.check_output([*git, "status", "--porcelain"]):
        raise ValueError(f"Penguin requires a clean checkout at {REVISION}, found {revision}")


def _record(binary):
    with binary.open("rb") as stream:
        return dict(revision=REVISION, build=BUILD, sha256=file_digest(stream, "sha256").hexdigest())


def verify_runner(path):
    binary = Path(path).resolve(strict=True)
    receipt = binary.with_suffix(".build.json")
    if binary.parts[-3:] != RUNNER.parts or not receipt.is_file():
        raise ValueError(f"Missing recorded RTL-numerics build of {REVISION} for {binary}")
    _check_source(binary.parents[2])
    record = _record(binary)
    if json.loads(receipt.read_text()) != record:
        raise ValueError(f"Penguin runner differs from the recorded RTL-numerics build of {REVISION}")
    return record["sha256"]


def build_runner(root):
    _check_source(root)
    subprocess.run(BUILD, cwd=root, check=True)
    _check_source(root)
    binary = root / RUNNER
    with tempfile.TemporaryDirectory() as scratch:
        report = Path(scratch) / "probe.json"
        subprocess.run([binary, "--json", report], check=True, capture_output=True, timeout=60)
        data = json.loads(report.read_text())
    if data["hardware"] != "atlas" or data["numerics"] != "rtl":
        raise ValueError("Penguin must use Atlas RTL numerics")
    binary.with_suffix(".build.json").write_text(json.dumps(_record(binary)) + "\n")


if __name__ == "__main__":
    build_runner(Path(sys.argv[1]).resolve())
