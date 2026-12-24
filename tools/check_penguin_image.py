"""Check an Atlas OOT image using the pinned Penguin binary and a captured oracle."""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_compiled_tile import _check_operands, _frame, _mappings, validate_image
from atlas_mlir.exactness.penguin_model import IMAGE_MAX_CYCLES, bus_target, verify_runner
from merlin.common.digest import sha256_bytes, write_pretty_json


def check(image, arguments, goldens, destination, *, runner, runner_sha256, interlocked=False, timeout=120, design=None,
          signature=None):
    runner = Path(runner).resolve(strict=True)
    if verify_runner(runner) != runner_sha256:
        raise ValueError("Penguin runner differs from the selected panel")
    if signature is not None:
        if design is None:
            raise ValueError("an Atlas image signature needs its design")
        mappings = validate_image(image, signature, design)
    else:
        encoding = image.record["device_image"]
        if encoding.get("format", "raw-le32") != "raw-le32":
            raise ValueError("Atlas requires a raw-le32 device image")
        capacity = image.abi["geometry"]["imem_bytes"]
        if (not image.code or len(image.code) % 4 or len(image.code) > capacity
                or design is not None and capacity != design.software["configuration"]["imem_bytes"]
                or encoding.get("word_count") != len(image.code) // 4):
            raise ValueError("Atlas image exceeds its instruction memory contract")
        mappings = _mappings(image.record)
    _check_operands(mappings, image.abi, arguments, design)
    preloads, poisoned, guards = _frame(image.abi, arguments, [bytes(b ^ 255 for b in data) for data in goldens])
    _, outputs, _ = _frame(image.abi, arguments, goldens)
    base = min(address for address, _ in [*preloads, *poisoned, *guards])
    end = max(address + len(data) for address, data in [*preloads, *poisoned, *guards])
    kind, offset = bus_target(base, end - base)
    initial = bytearray([0x5A]) * (end - base)
    for address, data in [*preloads, *poisoned, *guards]:
        initial[address - base:address - base + len(data)] = data
    expected = initial.copy()
    for address, data in outputs:
        expected[address - base:address - base + len(data)] = data

    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    code, memory, dump = (destination / name for name in ("program.bin", "initial.bin", "final.bin"))
    report = destination / "penguin.json"
    code.write_bytes(image.code)
    memory.write_bytes(initial)
    argv = [str(runner), str(code), f"--{kind}", f"{memory}@{offset}", f"--dump-{kind}", f"{dump}@{offset}:{len(initial)}",
            "--json", str(report), "--max-cycles", str(IMAGE_MAX_CYCLES)]
    if interlocked:
        argv.append("--interlocked")
    with (destination / "penguin.log").open("w") as log:
        result = subprocess.run(argv, cwd=destination, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, timeout=timeout)
    stats = json.loads(report.read_text()) if report.is_file() else {}
    actual = dump.read_bytes() if dump.is_file() else b""
    correct = actual == expected
    finished = (result.returncode == 0 and stats.get("error") is None
                and stats.get("stop") == "halt" and stats.get("halt") == "ecall")
    compatible = stats.get("hardware") == "atlas" and stats.get("numerics") == "rtl"
    timed = type(stats.get("cycles")) is int and stats["cycles"] > 0
    passed = correct and finished and compatible and timed
    summary = "exact, completed Atlas image" if passed else (stats.get("error") or
              "Atlas image did not finish with exact outputs and preserved memory")
    receipt = {"passed": passed, "summary": summary, "cycles": stats["cycles"] if passed else None,
               "engine": "penguin-perfmodel", "timing_scope": "device", "interlocked": interlocked,
               "runner_sha256": runner_sha256, "compile_sha256": image.compile_sha256,
               "image_sha256": sha256_bytes(image.code), "golden_sha256": [sha256_bytes(g) for g in goldens],
               "expected_memory_sha256": sha256_bytes(expected),
               "actual_memory_sha256": sha256_bytes(actual), "memory_exact": correct, "completed": finished,
               "exit": result.returncode, "model": stats}
    write_pretty_json(destination / "verification.json", receipt)
    return receipt
