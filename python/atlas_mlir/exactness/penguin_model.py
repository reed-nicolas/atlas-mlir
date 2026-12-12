"""Thin adapter over the pinned penguin-perfmodel CLI, the Atlas functional and timing reference.

penguin-perfmodel (https://github.com/ucb-ee194-tapeout/penguin-perfmodel) is a Rust crate whose binary is named
npu-model-rs. It must be built with the rtl-numerics feature, which computes as the RTL does, bit for bit:

    git -C $ATLAS_PENGUIN_ROOT checkout PENGUIN_PIN
    cargo build --release --features rtl-numerics --manifest-path $ATLAS_PENGUIN_ROOT/Cargo.toml

This module adds nothing to the model. It writes the program and memory preloads to files, runs the binary once per
launch, and reads back what the CLI reports: the JSON summary (cycles, instructions, halt, stop, error, PC), the
per-unit instruction and busy-cycle counters from the text report, the requested DRAM and VMEM ranges, and, if asked,
the Kanata pipeline trace. Nothing here imports npu_model.

Environment: ATLAS_PENGUIN_ROOT names the clean checkout at PENGUIN_PIN; ATLAS_PENGUIN_BIN optionally names the binary
(default ROOT/target/release/npu-model-rs).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

PENGUIN_PIN = "bb2d5cdfb085a46ea533e5635ebd7a55ce44b532"
PENGUIN_REPOSITORY = "https://github.com/ucb-ee194-tapeout/penguin-perfmodel"
# src/configs/atlas.rs at PENGUIN_PIN: DRAM_BASE, DRAM_BYTES, VMEM_BANKS * VMEM_BANK_BYTES, VMEM_BUS_BASE, IMEM_BYTES
DRAM_BASE = 0x8000_0000
DRAM_BYTES = 64 << 30
VMEM_BYTES = 6 * (256 << 10)
VMEM_BUS_BASE = 0x2000_0000
IMEM_BYTES = 128 << 10
VMEM_FILL = 0xCD  # the byte npu_model's checkers filled VMEM with before every launch

_UNIT = re.compile(r"^  (\S+):\n    Instructions: (\d+)\n    Busy Cycles:  (\d+)\n    Utilization:  ([0-9.]+)%",
                   re.MULTILINE)


def penguin_root() -> Path:
    value = os.environ.get("ATLAS_PENGUIN_ROOT")
    if not value:
        raise ValueError("ATLAS_PENGUIN_ROOT is required: a clean penguin-perfmodel checkout at " + PENGUIN_PIN)
    return Path(value).resolve()


def penguin_binary(root: Path | None = None) -> Path:
    value = os.environ.get("ATLAS_PENGUIN_BIN")
    binary = Path(value) if value else (root or penguin_root()) / "target/release/npu-model-rs"
    if not binary.is_file():
        raise FileNotFoundError(f"penguin-perfmodel binary is missing: {binary}; build it with "
                                "cargo build --release --features rtl-numerics")
    return binary.resolve()


def penguin_identity(root: Path | None = None, *, require_pin: bool = True) -> dict:
    """The checkout and binary that supply the reference, refused unless clean at the pin and built for RTL numerics."""
    root = root or penguin_root()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    # target/ is the build output; everything else must match the commit.
    status = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=normal",
                                      "--", ".", ":(exclude)target"], text=True)
    binary = penguin_binary(root)
    probe = _probe(str(binary), binary.stat().st_mtime_ns)
    identity = dict(repository=PENGUIN_REPOSITORY, root=str(root), revision=revision, expected_revision=PENGUIN_PIN,
                    clean=not status, status_porcelain=status, binary=str(binary),
                    binary_sha256=sha256(binary.read_bytes()).hexdigest(), **probe)
    if require_pin and (revision != PENGUIN_PIN or status):
        raise AssertionError("penguin-perfmodel checkout is not clean at the required revision: "
                             + json.dumps(identity, sort_keys=True))
    if probe["numerics"] != "rtl" or probe["hardware"] != "atlas":
        raise AssertionError("penguin-perfmodel binary is not the atlas configuration built with rtl-numerics: "
                             + json.dumps(probe, sort_keys=True))
    return identity


@lru_cache(maxsize=None)
def _probe(binary: str, _mtime: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="penguin-probe-") as scratch:
        report = Path(scratch) / "probe.json"
        subprocess.run([binary, "--json", str(report)], check=True, capture_output=True, text=True, timeout=60)
        data = json.loads(report.read_text())
    return dict(hardware=data["hardware"], numerics=data["numerics"], tile=data["tile"])


@dataclass
class PenguinRun:
    cycles: int
    instructions: int
    stop: str
    halt: str | None
    error: str | None
    pc: int
    wall_seconds: float
    units: dict = field(default_factory=dict)
    dram: list = field(default_factory=list)
    vmem: list = field(default_factory=list)
    trace: str | None = None
    command: list = field(default_factory=list)
    returncode: int = 0
    stderr: str = ""

    @property
    def halted(self) -> bool:
        return self.stop == "halt" and self.error is None

    def busy_cycles(self) -> dict:
        return {name: unit["busy_cycles"] for name, unit in self.units.items()}


def bus_target(address: int, length: int) -> tuple[str, int]:
    """Where a bus address lands: ("vmem", offset) inside the VMEM bus window, else ("dram", address)."""
    if VMEM_BUS_BASE <= address and address + length <= VMEM_BUS_BASE + VMEM_BYTES:
        return "vmem", address - VMEM_BUS_BASE
    if DRAM_BASE <= address and address + length <= DRAM_BASE + DRAM_BYTES:
        return "dram", address
    raise ValueError(f"bus range {address:#x}+{length} is outside penguin-perfmodel's DRAM and VMEM windows")


@lru_cache(maxsize=None)
def _fill_file(byte: int, scratch: Path | None) -> Path:
    """One file of VMEM_BYTES copies of byte, written once per process and scratch directory."""
    directory = Path(scratch or tempfile.gettempdir())
    path = directory / f".penguin-vmem-fill-{byte:02x}-{os.getpid()}.bin"
    if not path.exists() or path.stat().st_size != VMEM_BYTES:
        path.write_bytes(bytes([byte]) * VMEM_BYTES)
    return path


def run_program(program: bytes, *, dram=(), vmem=(), dump_dram=(), dump_vmem=(), pc: int = 0,
                max_cycles: int | None = None, interlocked: bool = False, trace: bool = False,
                vmem_fill: int | None = VMEM_FILL, binary: Path | None = None, scratch: Path | None = None,
                timeout: float | None = None) -> PenguinRun:
    """Run one launch. dram is (physical address, bytes) pairs; vmem is (byte offset, bytes) pairs, applied after the
    whole VMEM is filled with vmem_fill (None leaves the model's zero reset). dump_* are (address or offset, length)."""
    if len(program) % 4 or len(program) > IMEM_BYTES:
        raise ValueError("program must be whole 32-bit words that fit IMEM")
    binary = binary or penguin_binary()
    with tempfile.TemporaryDirectory(prefix="penguin-run-", dir=scratch) as work:
        work = Path(work)
        (work / "program.bin").write_bytes(program)
        command = [str(binary), str(work / "program.bin"), "--pc", str(pc), "--json", str(work / "run.json")]
        if interlocked:
            command.append("--interlocked")
        if max_cycles is not None:
            command += ["--max-cycles", str(max_cycles)]
        if trace:
            command += ["-o", str(work / "trace.log")]
        if vmem_fill is not None:
            command += ["--vmem", f"{_fill_file(vmem_fill, scratch)}@0"]
        for kind, rows in (("dram", dram), ("vmem", vmem)):
            for index, (at, data) in enumerate(rows):
                path = work / f"{kind}-{index}.bin"
                path.write_bytes(bytes(data))
                command += [f"--{kind}", f"{path}@{at:#x}"]
        dumps = []
        for kind, rows in (("dram", dump_dram), ("vmem", dump_vmem)):
            for index, (at, length) in enumerate(rows):
                path = work / f"dump-{kind}-{index}.bin"
                dumps.append((kind, path))
                command += [f"--dump-{kind}", f"{path}@{at:#x}:{length}"]
        process = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        report = work / "run.json"
        if not report.exists():
            raise RuntimeError(process.stderr.strip() or f"penguin-perfmodel wrote no JSON (exit {process.returncode})")
        data = json.loads(report.read_text())
        units = {name: dict(instructions=int(count), busy_cycles=int(busy), utilization=float(percent) / 100)
                 for name, count, busy, percent in _UNIT.findall(process.stdout)}
        run = PenguinRun(cycles=data["cycles"], instructions=data["instructions"], stop=data["stop"],
                         halt=data["halt"], error=data["error"], pc=data["pc"], wall_seconds=data["wall_seconds"],
                         units=units, command=command, returncode=process.returncode, stderr=process.stderr)
        for kind, path in dumps:
            if not path.exists():
                raise RuntimeError(process.stderr.strip() or f"penguin-perfmodel did not write {path.name}")
            getattr(run, kind).append(path.read_bytes())
        if trace and (work / "trace.log").exists():
            run.trace = (work / "trace.log").read_text()
    return run
