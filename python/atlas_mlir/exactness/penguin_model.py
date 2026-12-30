"""Thin adapter over the pinned penguin-perfmodel CLI, the Atlas functional and timing reference.

penguin-perfmodel (https://github.com/ucb-ee194-tapeout/penguin-perfmodel) is a Rust crate whose binary is named
npu-model-rs. PENGUIN_PIN is its seed-registers-and-dma-log branch, main bb2d5cd with two commits that add --seed and
every executed DMA transfer with its physical bus address to --json. The rest of atlas-mlir
reads this pin here and uses the pinned build's reference arithmetic with the rtl-numerics feature:

    git -C $ATLAS_PENGUIN_ROOT checkout PENGUIN_PIN
    python -m atlas_mlir.exactness.penguin_model "$ATLAS_PENGUIN_ROOT"

This module adds nothing to the model. It writes the program and memory preloads to files, runs the binary once per
launch, and reads back what the CLI reports: the JSON summary (cycles, instructions, halt, stop, error, PC), the
per-unit instruction and busy-cycle counters from the text report, every executed DMA transfer, the requested DRAM and
VMEM ranges, and, if asked, the Kanata pipeline trace.

Environment: ATLAS_PENGUIN_ROOT names the clean checkout at PENGUIN_PIN; the binary is ROOT/target/release/npu-model-rs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

PENGUIN_PIN = "6184baa9c659e76b5cc6c053dfd2dac0b04f77b9"
PENGUIN_REPOSITORY = "https://github.com/ucb-ee194-tapeout/penguin-perfmodel"
# src/configs/atlas.rs at PENGUIN_PIN: DRAM_BASE, DRAM_BYTES, VMEM_BANKS * VMEM_BANK_BYTES, VMEM_BUS_BASE, IMEM_BYTES
DRAM_BASE = 0x8000_0000
DRAM_BYTES = 64 << 30
VMEM_BYTES = 6 * (256 << 10)
VMEM_BUS_BASE = 0x2000_0000
IMEM_BYTES = 128 << 10
VMEM_FILL = 0xCD  # VMEM's default contents before a launch, nonzero so a read of unwritten VMEM changes results
REGISTER_SEED = 217
IMAGE_MAX_CYCLES = 100_000_000

BUILD = ["cargo", "build", "--locked", "--release", "--features", "rtl-numerics", "--target-dir", "target"]
RUNNER = Path("target/release/npu-model-rs")


def _check_source(root):
    git = ["git", "--no-optional-locks", "-C", str(root)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output([*git, "status", "--porcelain"], text=True)
    if revision != PENGUIN_PIN or status:
        raise ValueError(f"Penguin requires a clean checkout at {PENGUIN_PIN}, found {revision} {status}")
    return revision, status


def _record(binary):
    with binary.open("rb") as stream:
        return dict(revision=PENGUIN_PIN, build=BUILD, sha256=file_digest(stream, "sha256").hexdigest())


def verify_runner(path):
    binary = Path(path).resolve(strict=True)
    receipt = binary.with_suffix(".build.json")
    if binary.parts[-3:] != RUNNER.parts or not receipt.is_file():
        raise ValueError(f"Missing recorded RTL-numerics build of {PENGUIN_PIN} for {binary}")
    _check_source(binary.parents[2])
    record = _record(binary)
    if json.loads(receipt.read_text()) != record:
        raise ValueError(f"Penguin runner differs from the recorded RTL-numerics build of {PENGUIN_PIN}")
    return record["sha256"]


def build_runner(root):
    _check_source(root)
    subprocess.run(BUILD, cwd=root, check=True)
    _check_source(root)
    binary = root / RUNNER
    probe = _probe(str(binary), binary.stat().st_mtime_ns)
    if probe["hardware"] != "atlas" or probe["numerics"] != "rtl":
        raise ValueError("Penguin must use Atlas RTL numerics")
    binary.with_suffix(".build.json").write_text(json.dumps(_record(binary)) + "\n")


_UNIT = re.compile(r"^  (\S+):\n    Instructions: (\d+)\n    Busy Cycles:  (\d+)\n", re.MULTILINE)


def penguin_root() -> Path:
    value = os.environ.get("ATLAS_PENGUIN_ROOT")
    if not value:
        raise ValueError("ATLAS_PENGUIN_ROOT is required: a clean penguin-perfmodel checkout at " + PENGUIN_PIN)
    return Path(value).resolve()


def penguin_binary(root: Path | None = None) -> Path:
    binary = (root or penguin_root()) / RUNNER
    if not binary.is_file():
        raise FileNotFoundError(f"penguin-perfmodel binary is missing: {binary}; build it with "
                                "python -m atlas_mlir.exactness.penguin_model ROOT")
    verify_runner(binary)
    return binary.resolve()


def penguin_identity(root: Path | None = None) -> dict:
    """The checkout and binary that supply the reference, refused unless clean at the pin and built for RTL numerics."""
    root = root or penguin_root()
    revision, status = _check_source(root)
    binary = penguin_binary(root)
    probe = _probe(str(binary), binary.stat().st_mtime_ns)
    identity = dict(repository=PENGUIN_REPOSITORY, root=str(root), revision=revision, expected_revision=PENGUIN_PIN,
                    clean=not status, status_porcelain=status, binary=str(binary),
                    binary_sha256=sha256(binary.read_bytes()).hexdigest(), **probe)
    if probe["numerics"] != "rtl" or probe["hardware"] != "atlas":
        raise AssertionError("penguin-perfmodel binary is not the atlas configuration built with rtl-numerics: "
                             + json.dumps(probe, sort_keys=True))
    return identity


@lru_cache(maxsize=None)
def _probe(binary: str, _mtime: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="penguin-probe-") as scratch:
        report = Path(scratch) / "probe.json"
        subprocess.run([binary, "--seed", str(REGISTER_SEED), "--json", str(report)],
                       check=True, capture_output=True, text=True, timeout=60)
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
    units: dict = field(default_factory=dict)
    dma: list = field(default_factory=list)
    seed: int | None = None
    dram: list = field(default_factory=list)
    vmem: list = field(default_factory=list)
    trace: str | None = None
    stderr: str = ""

    @property
    def halted(self) -> bool:
        return self.stop == "halt" and self.error is None

    def busy_cycles(self) -> dict:
        return {name: unit["busy_cycles"] for name, unit in self.units.items()}


def bus_target(address: int, length: int) -> tuple[str, int]:
    """Where a bus address lands: ("vmem", offset) inside the VMEM bus window, else ("dram", address)."""
    if VMEM_BUS_BASE <= address < address + length <= VMEM_BUS_BASE + VMEM_BYTES:
        return "vmem", address - VMEM_BUS_BASE
    if DRAM_BASE <= address < address + length <= DRAM_BASE + DRAM_BYTES:
        return "dram", address
    raise ValueError(f"bus range {address:#x}+{length} is outside penguin-perfmodel's DRAM and VMEM windows")


def run_dma(data: dict) -> list:
    """The JSON "dma" list, every executed transfer in order, as (op, mem, addr, vmem, bytes, cycle) dicts.

    mem is the memory the bus side reaches ("dram", or "vmem" through the VMEM bus window) and addr is the physical bus address.
    """
    rows = []
    if not isinstance(data.get("dma"), list):
        raise AssertionError("penguin-perfmodel DMA report must include a JSON array")
    for row in data["dma"]:
        if (not isinstance(row, dict) or row.get("op") not in ("load", "store") or row.get("mem") not in ("dram", "vmem")
                or any(type(row.get(key)) is not int or row[key] < 0 for key in ("addr", "vmem", "bytes", "cycle"))):
            raise AssertionError(f"malformed penguin-perfmodel DMA record: {row!r}")
        rows.append({key: row[key] for key in ("op", "mem", "addr", "vmem", "bytes", "cycle")})
    return rows


def run_program(program, **options):
    """Run without an external host. Strict checks supply the immutable bytes at each request."""
    active = program_events(program, **options)
    try:
        next(active)
    except StopIteration as done:
        return done.value
    raise AssertionError("unexpected asynchronous host request")


_INVERT = bytes(reversed(range(256)))


def _service(command, plan, dram, window, work):
    adapter = Path(os.environ["ATLAS_HOST_FILL_DRIVER"])
    if sha256(adapter.read_bytes()).hexdigest() != os.environ["ATLAS_HOST_FILL_SHA256"]:
        raise ValueError("host event driver changed")
    box = plan["mailbox"]
    if not 0 < box <= VMEM_BYTES - 4096 or box % 4096 or not 0 < len(plan["events"]) <= 1008:
        raise ValueError("invalid host fill mailbox")
    with (work / "errors").open("wb") as errors, subprocess.Popen(
            [str(adapter), str(box), *command[1:]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors) as proc:
        try:
            slots = plan.get("slots", [event[2] for event in plan["events"]])
            if len(slots) != len(plan["events"]):
                raise ValueError("host slot count differs from requests")
            removed = 0
            for generation, (word, address, dst, size, position) in enumerate(plan["events"], 1):
                dst = slots[generation-1]
                line = proc.stdout.readline()
                if line != f"REQUEST {word+14} {generation} {address} {position-removed}".encode() + b"\n":
                    raise ValueError(f"wrong host request {generation} at {word}, {line!r}, {(work/'errors').read_text()[:512]}")
                removed += size // 32
                if not (0 <= dst < dst + size <= VMEM_BYTES and (dst + size <= box or dst >= box + 4096)):
                    raise ValueError("host copy leaves its slot")
                data = next((chunk[address-at:address-at+size] for at, chunk in dram[1:]
                             if at <= address and address+size <= at+len(chunk)), None)
                if data is None:
                    raise ValueError("host source outside immutable memory")
                if window is not None:
                    ready = box + 60 + generation*4
                    if (struct.unpack_from("<I", window, box)[0] != generation-1
                            or struct.unpack_from("<I", window, ready)[0]):
                        raise ValueError("stale host mailbox")
                    # An early copy may precede this request. Poison its destination before the preceding release.
                    if generation == 1 or plan["events"][generation-2][0] != word or slots[generation-2] == dst:
                        window[dst:dst+size] = data.translate(_INVERT)
                    if (generation < len(slots) and plan["events"][generation][0] == word
                            and slots[generation] != dst):
                        _, source, _, length, _ = plan["events"][generation]
                        next_dst = slots[generation]
                        if not (0 <= next_dst < next_dst + length <= VMEM_BYTES and
                                (next_dst + length <= box or next_dst >= box + 4096) and
                                (dst+size <= next_dst or next_dst+length <= dst)):
                            raise ValueError("overlapping early host copy")
                        expected = next(chunk[source-at:source-at+length] for at, chunk in dram[1:]
                                        if at <= source and source+length <= at+len(chunk))
                        window[next_dst:next_dst+length] = expected.translate(_INVERT)
                    struct.pack_into("<I", window, box, generation)
                    while not (ack := struct.unpack_from("<I", window, ready)[0]):
                        yield True
                    if ack != generation or window[dst:dst+size] != data:
                        raise ValueError(f"wrong host fill or generation {generation}")
                    data = window[dst:dst+size]
                proc.stdin.write(struct.pack("<III", dst, size, generation) + data)
                proc.stdin.flush()
            output, _ = proc.communicate(timeout=600)
            if proc.returncode or b"REQUEST " in output:
                raise ValueError(f"event execution failed {(work/'errors').read_text()[:512]}")
            return output.decode()
        finally:
            if proc.poll() is None:
                proc.kill()


def program_events(program: bytes, *, host_fill=None, window=None, dram=(), vmem=(), dump_dram=(), dump_vmem=(), max_cycles: int | None = None, interlocked: bool = False, trace: bool = False,
                vmem_fill: int | None = VMEM_FILL, binary: Path | None = None, scratch: Path | None = None) -> PenguinRun:
    """Run one launch. dram is (physical address, bytes) pairs; vmem is (byte offset, bytes) pairs, applied after the
    whole VMEM is filled with vmem_fill (None leaves the model's zero reset). dump_* are (address or offset, length).
    REGISTER_SEED initializes the registers and MXU buffers for every launch."""
    if len(program) % 4 or len(program) > IMEM_BYTES:
        raise ValueError("program must be whole 32-bit words that fit IMEM")
    if binary is not None:
        verify_runner(binary)
    else:
        binary = penguin_binary()
    with tempfile.TemporaryDirectory(prefix="penguin-run-", dir=scratch) as work:
        work = Path(work)
        (work / "program.bin").write_bytes(program)
        command = [str(binary), str(work / "program.bin"), "--seed", str(REGISTER_SEED), "--json", str(work / "run.json")]
        if interlocked:
            command.append("--interlocked")
        if max_cycles is not None:
            command += ["--max-cycles", str(max_cycles)]
        if trace:
            command += ["-o", str(work / "trace.log")]
        if vmem_fill is not None:
            # In the run's own folder, so nothing is left in scratch after the launch.
            (work / "vmem-fill.bin").write_bytes(bytes([vmem_fill]) * VMEM_BYTES)
            command += ["--vmem", f"{work / 'vmem-fill.bin'}@0"]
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
        if host_fill:
            if host_fill["image"] != sha256(program).hexdigest():
                raise ValueError("unbound host fill image")
            stdout = yield from _service(command, host_fill, dram, window, work)
            stderr = ""
        else:
            process = subprocess.run(command, capture_output=True, text=True)
            if process.returncode:
                raise RuntimeError(f"penguin-perfmodel exited {process.returncode}: {process.stderr.strip()}")
            stdout, stderr = process.stdout, process.stderr
        report = work / "run.json"
        if not report.exists():
            raise RuntimeError(stderr.strip() or f"penguin-perfmodel wrote no JSON (exit {process.returncode})")
        data = json.loads(report.read_text())
        units = {name: dict(instructions=int(count), busy_cycles=int(busy))
                 for name, count, busy in _UNIT.findall(stdout)}
        run = PenguinRun(cycles=data["cycles"], instructions=data["instructions"], stop=data["stop"],
                         halt=data["halt"], error=data["error"], pc=data["pc"], units=units, dma=run_dma(data),
                         seed=REGISTER_SEED, stderr=stderr)
        for kind, path in dumps:
            if not path.exists():
                raise RuntimeError(stderr.strip() or f"penguin-perfmodel did not write {path.name}")
            getattr(run, kind).append(path.read_bytes())
        if trace:
            evidence = work / "trace.log"
            if evidence.is_file():
                run.trace = evidence.read_text()
            if not run.trace:
                raise RuntimeError("penguin-perfmodel did not write the requested Kanata trace")
    return run


def run_at(program: bytes, address: int, memory: bytes, *, constants=(), **options) -> tuple[PenguinRun, bytes]:
    """One launch with memory preloaded at a bus address (DRAM, or VMEM through its bus window); returns the run and
    that range read back after it. CONSTANTS are further (DRAM address, bytes). options go to run_program."""
    kind, at = bus_target(address, len(memory))
    if constants and kind != "dram":
        raise ValueError("constants of their own need DRAM")
    run = run_program(program, **{kind: [(at, bytes(memory)), *constants], f"dump_{kind}": [(at, len(memory))]}, **options)
    return run, getattr(run, kind)[0]


if __name__ == "__main__":
    build_runner(Path(sys.argv[1]).resolve())
