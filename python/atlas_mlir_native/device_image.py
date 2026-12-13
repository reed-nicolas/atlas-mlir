"""The virtual-to-image back half shared by every Atlas device program.

tools/compile.py lowers a Merlin tile to virtual Atlas IR and calls
`virtual_to_image`; the VPU emitter does the same from its own virtual IR.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import struct
import subprocess

from merlin.contracts import isa
from merlin.contracts.forbidden import forbidden


def load_policy(root):
    """The OOT repository policy at `root`, refused when it has problems."""
    from merlin.oot.repository import hooks, manifest

    policy = hooks.load(root, manifest.load(root))
    if policy.problems:
        raise ValueError(str(policy.problems))
    return policy


def checked_image(design, words, products):
    modes = design.isa["instructions"]
    disallowed = forbidden(design)
    counts = Counter()
    image = bytearray()
    for encoded in words:
        word = int(encoded, 16)
        name, operands = isa.decode(modes, word)
        if name in disallowed:
            raise ValueError(disallowed[name].why())
        if isa.encode(modes, name, operands) != word:
            raise ValueError(f"native word {word:08x} differs from the declared encoding of {name}")
        counts[name] += 1
        image.extend(struct.pack("<I", word))
    for name, required in products.items():
        if counts[name] != required:
            raise ValueError(f"placed graph requires {required} occurrences of {name}, emitted {counts[name]}")
    return image, dict(sorted(counts.items()))


def virtual_to_image(work, lower, emit, design, passes, products, geometry, check_binary, check_delays):
    """Lower `work/virtual.mlir` to a checked image in `work/program.bin`.

    `lower(src, dest, names)` runs atlas-opt in `work`, `passes` are the
    policy's optimization passes, `check_binary` is the DMA ring check, and
    `check_delays` is the delay floor check. Returns the image, its words, and
    its instruction counts.
    """
    lower("virtual.mlir", "optimized.mlir", passes)
    lower("optimized.mlir", "machine.mlir", ["atlas-compile-unscheduled"])
    lower("machine.mlir", "llvm.mlir", ["convert-atlas-to-llvm"])
    words = subprocess.check_output([emit, "machine.mlir"], cwd=work, text=True).splitlines()
    image, counts = checked_image(design, words, products)
    if not image:
        raise ValueError("native emitter returned no instructions")
    if len(image) > geometry.imem_bytes:
        raise ValueError("emitted image exceeds selected instruction memory capacity")
    dma = check_binary(image)
    if dma["status"] != "PASS":
        raise ValueError(f"DMA ring order check failed at word {dma['word']}: {dma['reason']}")
    late = check_delays(design, image)
    if late:
        raise ValueError(f"delay floor check failed: {late[0]}")
    (work / "program.bin").write_bytes(image)
    return image, words, counts


def prove_instruction_budget(work, binaries):
    """Verify the lowered schedule and prove its worst-case launch length."""
    from .limits import functional_instruction_limit
    from .restoration_budget import dma_byte_bound, instruction_bound

    opt, emit = (Path(binaries).resolve() / name for name in ("atlas-opt", "atlas-emit"))
    subprocess.run([opt, "--verify-atlas-generated-schedule", "--verify-atlas-machine-stream",
                    "--verify-atlas-timing", "machine.mlir", "-o", "/dev/null"], cwd=work, check=True)
    program = json.loads(subprocess.check_output([emit, "--program-json", "machine.mlir"], cwd=work, text=True))
    limit = functional_instruction_limit()
    bound = instruction_bound((work / "virtual.mlir").read_text(), (work / "machine.mlir").read_text(),
                              program, max_instructions=limit)
    # Resident dispatch can enter the image through a JAL and its delay slot.
    bound["launch_instruction_bound"] = bound["instruction_bound"] + 2
    bound["launch_dma_byte_bound"] = dma_byte_bound(program, bound["blocks"])
    bound["admitted"] &= bound["launch_instruction_bound"] <= limit
    (work / "instruction_bound.json").write_text(json.dumps(bound, indent=2) + "\n")
    if not bound["admitted"]:
        raise ValueError("Atlas image exceeds its functional instruction budget")
