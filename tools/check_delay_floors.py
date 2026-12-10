#!/usr/bin/env python3
"""Check that every producer in a straight-line Atlas image reaches its RTL floor before its first reader."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import sys

# Floors in real issue cycles. Producer floors are atlas-npu eee27e2 baremetal/agentic/resources/isa_docs.md:35,
# with row reductions at the top of its 32 to 37 range.
_VPU_OTHER = ("VADD_BF16", "VSUB_BF16", "VMUL_BF16", "VMIN_BF16", "VMAX_BF16", "VMOV", "VRECIP_BF16", "VEXP",
              "VEXP2", "VSQUARE_BF16", "VCUBE_BF16", "VFP8PACK", "VRELU", "VSIN", "VCOS", "VTANH", "VLOG2", "VSQRT")
FLOORS = {
    **{name: 2 for name in ("LB", "LH", "LW", "LBU", "LHU", "SELD")},
    "VLOAD": 33, "VSTORE": 33,
    "VTRPOSE_XLU": 64,
    **{f"{name}_MXU{unit}": 31 for unit in (0, 1)
       for name in ("VMATPUSH_W", "VMATPUSH_AFP8", "VMATPUSH_ABF16", "VMATPOP_FP8", "VMATPOP_BF16")},
    "VMATMUL_MXU0": 95, "VMATMUL_ACC_MXU0": 95,
    "VFP8UNPACK": 65,
    **{name: 37 for name in ("VREDSUM_ROW_BF16", "VREDMIN_ROW_BF16", "VREDMAX_ROW_BF16")},
    **{name: 128 for name in ("VREDSUM_BF16", "VREDMIN_BF16", "VREDMAX_BF16")},
    "VLI_ALL": 63, "VLI_ROW": 63, "VLI_COL": 31, "VLI_ONE": 31,
    **{name: 64 for name in _VPU_OTHER},
}
# MXU1 matmuls, per command that next uses the same accumulator (atlas-npu eee27e2 src/main/scala/atlas/mxu). A pop or
# accumulator push within 4 cycles is dropped (ipt/InnerProductTreesSequencer.scala:309-319). A matmul within 32 cycles
# is dropped because the compute port takes a command only at its row boundary (:198, :309, :330, :480-486, :491-497).
# A pop within 32 cycles of vmatmul.acc loses the accumulator read port (AccumulationBuffers.scala:96-98, :147-156).
# Port-busy rules between commands on different accumulators are the scheduler's and are not checked here.
_MATMULS = ("VMATMUL", "VMATMUL_ACC")
PAIR_FLOORS = {
    (f"{producer}_MXU1", f"{user}_MXU1"):
        32 if user in _MATMULS or (producer == "VMATMUL_ACC" and user.startswith("VMATPOP")) else 4
    for producer in _MATMULS
    for user in ("VMATPUSH_AFP8", "VMATPUSH_ABF16", "VMATPOP_FP8", "VMATPOP_BF16", *_MATMULS)
}
_PAIRED = {producer for producer, _ in PAIR_FLOORS}
_CONTROL = {"BEQ", "BNE", "BLT", "BGE", "BLTU", "BGEU", "JAL", "JALR"}
_VMEM_READERS = ("VLOAD", "DMA_STORE_ANY")


def _signed12(value):
    return value - 4096 if value & 2048 else value


def _decode(design, image):
    from merlin.contracts import isa

    if len(image) % 4:
        raise ValueError("image length is not a whole number of words")
    modes = design.isa["instructions"]
    return [isa.decode(modes, word) for (word,) in struct.iter_unpack("<I", image)]


def _registers(row, operands, access):
    unit = row["id"].rpartition("_")[2] if row["id"].endswith(("_MXU0", "_MXU1")) else ""
    found = set()
    for spec in row.get("register_operands", ()):
        if spec["access"] not in (access, "read_write"):
            continue
        index = operands[spec["field"]]
        if spec["register_file"] == "scalar_register" and index == 0:
            continue
        name = spec["register_file"] + (f"@{unit}" if spec["register_file"].startswith("mxu_") else "")
        found.update((name, index + step) for step in range(spec["span"]))
    return found


def _vmem_ranges(design, words):
    """[start, end) VMEM word ranges of vload, vstore, and dma.store, or None when not constant.

    vload and vstore start at bits 18:3 of the word address, so a 32-byte line holds 8 words, and move one MREG of
    `tile` lines. A DMA moves the low 13 bits of its size register in bytes.
    """
    configuration = design.software["configuration"]
    word_bytes = configuration["vmem_line_bytes"] // 8
    register_words = configuration["tile"] * 8
    scalars, ranges = {0: 0}, []
    for name, operands in words:
        rd = operands.get("rd")
        value = None
        if name == "LUI":
            value = operands["upper_immediate"] << 12
        elif name == "ADDI" and operands["rs1"] in scalars:
            value = scalars[operands["rs1"]] + _signed12(operands["immediate"])
        elif name == "ADD" and operands["rs1"] in scalars and operands["rs2"] in scalars:
            value = scalars[operands["rs1"]] + scalars[operands["rs2"]]
        span = None
        if name in ("VLOAD", "VSTORE") and operands["rs1"] in scalars:
            start = (scalars[operands["rs1"]] + _signed12(operands["immediate"]) * 32) & ~7
            span = (start, start + register_words)
        elif name == "DMA_STORE_ANY" and {operands["local_address_register"], operands["size_register"]} <= set(scalars):
            start = scalars[operands["local_address_register"]]
            span = (start, start + -(-(scalars[operands["size_register"]] & 0x1FFF) // word_bytes))
        ranges.append(span)
        if rd is not None and rd != 0:
            if value is None:
                scalars.pop(rd, None)
            else:
                scalars[rd] = value & 0xFFFFFFFF
    return ranges


def check_image(design, image):
    """Return one record per producer whose first reader issues before the producer's floor."""
    words = _decode(design, image)
    rows = {row["id"]: row for row in design.isa["instructions"]}
    for index, (name, _) in enumerate(words):
        if name in _CONTROL:
            raise ValueError(f"word {index}: {name} is control flow; the floor check needs a straight-line image")
    # delay imm holds the next word for imm cycles after its own (atlas-npu ScalarCore.scala:320-329).
    cost = [operands["cycles"] + 1 if name == "DELAY" else 1 for name, operands in words]
    ranges = _vmem_ranges(design, words)
    violations = []
    for start, (name, operands) in enumerate(words):
        if name not in FLOORS and name not in _PAIRED:
            continue
        live = _registers(rows[name], operands, "write")
        distance = 0
        for at in range(start + 1, len(words)):
            distance += cost[at - 1]
            reader, reader_operands = words[at]
            if name == "VSTORE":
                stored, read = ranges[start], ranges[at]
                hit = reader in _VMEM_READERS and (None in (stored, read)
                                                    or (stored[0] < read[1] and read[0] < stored[1]))
            else:
                reads = _registers(rows[reader], reader_operands, "read")
                writes = _registers(rows[reader], reader_operands, "write")
                hit = bool(live & (reads | writes)) if name in _PAIRED else bool(live & reads)
                if name not in _PAIRED:
                    live -= writes
            if hit:
                floor = PAIR_FLOORS.get((name, reader)) if name in _PAIRED else FLOORS[name]
                if floor is None:
                    raise ValueError(f"word {at}: no floor for {reader} after {name}")
                if distance < floor:
                    violations.append(dict(word=start, producer=name, reader_word=at, reader=reader,
                                           distance=distance, floor=floor))
                break
            if name != "VSTORE" and not live:
                break
    return violations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--design", type=Path, default=os.environ.get("MERLIN_OOT_DESIGN"))
    args = parser.parse_args()
    if args.design is None:
        parser.error("--design or MERLIN_OOT_DESIGN is required")
    from merlin.contracts import load_design

    design = load_design(args.design)
    failed = False
    for path in args.images:
        violations = check_image(design, path.read_bytes())
        failed |= bool(violations)
        print(json.dumps({"image": str(path), "status": "FAIL" if violations else "PASS", "violations": violations}))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
