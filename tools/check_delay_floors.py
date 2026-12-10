#!/usr/bin/env python3
"""Check that Atlas producers reach their issue floors before dependent instructions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import sys

if __package__:
    from .check_program_decode import _operands
else:
    from check_program_decode import _operands

# Vector result floors follow atlas-npu eee27e2 baremetal/agentic/resources/isa_docs.md:35.
# Row sums use kVpuRowSumTiming's whole-result latency and scalar reads use kScalarLsuTiming.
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
    "VREDSUM_ROW_BF16": 39,
    **{name: 37 for name in ("VREDMIN_ROW_BF16", "VREDMAX_ROW_BF16")},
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
_PAIR_DRAIN = {producer: max(floor for (mode, _), floor in PAIR_FLOORS.items() if mode == producer)
               for producer in _PAIRED}
_CONTROL = {"BEQ", "BNE", "BLT", "BGE", "BLTU", "BGEU", "JAL", "JALR"}
_HALTS = {"ECALL", "EBREAK"}
_SCALAR_STORES = {"SB": 1, "SH": 2, "SW": 4}
_SCALAR_LOADS = {"LB", "LH", "LW", "LBU", "LHU", "SELD"}
_VMEM_READERS = _SCALAR_LOADS | {"VLOAD", "DMA_STORE_ANY"}
_SCALAR_ACCESSES = _SCALAR_LOADS | _SCALAR_STORES.keys()
# LSU.scala:238-329,332-350. Vector accesses end at issue +32 or +34.
# Scalar accesses and the first VLOAD row reach VMEM at issue +1.
_BANK_FLOORS = {"VLOAD": 32, "VSTORE": 34}
_SCALAR_STORE_READER_FLOOR = 1
_SCALAR_STORE_DMA_FLOOR = 2


def _signed12(value):
    return value - 4096 if value & 2048 else value


def _decode(design, image):
    from merlin.contracts import isa

    if len(image) % 4:
        raise ValueError("image length is not a whole number of words")
    modes = design.isa["instructions"]
    return [isa.decode(modes, word) for (word,) in struct.iter_unpack("<I", image)]


def _blocks(words, image):
    """Split before direct targets and after redirects and their slots."""
    entries, slots = {0, len(words)}, set()
    for pc, (name, _) in enumerate(words):
        if name in _HALTS:
            entries.add(pc + 1)
        if name not in _CONTROL:
            continue
        if name == "JALR":
            raise ValueError(f"word {pc}: JALR target is unknown")
        slot = pc + 1
        if slot >= len(words) or words[slot][0] in _CONTROL | _HALTS | {"DELAY"}:
            raise ValueError(f"word {pc}: missing or illegal redirect delay slot")
        word, = struct.unpack_from("<I", image, pc * 4)
        if name == "JAL":
            offset = _operands("atlas.jump", word, {"kind": "jal"})["offset"]
        else:
            offset = _operands("atlas.branch", word, {})["offset_bytes"]
        target = pc + offset // 2
        if not 0 <= target <= len(words):
            raise ValueError(f"word {pc}: redirect leaves the program")
        slots.add(slot)
        entries.update((target, pc + 2))
    if entries & slots:
        raise ValueError(f"word {min(entries & slots)}: redirect targets a delay slot")
    starts = sorted(entries)
    return zip(starts, starts[1:])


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
    """Return VMEM byte ranges, with None for ranges that may alias anywhere.

    Scalar addresses name bytes. Vector and DMA addresses name words, and
    vector transfers align the start to a line.
    """
    configuration = design.software["configuration"]
    line_bytes = configuration["vmem_line_bytes"]
    register_bytes = configuration["tile"] * line_bytes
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
            address = scalars[operands["rs1"]] + _signed12(operands["immediate"]) * 32
            start = ((address >> 3) & 0xFFFF) * line_bytes
            span = (start, start + register_bytes)
        elif name == "DMA_STORE_ANY" and {operands["local_address_register"], operands["size_register"]} <= set(scalars):
            start = scalars[operands["local_address_register"]] * (line_bytes // 8)
            span = (start, start + (scalars[operands["size_register"]] & 0x1FFF))
        elif name in _SCALAR_ACCESSES and operands["rs1"] in scalars:
            if name in _SCALAR_STORES:
                immediate = (operands["immediate_high"] << 5) | operands["immediate_low"]
            else:
                immediate = operands["immediate"]
            width = _SCALAR_STORES.get(name, 4)
            address = scalars[operands["rs1"]] + _signed12(immediate)
            start = address & (0x1FFFFF & -width)
            span = (start, start + width)
        ranges.append(span)
        if rd is not None and rd != 0:
            if value is None:
                scalars.pop(rd, None)
            else:
                scalars[rd] = value & 0xFFFFFFFF
    return ranges


def _check_block(design, rows, words, offset, require_drain):
    # delay imm holds the next word for imm cycles after its own (atlas-npu ScalarCore.scala:320-329).
    cost = [operands["cycles"] + 1 if name == "DELAY" else 1 for name, operands in words]
    issues = [0]
    for gap in cost:
        issues.append(issues[-1] + gap)
    end = len(words) - bool(words and words[-1][0] in _HALTS)
    ranges = _vmem_ranges(design, words)
    bank_bytes = design.software["configuration"]["vmem_bank_bytes"]
    violations = []
    for start, (name, operands) in enumerate(words):
        store = name in _SCALAR_STORES
        if name not in FLOORS and name not in _PAIRED and not store:
            continue
        if name in _BANK_FLOORS:
            floor = _BANK_FLOORS[name]
            readers = _SCALAR_ACCESSES | {"VLOAD"} if name == "VSTORE" else _SCALAR_ACCESSES
            for at in range(start + 1, end):
                distance = issues[at] - issues[start]
                if distance >= floor:
                    break
                reader = words[at][0]
                if reader not in readers:
                    continue
                left, right = ranges[start], ranges[at]
                if (left is None or right is None or
                        (left[0] // bank_bytes <= (right[1] - 1) // bank_bytes and
                         right[0] // bank_bytes <= (left[1] - 1) // bank_bytes)):
                    violations.append(dict(word=offset + start, producer=name, reader_word=offset + at, reader=reader,
                                           distance=distance, floor=floor))
                    break
        live = _registers(rows[name], operands, "write")
        for at in range(start + 1, len(words)):
            distance = issues[at] - issues[start]
            reader, reader_operands = words[at]
            if reader in _HALTS and require_drain:
                break
            if name == "VSTORE" or store:
                stored, read = ranges[start], ranges[at]
                if reader not in (_VMEM_READERS if store else {"DMA_STORE_ANY"}):
                    continue
                hit = stored is None or read is None or (stored[0] < read[1] and read[0] < stored[1])
            else:
                reads = _registers(rows[reader], reader_operands, "read")
                writes = _registers(rows[reader], reader_operands, "write")
                hit = bool(live & (reads | writes)) if name in _PAIRED else bool(live & reads)
                if name not in _PAIRED:
                    live -= writes
            if hit:
                if store:
                    floor = _SCALAR_STORE_DMA_FLOOR if reader == "DMA_STORE_ANY" else _SCALAR_STORE_READER_FLOOR
                else:
                    floor = PAIR_FLOORS.get((name, reader)) if name in _PAIRED else FLOORS[name]
                if floor is None:
                    raise ValueError(f"word {offset + at}: no floor for {reader} after {name}")
                if distance < floor:
                    violations.append(dict(word=offset + start, producer=name, reader_word=offset + at, reader=reader,
                                           distance=distance, floor=floor))
                break
            if name != "VSTORE" and not store and not live:
                break
        if not require_drain:
            continue
        # A reader completing its check does not discharge an edge to another block.
        if store:
            floor = _SCALAR_STORE_DMA_FLOOR
        elif name == "VSTORE":
            floor = _BANK_FLOORS[name]
        else:
            floor = _PAIR_DRAIN.get(name, FLOORS.get(name, 0))
        distance = issues[end] - issues[start]
        if distance < floor:
            violations.append(dict(word=offset + start, producer=name, block_end=offset + end,
                                   distance=distance, floor=floor))
    return violations


def check_image(design, image):
    """Return reader and block-end floor violations."""
    words = _decode(design, image)
    rows = {row["id"]: row for row in design.isa["instructions"]}
    if not any(name in _CONTROL for name, _ in words):
        return _check_block(design, rows, words, 0, require_drain=False)
    return [record for start, end in _blocks(words, image)
            for record in _check_block(design, rows, words[start:end], start, require_drain=True)]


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
