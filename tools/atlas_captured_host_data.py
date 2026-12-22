#!/usr/bin/env python3
"""Emit fixed DRAM buffers from a checked captured Atlas tile."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def render(compiled: Path, capsule: Path) -> str:
    imported_bytes = (compiled / "import-manifest.json").read_bytes()
    imported = json.loads(imported_bytes)
    packed = json.loads((capsule / "manifest.json").read_text())
    if imported.get("schema") != "atlas.oot.captured_linalg_import.v1":
        raise ValueError("unsupported captured Linalg import")
    if packed.get("schema") != "atlas.boot-capsule.v1":
        raise ValueError("unsupported Atlas capsule")
    captured_hash = packed.get("captured_import_manifest_sha256")
    if captured_hash is not None and hashlib.sha256(imported_bytes).hexdigest() != captured_hash:
        raise ValueError("captured import changed after capsule packaging")
    if packed.get("captured_output_count") is not None and captured_hash is None:
        raise ValueError("capsule omits captured import identity")
    program_path = capsule / "program.bin"
    if (packed.get("program_file") != "program.bin" or program_path.is_symlink()
            or not program_path.is_file()
            or hashlib.sha256(program_path.read_bytes()).hexdigest() != packed.get("program_sha256")):
        raise ValueError("boot capsule program differs from its manifest")
    if imported.get("selected_rtl_revision") != packed.get("dram", {}).get("selected_rtl_revision"):
        raise ValueError("compiler and capsule select different RTL")
    if imported.get("program", {}).get("program_sha256") != packed.get("program_sha256"):
        raise ValueError("compiler and capsule contain different instruction streams")
    outputs = imported.get("outputs")
    if outputs is None:
        outputs = [imported.get("output")]
    elif imported.get("output") is not None and outputs != [imported["output"]]:
        raise ValueError("captured output descriptions disagree")
    if (not isinstance(outputs, list) or not 1 <= len(outputs) <= 16
            or any(not isinstance(output, dict) for output in outputs)
            or packed.get("captured_output_count", len(outputs)) != len(outputs)
            or (len(outputs) > 1 and "captured_output_count" not in packed)):
        raise ValueError("captured output count differs from capsule")
    declared_slots = imported.get("input_slots")
    if not isinstance(declared_slots, list) or any(
        not isinstance(slot, dict) for slot in declared_slots
    ):
        raise ValueError("host handoff has malformed input slots")
    slots = [slot for slot in declared_slots if slot.get("source_kind") == "input"]
    constant_slots = [slot for slot in declared_slots
                      if slot.get("source_kind") in ("param", "generated")]
    if (not 1 <= len(slots) <= 16
            or len(slots) + len(constant_slots) != len(declared_slots)):
        raise ValueError("host handoff requires one to sixteen runtime input tiles")
    constant_rows = imported.get("constants", [])
    if not isinstance(constant_rows, list) or any(
        not isinstance(row, dict) for row in constant_rows
    ):
        raise ValueError("host handoff has malformed constant rows")
    if constant_slots or any("slot" in row for row in constant_rows):
        declared_by_id = {slot.get("slot"): slot for slot in constant_slots}
        staged_by_id = {row.get("slot"): row for row in constant_rows}
        if (len(declared_by_id) != len(constant_slots)
                or len(staged_by_id) != len(constant_rows)
                or set(declared_by_id) != set(staged_by_id)
                or any(type(identifier) is not int for identifier in declared_by_id)
                or any(slot.get("dram_address") != staged_by_id[identifier].get("dram_address")
                       or slot.get("payload_bytes") != staged_by_id[identifier].get("payload_bytes")
                       or slot.get("source_key") != staged_by_id[identifier].get("source_key")
                       for identifier, slot in declared_by_id.items())):
            raise ValueError("declared constant slot differs from staged payload")
    rows = packed["dram"]["regions"]
    input_ranges = [(r["address"], r["address"] + r["size_bytes"])
                    for r in rows if r["kind"] == "input"]
    output_ranges = [(r["address"], r["address"] + r["size_bytes"])
                     for r in rows if r["kind"] == "output"]
    if len(input_ranges) != 1 or len(output_ranges) != 1:
        raise ValueError("host handoff requires one input/constant region and one output region")
    output_base = outputs[0].get("dram_address")
    if (type(output_base) is not int
            or any(type(output.get("dram_address")) is not int
                   or output["dram_address"] != output_base + index * 2048
                   or output.get("payload_bytes") != 2048
                   or ("index" in output and output["index"] != index)
                   or ("physical_layout" in output
                       and output["physical_layout"] != "bf16_pair_halves")
                   for index, output in enumerate(outputs))
            or any(slot.get("payload_bytes") != 1024
                   or type(slot.get("dram_address")) is not int
                   or not input_ranges[0][0] <= slot["dram_address"]
                   or slot["dram_address"] + 1024 > input_ranges[0][1] for slot in slots)
            or len({slot["dram_address"] for slot in slots}) != len(slots)
            or any(left["dram_address"] < right["dram_address"] + 1024
                   and right["dram_address"] < left["dram_address"] + 1024
                   for index, left in enumerate(slots) for right in slots[index + 1:])
            or not output_ranges[0][0] <= output_base
            or output_base + len(outputs) * 2048 > output_ranges[0][1]):
        raise ValueError("compiler tile addresses escape the packaged layout")
    lines = [
        "/* Generated from a checked Atlas tile. Do not edit. */",
        "#ifndef ATLAS_CAPTURED_DATA_H",
        "#define ATLAS_CAPTURED_DATA_H",
        "#include <stddef.h>",
        "#include <stdint.h>",
        f"#define ATLAS_CAPTURED_INPUT_COUNT {len(slots)}u",
        "#define ATLAS_CAPTURED_INPUT_BYTES 1024u",
        f"#define ATLAS_CAPTURED_INPUT_REGION_ADDRESS 0x{input_ranges[0][0]:08x}u",
        f"#define ATLAS_CAPTURED_INPUT_REGION_BYTES {input_ranges[0][1] - input_ranges[0][0]}u",
        f"#define ATLAS_CAPTURED_OUTPUT_COUNT {len(outputs)}u",
        "#define ATLAS_CAPTURED_OUTPUT_BYTES 2048u",
        "typedef struct { uintptr_t address; size_t size; const uint8_t *data; } atlas_init_blob;",
        "typedef struct { uintptr_t address; size_t size; } atlas_output_slot;",
    ]
    for index, output in enumerate(outputs):
        lines.append(f"#define ATLAS_CAPTURED_OUTPUT_ADDRESS_{index} "
                     f"0x{output['dram_address']:08x}u")
    if len(outputs) == 1:
        lines.append("#define ATLAS_CAPTURED_OUTPUT_ADDRESS ATLAS_CAPTURED_OUTPUT_ADDRESS_0")
    lines.append("static const atlas_output_slot "
                 "atlas_captured_outputs[ATLAS_CAPTURED_OUTPUT_COUNT] = {")
    lines.extend(f"    {{ATLAS_CAPTURED_OUTPUT_ADDRESS_{index}, "
                 "ATLAS_CAPTURED_OUTPUT_BYTES},"
                 for index in range(len(outputs)))
    lines.append("};")
    if len(slots) == 1:
        lines.insert(5, f"#define ATLAS_CAPTURED_INPUT_ADDRESS 0x{slots[0]['dram_address']:08x}u")
    else:
        for index, slot in enumerate(slots):
            lines.insert(5 + index, f"#define ATLAS_CAPTURED_INPUT_ADDRESS_{index} "
                                    f"0x{slot['dram_address']:08x}u")
    blobs = []
    occupied = [(slot["dram_address"], slot["dram_address"] + 1024) for slot in slots]
    for index, row in enumerate(constant_rows):
        path = compiled / row["payload_file"]
        if not path.resolve().is_relative_to(compiled.resolve()):
            raise ValueError("constant path escapes compiler output")
        data = path.read_bytes()
        if len(data) != row["payload_bytes"] or hashlib.sha256(data).hexdigest() != row["payload_sha256"]:
            raise ValueError("constant payload differs from compiler manifest")
        address = row["dram_address"]
        end = address + len(data)
        if not input_ranges[0][0] <= address or end > input_ranges[0][1] or any(
                address < hi and lo < end for lo, hi in occupied):
            raise ValueError("constant placement overlaps or escapes input region")
        occupied.append((address, end))
        name = f"atlas_constant_{index}"
        lines.append(f"static const uint8_t {name}[{len(data)}] = {{")
        lines.extend("    " + ", ".join(f"0x{byte:02x}" for byte in data[start:start + 16]) + ","
                     for start in range(0, len(data), 16))
        lines.append("};")
        blobs.append((name, address, len(data)))
    lines.append(f"#define ATLAS_CAPTURED_CONSTANT_COUNT {len(blobs)}u")
    if blobs:
        lines.append("static const atlas_init_blob atlas_captured_constants[ATLAS_CAPTURED_CONSTANT_COUNT] = {")
        lines.extend(f"    {{0x{address:08x}u, {size}u, {name}}},"
                     for name, address, size in blobs)
        lines.append("};")
    lines.extend(["#endif", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--capsule", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.out.exists():
            raise ValueError("output header already exists")
        content = render(args.compiled, args.capsule)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(content)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        print(json.dumps({"status": "FAIL", "error": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps({"status": "PASS", "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
