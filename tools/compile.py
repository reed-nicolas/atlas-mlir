"""Compile a checked Merlin tile SSA program into a native Atlas device image."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from check_delay_floors import check_image
from check_dma_ring import check_binary
from merlin.compiler.frontend.ir import op_name, parse
from merlin.compiler.interface import verify
from merlin.compiler.interface.tiles import REUSE, SCALED, contract_digest
from merlin.contracts import load_design
from merlin.contracts.machine import isa_digest
from merlin.oot.repository import hooks

ROOT = Path(__file__).resolve().parents[1]


sys.path.insert(0, str(ROOT / "python"))
from atlas_mlir_native import authored_quantize, connected
from atlas_mlir_native.device_image import load_policy, prove_instruction_budget, virtual_to_image
from atlas_mlir_native.soc import SOC
from atlas_mlir_native.tile_abi import TileABI


def checked_input(source: Path, context: dict):
    if context.get("schema") != hooks.CONTEXT_SCHEMA or context.get("input") != "merlin_iface":
        raise ValueError("expected a merlin.oot.context for merlin_iface")
    selected = context.get("designs", {}).get("atlas")
    if not selected:
        raise ValueError("missing Atlas design in the compile context")
    design = load_design(Path(selected))
    text = source.read_bytes().decode("utf-8")
    module = parse(text)
    module.verify()
    verify(module, [design])
    entry = list(module.ops)
    tiles = [op for op in module.walk() if op_name(op) in ("merlin_iface.tile", SCALED)]
    dispatches = [op for op in module.walk() if op_name(op) == "merlin_iface.dispatch"]
    if dispatches and (len(dispatches) != 1 or "mappings" not in dispatches[0].attributes
                       or list(entry[0].body.blocks[0].ops)[0] is not dispatches[0]
                       or len(entry[0].body.blocks[0].ops) != 2):
        raise ValueError("a connected dispatch compiles alone as its entry's one operation")
    if not tiles:
        raise ValueError("input has no placed tile contractions")
    bound = [tile for tile in tiles if op_name(tile) == SCALED or design.is_map(tile.attributes["mapping"].data)]
    if bound and len(tiles) != 1 and len(bound) != len(tiles) * len(dispatches):
        raise ValueError("a bound contract compiles alone or connected")
    if bound:
        block, outer = entry[0].body.block, dispatches[0] if dispatches else bound[0]
        if (len(entry) != 1 or module.attributes["merlin_iface.program"].data != entry[0].sym_name.data
                or list(outer.operands) != list(block.args)
                or list(block.last_op.operands) != list(outer.results)):
            raise ValueError("a bound contract requires its canonical entry: the stamped symbol and its arguments and "
                             "results in declared order")
    policy = load_policy(ROOT)
    if context.get("knobs", {}) != policy.knob_values():
        raise ValueError("unsupported OOT knob selection")
    mappings = {tile.attributes["mapping"].data for tile in tiles}
    if len(mappings) != 1 and not dispatches or not mappings.issubset(policy.manifest.tile_mappings):
        raise ValueError("a native image requires a single admitted Atlas tile mapping")
    mapping_id = next(iter(mappings)) if len(mappings) == 1 else None
    recipe = context.get("quantization")
    if mapping_id == "mxu0_matmul" and not recipe:
        raise ValueError("MXU0 requires the admitted raw finite FP8 recipe")
    if recipe:
        body = recipe.get("recipe", recipe)
        pins = ("design_sha256", "contract_sha256", "mapping")
        if any(body.get(pin) != tile.attributes[pin].data for tile in tiles for pin in pins):
            raise ValueError("quantization recipe and tile program select different contracts")
    errors = hooks.admit_recipe(policy.schemes, recipe)
    if errors:
        raise ValueError("; ".join(errors))
    if bound:
        products = Counter()
        for tile in tiles:
            if design.is_map(tile.attributes["mapping"].data):
                continue
            roles = {stage["role"]: stage["instruction"]
                     for stage in design.software["mappings"][tile.attributes["mapping"].data]["stages"]}
            for role in ("first_product", "next_product"):
                products.setdefault(roles[role], 0)
            products[roles["next_product" if len(tile.operands) == 3 else "first_product"]] += 1
        return text, design, policy, mapping_id, products, [], dispatches[0] if dispatches else bound[0]
    mapping = design.software["mappings"][mapping_id]
    roles = {stage["role"]: stage["instruction"] for stage in mapping["stages"]}
    expected = Counter({roles["first_product"]: 0, roles["next_product"]: 0})
    expected.update(roles["next_product" if len(tile.operands) == 3 else "first_product"] for tile in tiles)
    requests = module.attributes.get(REUSE)
    residency = [{"id": row.data["id"].data, "kind": row.data["kind"].data, "producer": row.data["producer"].value.data,
                  "consumer": row.data["consumer"].value.data} for row in requests] if requests is not None else []
    if mapping_id == "mxu0_matmul":
        expected[roles["load_weights"]] = len(tiles) - len(residency)
    elif tiles[0].attributes["contract_sha256"].data == contract_digest(design, mapping_id):
        selected = {row["producer"] for row in residency if row["kind"] == "retain_rounded_partial"}
        expected[roles["load_seed"]] = sum(len(tile.operands) == 3 for tile in tiles) - len(selected)
        expected[roles["readout"]] = len(tiles) - len(selected)
    return text, design, policy, mapping_id, expected, residency, None


def tile_stage(path, name):
    """The one bound Atlas tile operation of the converted tile stage."""
    tiles = [op for op in parse(path.read_text()).walk() if op_name(op).startswith("atlas_tile.")]
    if len(tiles) != 1 or op_name(tiles[0]) != name:
        raise ValueError(f"the tile stage must hold exactly one {name}")
    return tiles[0]


def scaled_tile_program(tile):
    """The FP8 contraction of a bound scaled tile; its operand scales and bias are applied after readout."""
    lhs, rhs, result = tile.operands[0].type, tile.operands[2].type, tile.results[0].type
    return (f"module {{\n  func.func @forward(%lhs: {lhs}, %rhs: {rhs}) -> {result} {{\n"
            f'    %0 = "atlas_tile.mxu1_matmul"(%lhs, %rhs) : ({lhs}, {rhs}) -> {result}\n'
            f"    return %0 : {result}\n  }}\n}}\n")


def quantizer_plan(tile, geometry):
    """The static PACK image of a bound activation quantizer with its declared scale code."""
    code = tile.attributes["scale_code"].value.data
    shape = tile.operands[0].type.get_shape()
    return authored_quantize.QuantizerImage(shape[0] * shape[1], code - 127, geometry.input_base, code=True)


def compile_image(source: Path, context_path: Path, out: Path, binaries: Path) -> None:
    context = json.loads(context_path.read_text())
    text, design, policy, mapping, products, residency, bound = checked_input(source, context)
    geometry = TileABI.selected(design, binaries, mapping=mapping if bound is None else "mxu1_matmul")
    readout = context.get("atlas_authored_readout")
    load_sides = context.get("atlas_load_sides", 0)
    tile_count = context.get("atlas_tile_count", 1)
    if bound is not None:
        if (readout, load_sides, tile_count) != (None, 0, 1):
            raise ValueError("a bound contract declares its own readout")
    if readout not in (None, "partial", "scale", "bias", "qk_scale"):
        raise ValueError("unsupported authored contraction readout")
    if type(load_sides) is not int or not 0 <= load_sides <= 3 or (load_sides and readout is None):
        raise ValueError("unsupported authored side load mask")
    if type(tile_count) is not int or tile_count < 1 or (tile_count > 1 and readout is None):
        raise ValueError("unsupported authored tile count")
    if context.get("atlas_placement") == "onchip":
        geometry = replace(geometry, input_base=SOC.memory_region("atlas_data").base)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"output directory must be empty: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    opt, emit = (binaries.resolve() / tool for tool in ("atlas-opt", "atlas-emit"))
    with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as tmp:
        work = Path(tmp) / "output"
        work.mkdir()
        if out.exists():
            work.chmod(out.stat().st_mode & 0o7777)
        # Parse exactly the bytes whose digest accompanies the device image.
        (work / "input.mlir").write_text(text)
        passes = []

        def lower(src, dest, names, flags=()):
            subprocess.run([opt, *flags, *(f"--{name}" for name in names),
                            src, "-o", dest], cwd=work, check=True)
            passes.extend(name.partition("=")[0] for name in names)

        abi_path = work / "abi.json"
        chain = bound is not None and op_name(bound) == "merlin_iface.dispatch"
        mapped = bound is not None and not chain and design.is_map(bound.attributes["mapping"].data)
        kind = connected.KINDS.get(bound.attributes["mapping"].data) if mapped else None
        lower("input.mlir", "tile.mlir", ["convert-merlin-input-to-atlas-tile"], ["--allow-unregistered-dialect"])
        contraction = "tile.mlir"
        if chain or kind not in (None, "quantize"):
            # A lone map other than the quantizer compiles as a chain of one.
            rows = connected.members(bound) if chain else [dict(kind=kind, op=bound, operands=[("arg", 0)])]
            chain, mapped = True, False
            abi = connected.compile_chain(rows, geometry, work, lower, scaled_tile_program)
            abi_path.write_text(json.dumps(abi))
            products["VMUL_BF16"] = sum(row["kind"] == "scaled" for row in rows)
            products["VADD_BF16"] = sum(row["kind"] == "scaled" and len(row["op"].operands) == 5 for row in rows)
        elif mapped:
            plan = quantizer_plan(tile_stage(work / "tile.mlir", "atlas_tile.vpu_quantize_static"), geometry)
            (work / "virtual.mlir").write_text(authored_quantize.virtual_program(plan))
            inputs, outputs = plan.ports()
            abi_path.write_text(json.dumps({"schema": "atlas.oot.tile-abi.v1", "entry": "forward",
                                            "inputs": inputs, "outputs": list(outputs)}))
        elif bound is not None:
            scaled = tile_stage(work / "tile.mlir", "atlas_tile.mxu1_scaled_matmul")
            readout, load_sides = ("bias", 3) if len(scaled.operands) == 5 else ("scale", 1)
            contraction = "contraction.mlir"
            (work / contraction).write_text(scaled_tile_program(scaled))
        options = f"abi-report=abi.json window-base={geometry.input_base}"
        if readout is not None:
            options += f" authored-readout={readout} load-sides={load_sides} tile-count={tile_count}"
        if not mapped and not chain:
            lower(contraction, "virtual.mlir", [f"lower-atlas-tile-to-virtual={options}"])
        abi = json.loads(abi_path.read_text())
        input_bytes = (sum(port["bytes"] for port in abi["inputs"]) if readout is not None
                       else len(abi["inputs"]) * geometry.result_bytes)
        # A packed DDR image addresses each operand and result frame by DMA through
        # private staging, so only the image gate's deployment memory bounds it.
        windowed = readout is None and not mapped and not chain or context.get("atlas_placement") == "onchip"
        if windowed and (input_bytes > geometry.input_slots * geometry.result_bytes
                         or len(abi["outputs"]) > geometry.output_slots):
            raise ValueError("tile boundary exceeds the selected design and native allocator window")
        if readout in ("scale", "bias", "qk_scale") and not chain:
            # Each independent output tile applies its own terminal readout; a
            # streamed image emits its per-tile body once inside the counted loop.
            results = len(abi["outputs"]) // tile_count
            products["VMUL_BF16"] = results
            products["VADD_BF16"] = results * int(readout == "bias")
        abi["geometry"] = asdict(geometry)
        abi_path.write_text(json.dumps(abi, indent=2) + "\n")
        image, words, counts, acknowledged = virtual_to_image(work, lower, emit, design, policy, products, geometry,
                                                              check_binary, check_image, mapping=mapping,
                                                              residency=residency)
        maps = [row["op"] for row in rows if row["kind"] != "scaled"] if chain else [bound] if mapped else []
        if any(not counts.get(stage["instruction"]) for op in maps
               for stage in design.software["mappings"][op.attributes["mapping"].data]["stages"]):
            raise ValueError("the image omits an instruction its mapping declares")
        if chain:
            prove_instruction_budget(work, binaries)
        record = {
            "schema": "merlin.oot.compile", "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "design_sha256": design.sha256, "mapping": mapping, "passes": passes, "knobs": policy.knob_values(),
            "selected_weight_residency": [row["id"] for row in residency if row["kind"] == "retain_weight"],
            "physical_weight_residency": [row for row in acknowledged if row["kind"] == "retain_weight"],
            "physical_partial_residency": [row for row in acknowledged if row["kind"] == "retain_rounded_partial"],
            "stages": [{"level": "tile", "ir": "tile.mlir"}, {"level": "isa", "ir": "machine.mlir"},
                       {"level": "llvm", "ir": "llvm.mlir"}],
            "device_image": {"path": "program.bin", "abi": "abi.json", "word_count": len(words),
                             "sha256": hashlib.sha256(image).hexdigest(),
                             "abi_sha256": hashlib.sha256(abi_path.read_bytes()).hexdigest(),
                             "isa_sha256": isa_digest(design), "instruction_counts": counts},
        }
        (work / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
        work.replace(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native-bin", type=Path, default=os.environ.get("ATLAS_OOT_BIN_DIR", ROOT / "build/bin"))
    args = parser.parse_args()
    try:
        compile_image(args.input, args.context, args.out, args.native_bin)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Atlas compile error: {error}")


if __name__ == "__main__":
    main()
