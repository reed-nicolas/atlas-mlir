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
from merlin.compiler.interface.tiles import SCALED, configuration, verify_tile
from merlin.contracts import load_design
from merlin.contracts.machine import isa_digest
from merlin.oot.repository import hooks, manifest

ROOT = Path(__file__).resolve().parents[1]


sys.path.insert(0, str(ROOT / "python"))
from atlas_mlir_native import authored_quantize, fp32_image
from atlas_mlir_native.contracts import contract_design
from atlas_mlir_native.device_image import load_policy, virtual_to_image
from atlas_mlir_native.families import FP32_ADD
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
    entry = list(module.ops)
    units = module.attributes.get("merlin_iface.units")
    if (len(entry) != 1 or op_name(entry[0]) != "func.func" or "merlin_iface.program" not in module.attributes
            or units is None or getattr(units.data.get("atlas"), "data", None) != design.sha256):
        raise ValueError("input must be one stamped merlin_iface entry pinned to the selected Atlas design")
    tiles = [op for op in module.walk() if op_name(op) in ("merlin_iface.tile", SCALED)]
    if not tiles:
        raise ValueError("input has no placed tile contractions")
    implemented = manifest.load(ROOT).tile_mappings
    for tile in tiles:
        verify_tile(tile, design)
        if tile.attributes["mapping"].data not in implemented:
            raise ValueError("the tile selects a mapping this compiler does not implement")
    bound = [tile for tile in tiles if op_name(tile) == SCALED or design.is_map(tile.attributes["mapping"].data)]
    if bound and (len(tiles) != 1 or contract_design(design).sha256 != design.sha256):
        raise ValueError("a bound contract compiles alone under the Atlas contract declarations")
    if bound:
        block = entry[0].body.block
        if (module.attributes["merlin_iface.program"].data != entry[0].sym_name.data
                or list(bound[0].operands) != list(block.args)
                or list(block.last_op.operands) != list(bound[0].results)):
            raise ValueError("a bound contract requires its canonical entry: the stamped symbol and its arguments and "
                             "results in declared order")
    policy = load_policy(ROOT)
    if context.get("knobs", {}) != policy.knob_values():
        raise ValueError("unsupported OOT knob selection")
    recipe = context.get("quantization")
    if recipe:
        body = recipe.get("recipe", recipe)
        pins = ("design_sha256", "contract_sha256", "mapping")
        if any(body.get(pin) != tile.attributes[pin].data for tile in tiles for pin in pins):
            raise ValueError("quantization recipe and tile program select different contracts")
    errors = hooks.admit_recipe(policy.schemes, recipe)
    if errors:
        raise ValueError("; ".join(errors))
    products = Counter()
    for tile in tiles:
        mapping = design.software["mappings"][tile.attributes["mapping"].data]
        if design.is_map(tile.attributes["mapping"].data):
            continue
        roles = {stage["role"]: stage["instruction"] for stage in mapping["stages"]}
        for role in ("first_product", "next_product"):
            products.setdefault(roles[role], 0)
        products[roles["next_product" if len(tile.operands) == 3 else "first_product"]] += 1
    return text, design, policy, products, bound[0] if bound else None


def scaled_tile_program(tile):
    """The FP8 contraction of a bound scaled tile; its operand scales and bias are applied after readout."""
    lhs, rhs, result = tile.operands[0].type, tile.operands[2].type, tile.results[0].type
    return (f"module {{\n  func.func @forward(%lhs: {lhs}, %rhs: {rhs}) -> {result} {{\n"
            f'    %0 = "atlas_tile.mxu1_matmul"(%lhs, %rhs) : ({lhs}, {rhs}) -> {result}\n'
            f"    return %0 : {result}\n  }}\n}}\n")


def bias_stage(work, abi, geometry, opt):
    """Compose the BF16 bias add, rounded to nearest even through binary32, after the scaled readout."""
    product, = abi["outputs"]
    size, end = product["bytes"], product["address"] + product["bytes"]
    widths = (2, 2)
    result = dict(index=0, address=end, bytes=size, dtype="bf16", layout=product["layout"])
    status = dict(index=1, address=end + size, bytes=32, dtype="i32", layout="status")
    bias = dict(index=len(abi["inputs"]), address=end + size + 32, bytes=size, dtype="bf16", layout=product["layout"])
    stage = fp32_image.virtual_program(
        FP32_ADD, geometry, size // 2 // fp32_image.tile_lanes(geometry, widths), widths, [product, bias],
        [result, status], narrow=True, attributes=("atlas.contraction_side_frame", "atlas.retain_bf16_accumulators"))

    def body(text, name):
        text = text[text.index("func.func @"):text.rindex("}")]
        return f"func.func @{name}" + text[text.index("("):]

    tile = (work / "virtual.mlir").read_text()
    linked = ('module attributes {atlas.program_entries = ["product", "bias"]} {\n'
              + body(tile, "product") + "\n" + body(stage, "bias") + "\n}\n")
    (work / "linked.mlir").write_text(linked)
    subprocess.run([opt, "--compose-atlas-program", "linked.mlir", "-o", "virtual.mlir"], cwd=work, check=True)
    return dict(abi, inputs=[*abi["inputs"], bias], outputs=[product, result, status])


def quantizer_plan(tile, geometry):
    """The static PACK image of a bound activation quantizer with its declared scale code."""
    code = configuration(tile)["scale_code"]
    shape = tile.operands[0].type.get_shape()
    return authored_quantize.QuantizerImage(shape[0] * shape[1], code - 127, geometry.input_base, code=True)


def compile_image(source: Path, context_path: Path, out: Path, binaries: Path) -> None:
    context = json.loads(context_path.read_text())
    text, design, policy, products, bound = checked_input(source, context)
    geometry = TileABI.selected(design, binaries)
    readout = context.get("atlas_authored_readout")
    load_sides = context.get("atlas_load_sides", 0)
    tile_count = context.get("atlas_tile_count", 1)
    if bound is not None:
        if (readout, load_sides, tile_count) != (None, 0, 1):
            raise ValueError("a bound contract declares its own readout")
        if op_name(bound) == SCALED:
            readout, load_sides = "scale", 1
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
        mapped = bound is not None and design.is_map(bound.attributes["mapping"].data)
        lower("input.mlir", "tile.mlir", ["convert-merlin-input-to-atlas-tile"], ["--allow-unregistered-dialect"])
        contraction = "tile.mlir"
        if mapped:
            plan = quantizer_plan(bound, geometry)
            (work / "virtual.mlir").write_text(authored_quantize.virtual_program(plan))
            inputs, outputs = plan.ports()
            abi_path.write_text(json.dumps({"schema": "atlas.oot.tile-abi.v1", "entry": "forward",
                                            "inputs": inputs, "outputs": list(outputs)}))
        elif bound is not None:
            contraction = "contraction.mlir"
            (work / contraction).write_text(scaled_tile_program(bound))
        options = f"abi-report=abi.json window-base={geometry.input_base}"
        if readout is not None:
            options += f" authored-readout={readout} load-sides={load_sides} tile-count={tile_count}"
        if not mapped:
            lower(contraction, "virtual.mlir", [f"lower-atlas-tile-to-virtual={options}"])
        abi = json.loads(abi_path.read_text())
        input_bytes = (sum(port["bytes"] for port in abi["inputs"]) if readout is not None
                       else len(abi["inputs"]) * geometry.result_bytes)
        # A packed DDR image addresses each operand and result frame by DMA through
        # private staging, so only the image gate's deployment memory bounds it.
        windowed = readout is None and not mapped or context.get("atlas_placement") == "onchip"
        if windowed and (input_bytes > geometry.input_slots * geometry.result_bytes
                         or len(abi["outputs"]) > geometry.output_slots):
            raise ValueError("tile boundary exceeds the selected design and native allocator window")
        if readout in ("scale", "bias", "qk_scale"):
            # Each independent output tile applies its own terminal readout; a
            # streamed image emits its per-tile body once inside the counted loop.
            results = len(abi["outputs"]) // tile_count
            products["VMUL_BF16"] = results
            products["VADD_BF16"] = results * int(readout == "bias")
        if bound is not None and len(bound.operands) == 5:
            abi = bias_stage(work, abi, geometry, opt)
            passes.append("compose-atlas-program")
        abi["geometry"] = asdict(geometry)
        abi_path.write_text(json.dumps(abi, indent=2) + "\n")
        image, words, counts = virtual_to_image(work, lower, emit, design, [p.name for p in policy.passes],
                                                products, geometry, check_binary, check_image)
        if mapped and any(not counts.get(stage["instruction"]) for stage in
                          design.software["mappings"][bound.attributes["mapping"].data]["stages"]):
            raise ValueError("the image omits an instruction its mapping declares")
        record = {
            "schema": "merlin.oot.compile", "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "design_sha256": design.sha256, "passes": passes, "knobs": policy.knob_values(),
            "stages": [{"level": "tile", "ir": "tile.mlir"}, {"level": "isa", "ir": "machine.mlir"},
                       {"level": "llvm", "ir": "llvm.mlir"}],
            "device_image": {"path": "program.bin", "abi": "abi.json", "word_count": len(words),
                             "sha256": hashlib.sha256(image).hexdigest(),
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
