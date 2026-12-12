"""Standalone Atlas VPU images from family sequences.

Tile j of a launch reads input slots j * arity + i and writes output slot j, all in one BF16 tile layout.
"""
from __future__ import annotations

from functools import cache
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys

from .families import BINARY_KINDS, REDUCE_KINDS, UNARY_KINDS, Family, arity, check_sequence

STATE, BF16 = "!atlas.virtual_state", "!atlas.virtual_bf16"
SLOT = "!atlas.virtual_spill"
LANES, TILE, REG_WORDS = 32, 1024, 256
LOW, HIGH = 0xFFFF, 0x7FFF


def _constant(bits):
    return f"k{bits:04x}"


def reduce(kind, source, pad, group):
    if kind not in REDUCE_KINDS or type(pad) is not int or not 0 <= pad <= 0xFFFF or group < 1:
        raise ValueError("invalid VPU reduction")
    return f'"atlas.virtual_vpu_reduce"({source}) {{kind = "{kind}"}} : ({BF16}) -> {BF16}'


def _pointwise(kind, args):
    if kind in BINARY_KINDS:
        return f'"atlas.virtual_vpu_binary"({args[0]}, {args[1]}) {{kind = "{kind}"}} : ({BF16}, {BF16}) -> {BF16}'
    if kind in UNARY_KINDS:
        return f'"atlas.virtual_vpu_unary"({args[0]}) {{kind = "{kind}"}} : ({BF16}) -> {BF16}'
    raise ValueError(f"unsupported pointwise VPU step {kind}")


def _module(lines, input_base, output_base):
    body = "\n".join("    " + line for line in lines)
    return (f"module {{\n  func.func @forward() -> {STATE} attributes {{atlas.input_dram_base = {input_base} : i64, "
            f"atlas.output_dram_base = {output_base} : i64}} {{\n{body}\n  }}\n}}\n")


def virtual_program(sequence, tiles, input_base, output_base, *, group_width=None, inputs=("x", "w", "b"), params=None):
    """Virtual Atlas MLIR for `tiles` tiles of `sequence`."""
    check_sequence(sequence)
    if tiles < 1:
        raise ValueError("a VPU launch processes at least one tile")
    if isinstance(sequence, Family):
        if sequence.plan == "staged_row":
            staged = _StagedProgram(sequence, tiles, group_width, inputs, params)
            return _module(staged.lines, input_base, output_base)
        sequence = sequence.sequence
    count = arity(sequence)
    lines = ['%s0 = "atlas.virtual_start"() : () -> ' + STATE]
    constants = sorted({operand for _, kind, operands in sequence for operand in (operands[:1] if kind in REDUCE_KINDS else operands)
                        if isinstance(operand, int)})
    for bits in constants:
        lines.append(f'%{_constant(bits)} = "atlas.virtual_vpu_splat"() {{bits = {bits} : i32}} : () -> {BF16}')
    state = "s0"
    for tile in range(tiles):
        env = {}
        for position, name in enumerate(("x", "w")[:count]):
            value, nxt = f"t{tile}{name}", f"s{tile}i{position}"
            lines.append(f'%{nxt}, %{value} = "atlas.virtual_input_bf16"(%{state}) '
                         f'{{index = {tile * count + position} : i32}} : ({STATE}) -> ({STATE}, {BF16})')
            env[name], state = value, nxt
        for result, kind, operands in sequence:
            name = env[result] = f"t{tile}{result}"
            names = [f"%{_constant(op)}" if isinstance(op, int) else f"%{env[op]}"
                     for op in (operands[:1] if kind in REDUCE_KINDS else operands)]
            operation = reduce(kind, names[0], operands[1], TILE) if kind in REDUCE_KINDS else _pointwise(kind, names)
            lines.append(f"%{name} = {operation}")
        nxt = f"s{tile}o"
        lines.append(f'%{nxt} = "atlas.virtual_output_bf16"(%{state}, %{env[sequence[-1][0]]}) {{index = {tile} : i32}} '
                     f': ({STATE}, {BF16}) -> {STATE}')
        state = nxt
    lines.append(f"return %{state} : {STATE}")
    return _module(lines, input_base, output_base)


class _StagedProgram:
    def __init__(self, row, tiles, width, inputs, params):
        self.lines = []
        self.serial = 0
        if type(width) is not int or width < 1:
            raise ValueError("staged_row requires a positive logical group width")
        self.width = width
        self.parts = (width + TILE - 1) // TILE
        if tiles < 1 or tiles % self.parts:
            raise ValueError("staged_row launch needs whole logical groups")
        self.inputs = tuple(name for name in ("x", "w", "b") if name in inputs and any(
            name in operands for _, _, operands in row.sequence))
        if "x" not in self.inputs:
            raise ValueError("staged_row requires x")
        self.masks = {}
        self.constants = {}
        self.tensor_ports = len(self.inputs) * tiles
        self.state = self.value(f'"atlas.virtual_start"() : () -> {STATE}')
        if self.width > LANES:
            self.slot = self.value(f'"atlas.virtual_slot"() {{kind = "raw", words = {REG_WORDS} : i32, '
                                   f'slot_word = -1 : i32, purpose = "scratch"}} : () -> {SLOT}')
        params = {} if params is None else dict(params)
        if "inv_n" in row.params:
            word, = struct.unpack("<I", struct.pack("<f", 1.0 / width))
            params["inv_n"] = (word + 0x7FFF + ((word >> 16) & 1)) >> 16
        if set(params) != set(row.params) or any(type(bits) is not int or not 0 <= bits <= 0xFFFF
                                                 for bits in params.values()):
            raise ValueError("staged_row requires resolved BF16 parameters")
        for start in range(0, tiles, self.parts):
            self.group(row, start, params)
        self.lines.append(f"return {self.state} : {STATE}")

    def value(self, expression):
        name = f"%v{self.serial}"
        self.serial += 1
        self.lines.append(f"{name} = {expression}")
        return name

    def read(self, index):
        state, value = f"%s{self.serial}", f"%v{self.serial}"
        self.serial += 1
        self.lines.append(f'{state}, {value} = "atlas.virtual_input_bf16"({self.state}) '
                          f'{{index = {index} : i32}} : ({STATE}) -> ({STATE}, {BF16})')
        self.state = state
        return value

    def constant(self, bits):
        if bits not in self.constants:
            self.constants[bits] = self.value(f'"atlas.virtual_vpu_splat"() {{bits = {bits} : i32}} : () -> {BF16}')
        return self.constants[bits]

    def mask(self, predicate, kept, dropped):
        bits = struct.pack("<1024H", *(kept if predicate(r, c) else dropped for r in range(LANES) for c in range(LANES)))
        if bits not in self.masks:
            self.masks[bits] = self.read(self.tensor_ports + len(self.masks))
        return self.masks[bits]

    def binary(self, kind, left, right):
        return self.value(_pointwise(kind, (left, right)))

    def pad(self, source, live, pad_word, *, rows):
        if live == (LANES if rows else TILE):
            return source
        predicate = (lambda r, c: c < live) if rows else (lambda r, c: r * LANES + c < live)
        kept = self.binary("min", source, self.mask(predicate, HIGH, LOW))
        return self.binary("max", kept, self.mask(predicate, LOW, pad_word))

    def splice(self, left, right):
        state, value = f"%s{self.serial}", f"%v{self.serial}"
        self.serial += 1
        self.lines.append(f'{state}, {value} = "atlas.virtual_bf16_splice"({self.state}, {self.slot}, {left}, {right}) '
                          f': ({STATE}, {SLOT}, {BF16}, {BF16}) -> ({STATE}, {BF16})')
        self.state = state
        return value

    def staged(self, kind, tiles, pad_word):
        if self.width == 1:
            return tiles[0]
        partials = []
        for index, tile in enumerate(tiles):
            live = min(TILE, self.width - index * TILE)
            padded = self.pad(tile, live, pad_word, rows=self.width <= LANES)
            partial = self.value(reduce(kind, padded, pad_word, live))
            if self.width <= LANES:
                return partial
            halves = []
            for half in range(2):
                diag = self.mask(lambda r, c: r == c and c // (LANES // 2) == half, HIGH, LOW)
                kept = self.binary("min", partial, diag)
                halves.append(self.value(reduce("col_max", kept, LOW, live)))
            gathered = self.splice(*halves)
            chunks = (live + LANES - 1) // LANES
            padded = self.pad(gathered, chunks, pad_word, rows=True)
            partials.append(self.value(reduce(kind, padded, pad_word, chunks)))
        while len(partials) > 1:
            next_stage = []
            for start in range(0, len(partials), LANES):
                group = partials[start:start + LANES]
                lanes = self.constant(LOW)
                for column, part in enumerate(group):
                    keep = self.mask(lambda r, c: c == column, HIGH, LOW)
                    lanes = self.binary("max", lanes, self.binary("min", part, keep))
                lanes = self.pad(lanes, len(group), pad_word, rows=True)
                next_stage.append(self.value(reduce(kind, lanes, pad_word, len(group))))
            partials = next_stage
        return partials[0]

    def group(self, row, base, params):
        values = {name: [self.read(index * len(self.inputs) + operand) for index in range(base, base + self.parts)]
                  for operand, name in enumerate(self.inputs)}
        full_width = set(values)
        values.update({name: [self.constant(bits)] for name, bits in params.items()})
        for result, kind, operands in row.sequence:
            if kind in REDUCE_KINDS:
                source, pad = operands
                tiles = [self.constant(source)] if isinstance(source, int) else values[source]
                values[result] = [self.staged(kind, tiles, pad)] if source in full_width else tiles
                continue
            args = [[self.constant(value)] if isinstance(value, int) else values.get(value) for value in operands]
            if any(source in full_width for source in operands):
                full_width.add(result)
            if kind in BINARY_KINDS and any(operand is None for operand in args):
                values[result], = [operand for operand in args if operand is not None]
                continue
            size = max(map(len, args))
            values[result] = [self.value(_pointwise(kind, arguments))
                              for arguments in zip(*(arg * size if len(arg) == 1 else arg for arg in args), strict=True)]
        result = values[row.sequence[-1][0]]
        if len(result) == 1:
            result = result * self.parts
        for index, value in enumerate(result, base):
            nxt = f"%sout{index}"
            self.lines.append(f'{nxt} = "atlas.virtual_output_bf16"({self.state}, {value}) '
                              f'{{index = {index} : i32}} : ({STATE}, {BF16}) -> {STATE}')
            self.state = nxt


def ports(sequence, tiles, geometry):
    """(inputs, outputs) as DRAM slot rows, input slots first, outputs after them."""
    count = arity(sequence.sequence if isinstance(sequence, Family) else sequence)
    port = dict(dtype="bf16", layout="bf16_column_halves", bytes=geometry.result_bytes)
    base = geometry.input_base
    inputs = [dict(index=i, address=base + i * geometry.result_bytes, **port) for i in range(count * tiles)]
    output_base = base + count * tiles * geometry.result_bytes
    outputs = [dict(index=j, address=output_base + j * geometry.result_bytes, **port) for j in range(tiles)]
    return inputs, outputs


def max_tiles(sequence, geometry, *, group_width=None, inputs=("x", "w", "b"), params=None):
    """The most whole tiles one launch holds in the TileABI windows."""
    if isinstance(sequence, Family) and sequence.plan == "staged_row":
        check_sequence(sequence)
        if type(group_width) is not int or group_width < 1:
            raise ValueError("staged_row requires a positive logical group width")
        parts = (group_width + TILE - 1) // TILE
        if parts > min(geometry.input_slots, geometry.output_slots):
            return 0
        plan = _StagedProgram(sequence, parts, group_width, inputs, params)
        available = min((geometry.input_slots - len(plan.masks)) // len(plan.inputs), geometry.output_slots)
        return max(0, available // parts * parts)
    count = arity(sequence.sequence if isinstance(sequence, Family) else sequence)
    return max(0, min(geometry.input_slots // count, geometry.output_slots))


@cache
def _tool_module(name):
    """A checker script in the toolchain's tools/, loaded once per process with tools/ importable for its siblings."""
    from atlas_mlir.toolchain import tool

    path = tool(f"{name}.py")
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(f"atlas_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def compile_image(sequence, tiles, design, geometry, binaries, out, *, group_width=None, inputs=("x", "w", "b"), params=None):
    """Compile a standalone VPU program into `out`; return (image bytes, (inputs, outputs))."""
    if not 1 <= tiles <= geometry.output_slots:
        raise ValueError(f"{tiles} tiles do not fit one VPU launch's TileABI windows")
    if isinstance(sequence, Family) and sequence.plan == "staged_row":
        check_sequence(sequence)
        staged = _StagedProgram(sequence, tiles, group_width, inputs, params)
        port = dict(dtype="bf16", layout="bf16_column_halves", bytes=geometry.result_bytes)
        names = staged.inputs * tiles
        inputs = [dict(index=i, address=geometry.input_base + i * geometry.result_bytes, operand=name, **port)
                  for i, name in enumerate(names)]
        for mask in staged.masks:
            index = len(inputs)
            inputs.append(dict(index=index, address=geometry.input_base + index * geometry.result_bytes,
                               bf16_row_major=mask.hex(), **port))
        base = geometry.input_base + len(inputs) * geometry.result_bytes
        outputs = [dict(index=i, address=base + i * geometry.result_bytes, **port) for i in range(tiles)]
        source = _module(staged.lines, inputs[0]["address"], base)
    else:
        inputs, outputs = ports(sequence, tiles, geometry)
        source = virtual_program(sequence, tiles, inputs[0]["address"], outputs[0]["address"])
    if len(inputs) > geometry.input_slots:
        raise ValueError(f"{len(inputs)} input tiles do not fit one VPU launch's TileABI windows")
    out = Path(out)
    out.mkdir(parents=True)
    (out / "virtual.mlir").write_text(source)
    from atlas_mlir.toolchain import data_root
    from .device_image import load_policy, virtual_to_image

    opt, emit = (Path(binaries).resolve() / name for name in ("atlas-opt", "atlas-emit"))
    passes = []

    def lower(src, dest, names):
        subprocess.run([opt, *(f"--{name}" for name in names), src, "-o", dest], cwd=out, check=True)
        passes.extend(name.partition("=")[0] for name in names)

    image, words, counts = virtual_to_image(out, lower, emit, design, [p.name for p in load_policy(data_root()).passes], {}, geometry,
                                            _tool_module("check_dma_ring").check_binary,
                                            _tool_module("check_delay_floors").check_image)
    steps = sequence.sequence if isinstance(sequence, Family) else sequence
    record = dict(schema="atlas.vpu.compile.v1", sequence=[list(step) for step in steps], tiles=tiles,
                  inputs=inputs, outputs=outputs, passes=passes, word_count=len(words),
                  sha256=sha256(image).hexdigest(), instruction_counts=counts)
    (out / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
    return bytes(image), (inputs, outputs)
