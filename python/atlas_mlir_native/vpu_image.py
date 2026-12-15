"""Standalone Atlas VPU images from family sequences.

Tile j of a launch reads input slots j * len(row.inputs) + i and writes output slot j, using column halves.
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

import numpy as np

from .families import BINARY_KINDS, REDUCE_KINDS, UNARY_KINDS, reduction_params

STATE, BF16 = "!atlas.virtual_state", "!atlas.virtual_bf16"
SLOT = "!atlas.virtual_spill"
LANES, TILE, REG_WORDS = 32, 1024, 256
LOW, HIGH = 0xFFFF, 0x7FFF


def _constant(bits):
    return f"k{bits:04x}"


def reduce(kind, source):
    if kind not in REDUCE_KINDS:
        raise ValueError("invalid VPU reduction")
    return f'"atlas.virtual_vpu_reduce"({source}) {{kind = "{kind}"}} : ({BF16}) -> {BF16}'


def _pointwise(kind, args):
    if kind in BINARY_KINDS:
        return f'"atlas.virtual_vpu_binary"({args[0]}, {args[1]}) {{kind = "{kind}"}} : ({BF16}, {BF16}) -> {BF16}'
    if kind in UNARY_KINDS:
        return f'"atlas.virtual_vpu_unary"({args[0]}) {{kind = "{kind}"}} : ({BF16}) -> {BF16}'
    raise ValueError(f"unsupported pointwise VPU step {kind}")


def _module(lines, input_base, output_base, output_bytes=None):
    spans = (f"atlas.input_dram_bytes = {output_base - input_base} : i64, "
             f"atlas.output_dram_bytes = {output_bytes} : i64, ") if output_bytes else ""
    body = "\n".join("    " + line for line in lines)
    return (f"module {{\n  func.func @forward() -> {STATE} attributes {{atlas.input_dram_base = {input_base} : i64, "
            f"{spans}atlas.output_dram_base = {output_base} : i64}} {{\n{body}\n  }}\n}}\n")


def virtual_program(row, tiles, input_base, output_base):
    """Virtual Atlas MLIR for a pointwise row."""
    if tiles < 1:
        raise ValueError("a VPU launch processes at least one tile")
    if row.plan or not row.sequence:
        raise ValueError("pointwise launch requires a pointwise sequence")
    sequence = row.sequence
    count = len(row.inputs)
    lines = ['%s0 = "atlas.virtual_start"() : () -> ' + STATE]
    constants = sorted({operand for _, _, operands in sequence for operand in operands
                        if isinstance(operand, int)})
    for bits in constants:
        lines.append(f'%{_constant(bits)} = "atlas.virtual_vpu_splat"() {{bits = {bits} : i32}} : () -> {BF16}')
    state = "s0"
    for tile in range(tiles):
        env = {}
        for position, name in enumerate(row.inputs):
            value, nxt = f"t{tile}{name}", f"s{tile}i{position}"
            lines.append(f'%{nxt}, %{value} = "atlas.virtual_input_bf16"(%{state}) '
                         f'{{index = {tile * count + position} : i32}} : ({STATE}) -> ({STATE}, {BF16})')
            env[name], state = value, nxt
        for result, kind, operands in sequence:
            name = env[result] = f"t{tile}{result}"
            names = [f"%{_constant(op)}" if isinstance(op, int) else f"%{env[op]}"
                     for op in operands]
            operation = _pointwise(kind, names)
            lines.append(f"%{name} = {operation}")
        nxt = f"s{tile}o"
        lines.append(f'%{nxt} = "atlas.virtual_output_bf16"(%{state}, %{env[sequence[-1][0]]}) {{index = {tile} : i32}} '
                     f': ({STATE}, {BF16}) -> {STATE}')
        state = nxt
    lines.append(f"return %{state} : {STATE}")
    return _module(lines, input_base, output_base)


def merge_lane(binary, accumulated, value, mask):
    return binary("max", accumulated, binary("min", value, mask))


def handoff_masks():
    return tuple(tuple(HIGH if lane == index else LOW for lane in range(LANES)) for index in range(2))


class TileReduction:
    def __init__(self, builder, row):
        if row.plan != "tile":
            raise ValueError("tile extrema require a flat tile plan")
        self.steps = row.sequence[:4]
        self.operands = row.sequence[4][2]
        self.builder = builder

    def tile(self, tile):
        values = {"x": tile}
        for result, kind, (source, _) in self.steps:
            values[result] = self.builder.value(reduce(kind, values[source]), BF16)
        return tuple(values[name] for name in self.operands)

    def combine(self, accumulated, tile):
        return tuple(self.builder.combine(kind, old, new)
                     for kind, old, new in zip(("min", "max"), accumulated, self.tile(tile), strict=True))

    def handoff(self, state, scratch, extrema, masks):
        (minimum, maximum), (min_mask, max_mask) = extrema, masks
        kept = self.builder.combine("min", minimum, min_mask)
        packed = merge_lane(self.builder.combine, kept, maximum, max_mask)
        state = self.builder.save(state, scratch, packed, BF16)
        b = self.builder
        state, pair = b.op("virtual_slot_load", [state, scratch], [STATE, SLOT], [STATE, "i32"],
                           'kind = "lw", byte_offset = 0 : i32')
        minimum = b.binary("and", pair, b.constant(0x7fff))
        maximum = b.binary("and", b.binary("shr", pair, b.constant(16)), b.constant(0x7fff))
        return state, b.select(minimum, maximum, b.compare("ult", maximum, minimum))


def _score_lanes(width):
    return TILE if width <= LANES else -(-width // LANES) * LANES


class _StagedProgram:
    def __init__(self, row, tiles, width, *, stream=None, keep=None, shared=False, score_base=None):
        self.shared = shared
        self.keep = keep
        self.tiles = tiles
        self.lines = []
        self.serial = 0
        if type(width) is not int or width < 1:
            raise ValueError("staged_row requires a positive logical group width")
        self.width = width
        self.parts = (width + TILE - 1) // TILE
        if tiles < 1 or tiles % self.parts:
            raise ValueError("staged_row launch needs whole logical groups")
        self.inputs = row.inputs
        self.masks = {}
        self.constants = {}
        self.names = self.inputs * tiles
        if shared:
            if self.inputs not in (("x",), ("x", "w")):
                raise ValueError("a streamed row accepts one tensor and an optional feature vector")
            self.names = ("x",) * tiles + self.inputs[1:] * self.parts
        self.tensor_ports = len(self.names)
        self.state = self.value(f'"atlas.virtual_start"() : () -> {STATE}')
        if self.width > LANES:
            self.slot = self.value(f'"atlas.virtual_slot"() {{kind = "raw", words = {REG_WORDS} : i32, '
                                   f'slot_word = -1 : i32, purpose = "scratch"}} : () -> {SLOT}')
        params = reduction_params(row, width)
        self.stream = stream
        if score_base is not None:
            self.score_loop(row, tiles, score_base, params)
        elif stream is None:
            for start in range(0, tiles, self.parts):
                self.group(row, start, params)
        else:
            from .float_virtual import Builder

            self.builder = b = Builder(self.lines)
            b.state = self.state
            masks = self.masks_for(row, width)
            input_count = self.tensor_ports + len(masks)
            if self.shared:
                for index in range(tiles, input_count):
                    slot = f"shared{index}"
                    b.slot(slot)
                    b.save(slot, b.dma_load(b.constant(stream.input_base + index * 2048), 2048))

            def body(_, pointers):
                self.input_pointer, self.output_pointer = pointers
                self.state = b.state
                self.group(row, 0, params)
                b.state = self.state
                stride = self.parts if self.shared else self.parts * len(self.inputs)
                return [b.binary("add", pointers[0], b.constant(stride * 2048)),
                        b.binary("add", pointers[1], b.constant(self.parts * 2048))]
            b.loop("groups", tiles // self.parts,
                   [b.constant(stream.input_base),
                    b.constant(stream.input_base + input_count * 2048)], body)
            self.state = b.state
        self.lines.append(f"return {self.state} : {STATE}")

    @staticmethod
    def masks_for(row, width):
        return _StagedProgram(row, (width + TILE - 1) // TILE, width).masks

    def score_loop(self, row, tiles, base, params):
        from .float_virtual import Builder
        from .scalar_ssa import round_f32_to_bf16

        if row.name != "softmax" or self.parts != 1 or (self.inputs != ("x",) and not self.shared):
            raise ValueError("FP32 entry requires a single-tile softmax row")
        b = Builder(self.lines)
        b.state = self.state
        lanes = _score_lanes(self.width)
        size = lanes * 4
        output = base + tiles * size
        shared = {}
        for name in self.inputs[1:]:
            shared[name] = [b.dma_load(b.constant(output), TILE * 2)]
            output += TILE * 2
        for bits in self.masks_for(row, self.width):
            self.masks[bits] = b.dma_load(b.constant(output), TILE * 2)
            output += TILE * 2
        for slot in ("low", "high", "scores"):
            b.slot(slot)
        b.save("scores", b.splat(0))

        def convert(i, _):
            for half, slot in enumerate(("low", "high")):
                word = b.load(slot, i, 4)
                b.store("scores", (i, half * (TILE // 2)), round_f32_to_bf16(b, word), 2)
            return []

        def group(_, addresses):
            src, dst = addresses
            high = b.binary("add", src, b.constant(size // 2))
            b.save("low", b.dma_load(src, size // 2))
            b.save("high", b.dma_load(high, size // 2))
            b.loop("convert", lanes // 2, [], convert)
            scores = b.restore("scores")
            self.state = b.state
            values = {"x": [scores], **shared}
            result, = self.evaluate(row, values, params)
            b.state = self.state
            address = dst
            if self.keep is not None:
                b.dma_store(dst, values[self.keep][0], TILE * 2)
                address = b.binary("add", dst, b.constant(tiles * TILE * 2))
            b.dma_store(address, result, TILE * 2)
            return [b.binary("add", src, b.constant(size)), b.binary("add", dst, b.constant(TILE * 2))]

        b.loop("rows", tiles, [b.constant(base), b.constant(output)], group)
        self.state = b.state

    def value(self, expression):
        name = f"%v{self.serial}"
        self.serial += 1
        self.lines.append(f"{name} = {expression}")
        return name

    def read(self, index):
        if self.stream is not None:
            b = self.builder
            b.state = self.state
            if self.shared and index >= self.tiles:
                value = b.restore(f"shared{index}")
            elif index >= self.tensor_ports:
                value = b.dma_load(b.constant(self.stream.input_base + index * 2048), 2048)
            else:
                value = b.dma_load(b.binary("add", self.input_pointer, b.constant(index * 2048)), 2048)
            self.state = b.state
            return value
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
            # Pointwise steps can change the tail, including LayerNorm's squared centered values.
            padded = self.pad(tile, live, pad_word, rows=self.width <= LANES)
            partial = self.value(reduce(kind, padded))
            if self.width <= LANES:
                return partial
            halves = []
            for half in range(2):
                diag = self.mask(lambda r, c: r == c and c // (LANES // 2) == half, HIGH, LOW)
                kept = self.binary("min", partial, diag)
                halves.append(self.value(reduce("col_max", kept)))
            gathered = self.splice(*halves)
            chunks = (live + LANES - 1) // LANES
            padded = self.pad(gathered, chunks, pad_word, rows=True)
            partials.append(self.value(reduce(kind, padded)))
        while len(partials) > 1:
            next_stage = []
            for start in range(0, len(partials), LANES):
                group = partials[start:start + LANES]
                lanes = self.constant(LOW)
                for column, part in enumerate(group):
                    keep = self.mask(lambda r, c: c == column, HIGH, LOW)
                    lanes = merge_lane(self.binary, lanes, part, keep)
                lanes = self.pad(lanes, len(group), pad_word, rows=True)
                next_stage.append(self.value(reduce(kind, lanes)))
            partials = next_stage
        return partials[0]

    def group(self, row, base, params):
        def port(index, operand):
            if self.shared:
                return operand * self.tiles + index
            return index * len(self.inputs) + operand

        values = {name: [self.read(port(i, operand)) for i in range(base, base + self.parts)]
                  for operand, name in enumerate(self.inputs)}
        result = self.evaluate(row, values, params)
        if self.keep is not None:
            self.store(values[self.keep], 0)
            base += self.tiles
        self.store(result, base)

    def evaluate(self, row, values, params):
        full_width = set(values)
        values.update({name: [self.constant(bits)] for name, bits in params.items()})
        for result, kind, operands in row.sequence:
            if kind in REDUCE_KINDS:
                source, pad = operands
                tiles = [self.constant(source)] if isinstance(source, int) else values[source]
                values[result] = [self.staged(kind, tiles, pad)] if source in full_width else tiles
                continue
            args = [[self.constant(value)] if isinstance(value, int) else values[value] for value in operands]
            if any(source in full_width for source in operands):
                full_width.add(result)
            size = max(map(len, args))
            values[result] = [self.value(_pointwise(kind, arguments))
                              for arguments in zip(*(arg * size if len(arg) == 1 else arg for arg in args), strict=True)]
        return values[row.sequence[-1][0]]

    def store(self, result, base):
        if len(result) == 1:
            result = result * self.parts
        for index, value in enumerate(result, base):
            if self.stream is not None:
                b = self.builder
                b.state = self.state
                b.dma_store(b.binary("add", self.output_pointer, b.constant(index * 2048)), value, 2048)
                self.state = b.state
                continue
            nxt = f"%sout{index}"
            self.lines.append(f'{nxt} = "atlas.virtual_output_bf16"({self.state}, {value}) '
                              f'{{index = {index} : i32}} : ({STATE}, {BF16}) -> {STATE}')
            self.state = nxt


def ports(row, tiles, geometry):
    """(inputs, outputs) as DRAM slot rows, input slots first, outputs after them."""
    count = len(row.inputs)
    port = dict(dtype="bf16", layout="bf16_column_halves", bytes=geometry.result_bytes)
    base = geometry.input_base
    inputs = [dict(index=i, address=base + i * geometry.result_bytes, **port) for i in range(count * tiles)]
    output_base = base + count * tiles * geometry.result_bytes
    outputs = [dict(index=j, address=output_base + j * geometry.result_bytes, **port) for j in range(tiles)]
    return inputs, outputs


def max_tiles(row, geometry):
    """The most pointwise tiles one launch holds in the TileABI windows."""
    if row.plan or not row.sequence:
        raise ValueError("pointwise launch requires a pointwise sequence")
    return max(0, min(geometry.input_slots // len(row.inputs), geometry.output_slots))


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


def _check_arithmetic(image, inputs, outputs, expected, scratch, *, half_bytes=None):
    from .reference_eval.device import penguin

    model, _ = penguin()
    binary = Path(model.penguin_identity()["binary"])
    words = np.arange(65536, dtype="<u2").tobytes()
    width = sum(port["bytes"] for port in inputs)
    input_kind, input_at = model.bus_target(inputs[0]["address"], width)
    output_kind, output_at = model.bus_target(outputs[0]["address"], width)

    step = width // 2 if half_bytes else width

    def sweep(start, **initial_state):
        block = words[start:start + step].ljust(step, b"\0")
        if half_bytes:
            high = np.frombuffer(block, dtype="u1").reshape(-1, half_bytes)
            low = np.bitwise_not(high)
            block = np.concatenate((low, high), axis=1).tobytes()
        memory = {input_kind: [(input_at, block)],
                  f"dump_{output_kind}": [(output_at, width)]}
        run = model.run_program(
            image, scratch=scratch, binary=binary, interlocked=True, timeout=60, **memory, **initial_state,
        )
        result, = getattr(run, output_kind)
        if not run.halted or run.halt not in ("ebreak", "ecall") or len(result) != width:
            raise ValueError(f"VPU arithmetic sweep failed at word {start // 2:#06x}: {run.stop}, {run.error}")
        if half_bytes:
            rows = np.frombuffer(result, dtype="u1").reshape(-1, 2 * half_bytes)
            if not np.array_equal(rows[:, half_bytes:], low):
                raise ValueError("half rotation changed copied BF16 words")
            return rows[:, :half_bytes].tobytes()
        return result

    alternate_start = (0x3f80 * 2 // step) * step
    digest = sha256()
    for start in range(0, len(words), step):
        result = sweep(start)
        digest.update(result[:len(words) - start])
        if start == alternate_start:
            baseline = result
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"VPU arithmetic digest mismatch: expected {expected}, got {actual}")
    if sweep(alternate_start, register_seed=model.REGISTER_SEED ^ 0xff, vmem_fill=model.VMEM_FILL ^ 0xff) != baseline:
        raise ValueError(f"VPU arithmetic depends on the initial model state at word {alternate_start // 2:#06x}")
    return actual



def compile_image(row, tiles, design, geometry, binaries, out):
    """Compile a standalone pointwise program."""
    if not 1 <= tiles <= geometry.output_slots:
        raise ValueError(f"{tiles} tiles do not fit one VPU launch's TileABI windows")
    inputs, outputs = ports(row, tiles, geometry)
    source = virtual_program(row, tiles, geometry.input_base, outputs[0]["address"])
    return _compile_image(row, tiles, source, inputs, outputs, design, geometry, binaries, out)


def staged_tile_limit(row, width, geometry, *, f32_input=False):
    parts = (width + TILE - 1) // TILE
    masks = len(_StagedProgram(row, parts, width).masks)
    slots = min((geometry.input_slots - masks) // len(row.inputs), geometry.output_slots)
    if f32_input:
        from .limits import functional_instruction_limit

        lanes = _score_lanes(width)
        # Allow space for the counted scalar loop. Admission proves the emitted instruction bound.
        slots = min(slots, (geometry.input_slots - masks) * geometry.result_bytes // (4 * lanes),
                    functional_instruction_limit() // (32 * lanes + 256))
    return slots // parts * parts


def compile_staged_image(row, tiles, design, geometry, binaries, out, *, group_width, stream=False, keep=None, f32_input=False):
    """Compile a staged reduction with optional FP32 score input."""
    if row.plan != "staged_row":
        raise ValueError("staged compilation requires a staged_row sequence")
    if tiles < 1 or (not stream and (tiles > geometry.output_slots or keep is not None)):
        raise ValueError(f"{tiles} tiles do not fit one VPU launch's TileABI windows")
    staged = _StagedProgram(row, tiles, group_width, stream=geometry if stream else None, keep=keep,
                            shared=stream, score_base=geometry.input_base if f32_input else None)
    port = dict(dtype="bf16", layout="bf16_column_halves", bytes=geometry.result_bytes)
    data = dict(dtype="f32", layout="f32_column_halves", bytes=4 * _score_lanes(group_width)) if f32_input else port
    inputs = []
    base = geometry.input_base
    for name in staged.names:
        spec = data if name == "x" else port
        inputs.append(dict(index=len(inputs), address=base, operand=name, **spec))
        base += spec["bytes"]
    for mask in staged.masks:
        index = len(inputs)
        inputs.append(dict(index=index, address=base, bf16_row_major=mask.hex(), **port))
        base += geometry.result_bytes
    if not stream and base - geometry.input_base > geometry.input_slots * geometry.result_bytes:
        raise ValueError("staged inputs exceed the TileABI window")
    count = tiles * (2 if keep is not None else 1)
    outputs = [dict(index=i, address=base + i * geometry.result_bytes, **port) for i in range(count)]
    source = _module(staged.lines, inputs[0]["address"], base, count * geometry.result_bytes if f32_input else None)
    if stream and not f32_input:
        source = _output_bytes(source, count)
    return _compile_image(row, tiles, source, inputs, outputs, design, geometry, binaries, out, windowed=not stream)


def _compile_image(row, tiles, source, inputs, outputs, design, geometry, binaries, out, *, windowed=True):
    if windowed and len(inputs) > geometry.input_slots:
        raise ValueError(f"{len(inputs)} input tiles do not fit one VPU launch's TileABI windows")
    out = Path(out)
    image, words, counts = compile_virtual(source, design, geometry, binaries, out)
    from .device_image import image_passes

    passes = [name.partition("=")[0] for name in sum(image_passes(_policy()), [])] + ["convert-atlas-to-llvm"]
    record = dict(schema="atlas.vpu.compile.v1", sequence=[list(step) for step in row.sequence], tiles=tiles,
                  inputs=inputs, outputs=outputs, passes=passes, word_count=len(words),
                  sha256=sha256(image).hexdigest(), instruction_counts=counts)
    if row.arithmetic_sha256:
        record["arithmetic_sha256"] = _check_arithmetic(image, inputs, outputs, row.arithmetic_sha256, out)
    (out / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
    return bytes(image), (inputs, outputs)


def _policy():
    from atlas_mlir.toolchain import data_root
    from .device_image import load_policy

    return load_policy(data_root())


def compile_virtual(source, design, geometry, binaries, out, *, mapping=None, products=None):
    out = Path(out)
    out.mkdir(parents=True)
    (out / "virtual.mlir").write_text(source)
    from .device_image import virtual_to_image

    opt, emit = (Path(binaries).resolve() / name for name in ("atlas-opt", "atlas-emit"))

    def lower(src, dest, names):
        subprocess.run([opt, *(f"--{name}" for name in names), src, "-o", dest], cwd=out, check=True)

    image, words, counts, _ = virtual_to_image(out, lower, emit, design, _policy(), products or {}, geometry,
                                               _tool_module("check_dma_ring").check_binary,
                                               _tool_module("check_delay_floors").check_image, mapping=mapping)
    return bytes(image), words, counts


def compile_stream_image(row, tiles, design, geometry, binaries, out, *, group_width=None):
    """DMA through private staging, with the unchanged body in a counted loop.

    The DDR planner alone selects this image, after proving the windowed image.
    The shared gate still proves IMEM, dynamic instructions and every DMA port.
    """
    if group_width is not None:
        staged = _StagedProgram(row, tiles, group_width, stream=geometry)
        port = dict(dtype="bf16", layout="bf16_column_halves", bytes=geometry.result_bytes)
        inputs = [dict(index=i, address=geometry.input_base + i * 2048, operand=name, **port)
                  for i, name in enumerate(row.inputs * tiles)]
        for mask in staged.masks:
            i = len(inputs)
            inputs.append(dict(index=i, address=geometry.input_base + i * 2048,
                               bf16_row_major=mask.hex(), **port))
        base = geometry.input_base + len(inputs) * 2048
        outputs = [dict(index=i, address=base + i * 2048, **port) for i in range(tiles)]
        source = _output_bytes(_module(staged.lines, geometry.input_base, base), tiles)
    else:
        source, (inputs, outputs) = stream_source(row, tiles, geometry)
    return _compile_image(row, tiles, source, inputs, outputs, design, geometry, binaries, out, windowed=False)


def stream_source(row, tiles, geometry, slots=None):
    """The streamed program at `slots` (inputs, outputs), by default `ports`.

    Each operand advances by one common tile stride and outputs are dense tiles.
    """
    from .float_virtual import Builder

    if row.plan or not row.sequence:
        raise ValueError("VPU stream requires a BF16 pointwise sequence")
    if tiles < 1:
        raise ValueError("a VPU stream needs at least one tile")
    inputs, outputs = slots or ports(row, tiles, geometry)
    count = len(row.inputs)
    firsts = [slot["address"] for slot in inputs[:count]]
    stride = count * 2048 if tiles == 1 or len(inputs) <= count else inputs[count]["address"] - firsts[0]
    if (len(inputs) != count * tiles or len(outputs) != tiles
            or any(slot["address"] != firsts[n % count] + n // count * stride for n, slot in enumerate(inputs))
            or any(slot["address"] != outputs[0]["address"] + j * 2048 for j, slot in enumerate(outputs))):
        raise ValueError("VPU stream slots need one operand stride and dense output tiles")
    base = min(firsts)
    lines = ['%start = "atlas.virtual_start"() : () -> ' + STATE]
    b = Builder(lines)
    def body(_, pointers):
        env = {name: b.dma_load(b.binary("add", pointers[0], b.constant(first - base)), 2048)
               for first, name in zip(firsts, row.inputs)}
        for result, kind, operands in row.sequence:
            names = [b.splat(op) if isinstance(op, int) else env[op] for op in operands]
            env[result] = b.value(_pointwise(kind, names))
        b.dma_store(pointers[1], env[row.sequence[-1][0]], 2048)
        return [b.binary("add", pointers[0], b.constant(stride)), b.binary("add", pointers[1], b.constant(2048))]
    b.loop("tiles", tiles, [b.constant(base), b.constant(outputs[0]["address"])], body)
    lines.append(f"return {b.state} : {STATE}")
    return _output_bytes(_module(lines, base, outputs[0]["address"]), tiles), (inputs, outputs)


def _output_bytes(source, tiles):
    return source.replace("attributes {", f"attributes {{atlas.output_dram_bytes = {tiles * 2048} : i64, ", 1)
