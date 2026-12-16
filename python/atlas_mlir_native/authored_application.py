from collections import defaultdict, namedtuple
from dataclasses import asdict
from hashlib import sha256
from itertools import count
from struct import iter_unpack
import json
import os
import shlex
import subprocess
import textwrap
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from xdsl.dialects.linalg.ops import GenericOp

from merlin.contracts import isa
from merlin.compiler.semantic.target_binding import NativeCompilationError
from merlin.runtime.abi import Param
from merlin.runtime.artifact import llvm_tool, link_input
from merlin.runtime.host_phase import HostProfile
from merlin.runtime.native import rename_phase
from merlin.runtime.static import static_driver
from xdsl.dialects.math import FmaOp

from atlas_mlir.toolchain import data_root

from .authored_host import compile_region
from .authored_readout import EXPONENT_MAX, EXPONENT_MIN, check_bias, check_exponents
from .c_runtime import IMAGE_SECTION, program_array, runtime_headers
from .families import QK_SCALE, bind_vpu_literal, family, source_family, vpu_family
from .imem_residency import choose
from .limits import functional_instruction_limit, host_poll_budget
from .deployment_platform import DDR_ALIGNMENT, PARAMETER_SECTION, WINDOW_SECTION
from .mixed import MixedProgram, _describe, digest
from .mixed_authored import _literals, vpu_match, vpu_operand_maps
from .soc import HOST_STACK_BYTES, SOC, deployment_ddr
from .source_ops import QConv2DOp, QuantizeActOp
from .static_quantize import emit_pack
from . import authored_quantize, authored_weights, dense_alias, exact_float_application, exact_float_device, fp32_image, vpu_image


def _native_object_flags(triple, ops):
    flags = ("-relocation-model=pic",)
    if not any(isinstance(child, FmaOp) for op in ops for child in op.walk()):
        return flags
    try:
        cpu_flags = [line.partition(":")[2].split()
                     for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.partition(":")[0].strip() == "flags"]
    except OSError:
        cpu_flags = []
    if not triple.startswith("x86_64-") or not cpu_flags or not all(
            {"avx", "fma"}.issubset(features) for features in cpu_flags):
        raise ValueError("native authored FMA requires verified x86-64 AVX and FMA support")
    return (*flags, "-mattr=+fma")


def _write(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(value, bytes):
        value = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    from merlin.common.cache import write_artifact

    write_artifact(path, value)
    return digest(path)


def _dtype(value):
    typ = value.type
    return str(typ.element_type), list(typ.get_shape())


def _quantizer_contract(op):
    attrs = _literals(op)
    mode, reduction, rule, code = (attrs.get(key) for key in ("mode", "reduce", "rule", "code_dtype"))
    dtype, shape = _dtype(op.input)
    exponent = attrs.get("static_exp")
    if (rule, code) != ("ref", "uint8") or dtype not in ("bf16", "f32") or any(size <= 0 for size in shape):
        raise ValueError("the Atlas pack requires nonempty BF16 or FP32 reference FP8 operands")
    if mode == "static" and reduction == "tensor" and type(exponent) is int and -127 <= exponent <= 127:
        exponent_shape, groups = [], 1
    elif dtype == "bf16" and mode == "dynamic" and exponent is None and reduction in ("tensor", "head"):
        if reduction == "head" and len(shape) < 2:
            raise ValueError("head-wise quantization requires matrix dimensions")
        exponent_shape = shape[:-2] + [1, 1] if reduction == "head" else []
        groups = prod(exponent_shape)
    else:
        raise ValueError("unsupported Atlas host quantization granularity")
    if _dtype(op.exponent) != ("i32", exponent_shape):
        raise ValueError("quantizer exponent shape disagrees with its reduction")
    return exponent, groups


def _linear_contract(adapter, quantizer, linear):
    q, l = _literals(quantizer), _literals(linear)
    fixed, _ = _quantizer_contract(quantizer)
    if q["reduce"] != "tensor":
        raise ValueError("the bound linear requires one tensor exponent")
    shape = linear.lhs_codes.type.get_shape()
    n, k = linear.rhs_codes.type.get_shape()
    if min(*shape, n) <= 0:
        raise ValueError("the bound contraction requires positive static extents")
    spatial = None
    result = [*shape[:-1], n]
    if isinstance(linear, QConv2DOp):
        batch, height, width = (l.pop(key) for key in ("batch", "out_h", "out_w"))
        spatial = height * width
        result = [batch, n, height, width]
    if l.get("bias") is None:
        l.pop("bias", None)
    result_dtype = "bf16" if l.get("out_dtype") == "bfloat16" else "f32"
    out_dtype = "float32" if result_dtype == "f32" else "bfloat16"
    if (tuple(linear.operands[:2]) != tuple(quantizer.results)
            or _dtype(linear.result) != (result_dtype, result)
            or result_dtype == "f32" and (spatial is not None or linear.bias is not None)
            or _dtype(linear.lhs_exp) != ("i32", [])
            or _dtype(linear.rhs_exp) not in (("i32", []), ("i32", [1]), ("i32", [n, 1]))
            or linear.bias is not None and _dtype(linear.bias) != ("bf16", [n])
            or l != {"out_dtype": out_dtype, "weight_format": "atlas_e4m3"}):
        raise ValueError("the bound linear requires an authored readout and K-invariant exponents")
    by_value = {value: key for key, value in adapter.slots.items()}
    if not all(by_value[value] in adapter.constants for value in linear.operands[2:]):
        raise ValueError("the bound linear requires immutable codes, exponents and bias")
    weight = adapter.constants[by_value[linear.rhs_codes]]
    if ((weight != 0) & ((weight & 0x7f) < 8)).any() or ((weight & 0x7f) == 127).any():
        raise ValueError("the authored weights contain unsupported FP8 codes")
    if fixed is not None:
        check_exponents(fixed + adapter.constants[by_value[linear.rhs_exp]].astype(np.int64))
    if linear.bias is not None:
        check_bias(adapter.constants[by_value[linear.bias]].view(np.uint16))
    return prod(shape[:-1]), n, k, spatial


def _tile_ports(abi, geometry, panels, seeded, readout, load_sides=0, count=1, rows=1, stream_sides=False,
                shared_activations=False):
    inputs, outputs = abi["inputs"], abi["outputs"]
    fp8 = ("fp8_e4m3fn", "row_major", geometry.register_bytes)
    bf16 = ("bf16", "bf16_column_halves", geometry.result_bytes)
    sides = {"partial": 0, "scale": 1, "bias": 2, QK_SCALE.name: 1}[readout]
    operands = (rows + 1) * panels
    slots = [slot for slot in range(2) if load_sides & (1 << slot)]
    sides_ports = [("bf16", "channels", geometry.tile_n * 2)] * len(slots)
    if stream_sides:
        shared = rows * panels if shared_activations else 0
        expected_inputs = [fp8] * shared + ([fp8] * (operands - shared) + sides_ports) * count
    else:
        expected_inputs = ([fp8] * operands + [bf16] * int(seeded)) * count + sides_ports
    base = geometry.input_base
    input_rows = []
    for i, port in enumerate(expected_inputs):
        input_rows.append((i, base, *port))
        base += port[2]
    output_rows = [(i, base + i * geometry.result_bytes, *bf16) for i in range(count * rows)]
    if (abi.get("schema") != "atlas.oot.tile-abi.v1" or abi.get("entry") != "forward"
            or abi.get("geometry") != asdict(geometry)
            or [(p["index"], p["address"], p["dtype"], p["layout"], p["bytes"]) for p in inputs]
            != input_rows
            or [(p["index"], p["address"], p["dtype"], p["layout"], p["bytes"]) for p in outputs] != output_rows):
        raise ValueError("Atlas tile image lacks its ordered operand or continuation ABI")
    residency = abi.get("resident_vmem")
    frame = 2 * geometry.result_bytes
    # A streamed image that loads per-tile sides leaves the last tile's resident.
    first_side = (len(expected_inputs) - len(slots) if stream_sides
                  else count * (operands + int(seeded)))
    loads = [dict(slot=slot, address=port[1]) for slot, port in zip(
        slots, input_rows[first_side:first_side + len(slots)], strict=True)]
    if residency != dict(address=SOC.memory_region("atlas_data").base - frame,
                         bytes=frame, reads=sides, loads=loads):
        raise ValueError("Atlas tile image lacks its resident side ABI")
    if rows > 1 or stream_sides:
        return (inputs, tuple(outputs)), residency
    return (inputs, outputs[0] if count == 1 else outputs), residency


def _row_tiles(tiles, panels, readout, masks, count, *, layout_optional=False):
    """Prove one image per side mask computing `count` consecutive independent
    output tiles of one column slice, or return None if the gate refuses one.
    A layout-optional batch exceeds the boundary window, so a linked DDR layout
    overflow may refuse it in favor of a smaller one."""
    from .model_executor import _compile

    selection = tiles.selection
    geometry = selection.geometry

    def build(mask):
        def run(job):
            try:
                _compile(selection.design, geometry, panels, False, job, root=data_root(),
                         onchip=selection.onchip, readout=readout, load_sides=mask, rows=count,
                         mapping=selection.mapping)
            except RuntimeError as error:
                # The OOT compiler reports register and VMEM exhaustion this way.
                # It refuses only this batch size; smaller batches remain eligible.
                raise ValueError(f"Atlas cannot lower {count} independent output tiles: {error}") from error
            root = job / "compiled"
            abi = json.loads((root / "abi.json").read_text())
            raw = (root / "program.bin").read_bytes()
            (inputs, outputs), residency = _tile_ports(abi, geometry, panels, False, readout, mask, rows=count)
            return raw, (inputs, outputs if count > 1 else (outputs,)), False, residency, root
        return run

    keys = {mask: ((panels, False, readout, mask, 1, count), build(mask)) for mask in masks}
    if any(key in tiles.layout_refusals for key, _ in keys.values()):
        return None
    try:
        for key, run in keys.values():
            selection._prove(key, run)
    except (ValueError, subprocess.CalledProcessError):
        return None
    if layout_optional:
        tiles.layout_streams.update(key for key, _ in keys.values())
    return keys


def _search_counts(low, high, limit, admit):
    """Bisect an inclusive interval, then extend it only when its upper bound passes."""
    top = high
    while True:
        while low <= high:
            count = (low + high) // 2
            if admit(count):
                low = count + 1
            else:
                high = count - 1
        if low <= top or top >= limit:
            return low - 1
        top = high = min(max(2 * top, low), limit)


def _row_batches(tiles, k, *, bias, masks, row_tiles):
    """Batch consecutive terminal output tiles of a column slice into one image.

    Only an unseeded reduction in one image qualifies: each tile then resets
    its own accumulation and retains its own output, while the image transfers
    every weight panel and side vector once. The count is the largest the shared
    image gate admits for every side mask. On chip the boundary windows are the
    device memory, so the count also stays within the DMA input window and the
    reduction within one window segment; in DDR the image streams its operands
    past the window, and the gate proves the instruction budget, IMEM, and every
    DMA span against the deployment memory. A reduction the window would split
    into seeded segments then runs whole, from a single tile upward.
    """
    geometry = tiles.selection.geometry
    segments = list(geometry.segments(k))
    whole = len(segments) > 1 and not tiles.selection.onchip
    if not whole and (row_tiles < 2 or len(segments) != 1):
        return None
    panels = -(-k // geometry.tile_k)
    readout = "bias" if bias else "scale"
    side = max(bin(mask).count("1") for mask in masks) * geometry.tile_n * 2
    window = geometry.input_slots * geometry.result_bytes - side
    high = max(1, min(row_tiles, geometry.output_slots, window // (panels * geometry.register_bytes) - 1))
    limit = high if tiles.selection.onchip else row_tiles
    admitted = {}
    if whole:
        if (keys := _row_tiles(tiles, panels, readout, masks, 1, layout_optional=True)) is None:
            return None
        admitted[1] = keys

    def admit(count):
        if (keys := _row_tiles(tiles, panels, readout, masks, count, layout_optional=whole or count > high)) is None:
            return False
        admitted[count] = keys
        return True

    low = _search_counts(2, high, limit, admit)
    if low < 2 and not whole:
        return None
    tail = row_tiles % low
    if tail > 1 and tail not in admitted:
        if (keys := _row_tiles(tiles, panels, readout, masks, tail, layout_optional=whole or tail > high)) is None:
            return None
        admitted[tail] = keys
    return low, admitted


# Layout refusals from every planner share one set; each planner reads only its own key type.
_ColumnKey = namedtuple("_ColumnKey", "panels seeded readout sides count rows")


def _column_image(tiles, panels, readout, mask, count, rows):
    """One image streaming `count` consecutive column slices, each a batch of
    `rows` independent output tiles that loads its own scale and bias."""
    from .column_loop import column_program
    from .model_executor import _compile

    selection = tiles.selection
    geometry = selection.geometry

    def build(job):
        try:
            _compile(selection.design, geometry, panels, False, job, root=data_root(), onchip=selection.onchip,
                     readout=readout, load_sides=mask, tile_count=count, rows=rows, stream_sides=True,
                     shared_activations=True, mapping=selection.mapping)
        except RuntimeError as error:
            raise ValueError(f"Atlas cannot lower {count} column slices of {rows} tiles: {error}") from error
        root = job / "compiled"
        abi = json.loads((root / "abi.json").read_text())
        ports, residency = _tile_ports(abi, geometry, panels, False, readout, mask, count, rows,
                                       stream_sides=True, shared_activations=True)
        raw, root = column_program(selection, root, panels, rows, readout == "bias")
        return raw, ports, False, residency, root

    return _ColumnKey(panels, False, readout, mask, count, rows), build


def _column_streams(tiles, k, *, bias, col_tiles, row_sizes):
    """Stream consecutive column slices of a row batch through one counted image.

    Each slice transfers its own weight panels and side vectors and repeats
    the row batch's unseeded reduction and terminal readout, so every output
    word is computed by the same products and rounding as one row batch. The
    shared image gate checks every row batch size and the column tail at each
    candidate width. A tail of one slice is a row batch that loads
    both sides. Only DDR deployments qualify: on chip the boundary window is
    the device memory. A refusal keeps today's schedule.
    """
    selection = tiles.selection
    if selection.onchip or col_tiles < 2:
        return None
    panels = -(-k // selection.geometry.tile_k)
    readout = "bias" if bias else "scale"
    mask = 1 + 2 * bias
    limit = col_tiles
    for key in tiles.layout_refusals:
        if isinstance(key, _ColumnKey) and key[:4] == (panels, False, readout, mask) and key.rows in row_sizes:
            # Halve a refused group so repeated layout retries shrink geometrically.
            limit = min(limit, key.count // 2)

    def plan(count):
        admitted = {}
        for size in sorted({count, col_tiles % count} - {0}):
            for rows in row_sizes:
                if size == 1:
                    if (keys := _row_tiles(tiles, panels, readout, (mask,), rows)) is None:
                        return None
                    admitted[size, rows] = keys[mask]
                    continue
                key, build = _column_image(tiles, panels, readout, mask, size, rows)
                if not tiles.admits(key, build, layout_optional=True):
                    return None
                admitted[size, rows] = key, build
        return admitted

    if limit < 2:
        return None
    if (admitted := plan(limit)) is not None:
        return limit, admitted
    best, low, high = None, 2, limit - 1
    while low <= high:
        middle = (low + high) // 2
        if (admitted := plan(middle)) is not None:
            best, low = (middle, admitted), middle + 1
        else:
            high = middle - 1
    return best


def _tile_image(tiles, panels, seeded, readout, mask, count=1):
    from .model_executor import _compile

    selection = tiles.selection
    geometry = selection.geometry

    def build(job):
        _compile(selection.design, geometry, panels, seeded, job, root=data_root(), onchip=selection.onchip,
                 readout=readout, load_sides=mask, tile_count=count, stream_sides=count > 1, mapping=selection.mapping)
        root = job / "compiled"
        abi = json.loads((root / "abi.json").read_text())
        raw = (root / "program.bin").read_bytes()
        ports, residency = _tile_ports(abi, geometry, panels, seeded, readout, mask, count, stream_sides=count > 1)
        return raw, ports, False, residency, root

    return (panels, seeded, readout, mask, count), build


def _tiles(tiles, k, *, bias, first_masks, score_scale=False, resident=False):
    segments = list(tiles.selection.geometry.segments(k))
    terminal = QK_SCALE.name if score_scale else "bias" if bias else "scale"

    def image(panels, seeded, readout, mask):
        key, build = _tile_image(tiles, panels, seeded, readout, mask)
        return (tiles.resident(key) if resident else tiles.image(key, build))[0]

    return [
        (panels, {mask: image(panels, seeded, readout, mask) for mask in masks})
        for (panels, seeded), readout, masks in zip(
            segments, ["partial"] * (len(segments) - 1) + [terminal],
            [first_masks] + [(0,)] * (len(segments) - 1), strict=True)
    ]


def _align(size, alignment=64):
    return -(-size // alignment) * alignment


def _imem_policy(design, images, payloads, sequences, capacity):
    digests = [row["sha256"] for row in images]
    words = {digest: [word for word, in iter_unpack("<I", raw)]
             for digest, raw in zip(digests, payloads, strict=True)}
    order = [digests[index] for launches in sequences for index in launches]
    relocatable = {digest: all(isa.decode(design.isa["instructions"], word)[0] not in {"JALR", "AUIPC"}
                               for word in words[digest]) for digest in set(order)}
    policy = choose(order, words, set(), relocatable, capacity)
    if policy:
        policy["copy_words"] = max(entry + len(words[image])
                                   for image, (_, entry) in zip(order, policy["starts"], strict=True))
        policy["calls"] = [[i, [images[index]["path"] for index in launches]]
                           for i, launches in enumerate(sequences) if launches]
    return policy


class DeviceWindowOverflow(ValueError):
    pass


def _layout(adapter, types, tiles, *, sequences, clock, workspace_bytes, calls):
    selection = tiles.selection
    base = selection.geometry.input_base
    onchip, target_memory = selection.onchip, selection.target_memory
    if onchip and target_memory is not None:
        raise ValueError("external DDR profiles require a board deployment")
    memory = SOC.memory_region("atlas_data") if onchip else deployment_ddr({"target_memory": target_memory})[0]
    if base % DDR_ALIGNMENT or (base != memory.base if onchip else not memory.base < base < memory.end):
        raise ValueError("OOT tile ABI lies outside its selected device window")
    scratch = SOC.memory_region("host_scratch")
    host_address = scratch.base if onchip else memory.base
    host_bytes = scratch.capacity_bytes if onchip else base - memory.base
    imem = SOC.memory_region("atlas_imem")
    host = dict(address=host_address, bytes=host_bytes, usable_bytes=host_bytes,
                measurement="measured_sections", declared_reservations=[
                    dict(name="stack", bytes=HOST_STACK_BYTES), dict(name="heap", bytes=0)])
    host_map = dict(imem_address=imem.base, imem_bytes=imem.capacity_bytes,
                    csr_address=SOC.resource("atlas.csr").address)
    window = dict(address=base, bytes=memory.end - base)
    extent = max(port["address"] + port["bytes"] - base
                 for _, _, (_, outputs), _, _ in tiles.values()
                 for port in ((outputs,) if isinstance(outputs, dict) else outputs))
    cursor, allocations = _align(extent), []

    def allocate(name, count, role):
        nonlocal cursor
        row = dict(name=name, bytes=count, address=base + cursor, alignment=64, role=role)
        allocations.append(row)
        cursor = _align(cursor + count)
        return row

    def public(slot, index, role):
        dtype, shape = _dtype(adapter.slots[slot])
        dtype = "bool" if dtype == "i1" else dtype
        row = allocate(f"{role}:{slot}", types[slot].nbytes, f"public_{role}")
        return dict(**row, id=slot, index=index, layout="dense", endianness="little", ownership="caller",
                    type=dict(dtype=dtype, shape=shape, numerical_policy="raw-bit-pattern"))

    workspace = allocate("workspace", workspace_bytes, "application_workspace")
    inputs = [dict(**public(slot, i, "input"), path=f"inputs/input_{i:03d}.bin")
              for i, slot in enumerate(adapter.inputs)]
    outputs = [public(slot, i, "output") for i, slot in enumerate(adapter.returns)]
    params, offsets = bytearray(), {}
    packed = {}
    for slot, value in adapter.constants.items():
        offsets[slot] = len(params)
        if slot in tiles.packed_weights:
            physical = authored_weights.pack(value, selection.geometry)
            packed[slot] = dict(offset=len(params), bytes=len(physical), shape=list(value.shape))
            params.extend(physical)
        else:
            params.extend(value.tobytes(order="C"))
        params.extend(bytes(_align(len(params)) - len(params)))
    parameters = dict(**allocate("parameters", len(params), "immutable_parameters"), path="handoff/parameters.bin",
                      sha256=sha256(params).hexdigest())
    if packed:
        parameters["packed_weights"] = packed
    target = "device scratchpad" if onchip else "DDR window"
    if cursor > window["bytes"]:
        raise DeviceWindowOverflow(f"OOT application exceeds the {target}")
    # Gather table ports use the same read-only parameter bytes as the host bindings.
    tiles.bind_parameters(parameters["address"], offsets)
    _, images, ports, _, residency = zip(*tiles.values(), strict=True)
    reservations, image_rows, plans = [], [], []

    for index, ((image_inputs, image_outputs), raw, sides) in enumerate(zip(ports, images, residency, strict=True)):
        image_outputs = (image_outputs,) if isinstance(image_outputs, dict) else image_outputs
        output_end = max(p["address"] + p["bytes"] for p in image_outputs)
        folder = f"tiles/{index}"
        reservations.extend(dict(name=f"{folder}/{i}", address=p["address"], bytes=p["bytes"])
                            for i, p in enumerate([*image_inputs, *image_outputs]))
        image_rows.append(dict(path=f"{folder}/program.bin", bytes=len(raw), sha256=sha256(raw).hexdigest(),
                               capacity_bytes=imem.capacity_bytes, imem_offset_bytes=0,
                               upload_convention="counted_ensure_loaded"))
        plans.append(dict(schema="atlas.oot.tile-abi.v1", input_addresses=[p["address"] for p in image_inputs],
                          input_payload_bytes=[p["bytes"] for p in image_inputs],
                          output_addresses=[image_outputs[0]["address"]], output_bytes=output_end - image_outputs[0]["address"]))
        if sides is not None:
            plans[-1]["resident_vmem"] = sides
        for port in image_inputs:
            if "weight_descriptor" in port:
                plans[-1]["weight_descriptor"] = dict(address=port["address"], **port["weight_descriptor"])
    image_bytes = sum(_align(row["bytes"], 16) for row in image_rows)
    if cursor + image_bytes > window["bytes"]:
        raise DeviceWindowOverflow(f"OOT application and instruction images exceed the {target}")
    provider = dict(window=window, host_allocation=host, host_map=host_map, allocation_alignment=64,
                    window_section=WINDOW_SECTION, parameter_section=PARAMETER_SECTION, image_section=IMAGE_SECTION,
                    sys_clk_freq_hz=clock, images=image_rows, reservations=reservations)
    imem_policy = _imem_policy(selection.design, image_rows, images, sequences, imem.capacity_bytes // 4)
    if imem_policy:
        provider["imem_residency"] = imem_policy
    bounds = [tiles.bounds.get(key) for key in tiles]
    limit = functional_instruction_limit()
    if any(type(bound) is not int or not 0 < bound <= limit for bound in bounds):
        raise ValueError("placed image lacks a valid launch bound")
    deployment = dict(schema="merlin.onchip_deployment.v1", placement="onchip" if onchip else "oot_fixed_window",
                      host_linker_abi="symbolic_reservations_v1", host_allocation=host, host_map=host_map,
                      inputs=inputs, outputs=outputs, hash_ranges=outputs, allocations=allocations,
                      provider=provider, window=window, parameters=parameters,
                      max_polls=host_poll_budget(max(bounds)),
                      calls=calls,
                      window_required_bytes=cursor, window_image_reserve_bytes=image_bytes)
    if target_memory is not None:
        deployment["target_memory"] = target_memory
    return deployment, plans, workspace, bytes(params), offsets


_SIDE_NAMES = ("tile_scale", "tile_bias")


def _tile_source(geometry, images, ports, vpu, residency, keys):
    rows, cols, width = geometry.tile_m, geometry.tile_n, geometry.tile_k
    contractions = [key[:-1] if key[-1] == "resident" else key
                    for key, standalone in zip(keys, vpu, strict=True) if not standalone]
    stream = max((key[4] * (key[5] if len(key) > 5 else 1) for key in contractions), default=1)
    # Keep the ownership records alive after an idle timeout.
    packed = any(not standalone and key[-1] == "resident" for key, standalone in zip(keys, vpu, strict=True))
    owned_buffers = "\n  atlas_host_buffer weight_buffers[3];" if packed else ""
    count = max((key[4] for key in contractions if len(key) == 5), default=1)
    if count > 1:
        owned_buffers += f"""
  const uint8_t *activation[{count}], *weight[{count}];
  size_t activation_rows[{count}], weight_rows[{count}], origin[{count}];
  uint16_t tile_scale[{count * cols}];"""
    panel = ""
    if not all(vpu):
        panel = f"""static void atlas_panel(uint8_t *dst, const uint8_t *src, size_t stride, size_t offset,
                        size_t active_rows, size_t tile_rows) {{
  const size_t width = {width}u;
  const size_t valid = stride - offset < width ? stride - offset : width;
  if (active_rows < tile_rows || valid < width) memset(dst, 0, tile_rows * width);
  for (size_t row = 0; row < active_rows; ++row)
    memcpy(dst + row * width, src + row * stride + offset, valid);
}}
"""
    parts = [f"""
typedef struct {{
  atlas_host *host;
  atlas_tile_memory_io io;
  size_t polls;
  uint8_t operand[{geometry.register_bytes}];
  uint16_t result[{rows * cols * stream}];{owned_buffers}
}} atlas_authored_context;
{panel}static inline float atlas_float(uint32_t bits) {{
  float result;
  memcpy(&result, &bits, sizeof result);
  return result;
}}
static inline int atlas_scale_admitted(int64_t exponent) {{
  return exponent >= {EXPONENT_MIN} && exponent <= {EXPONENT_MAX};
}}
static inline uint16_t atlas_scale_word(int64_t exponent) {{
  if (exponent >= -126) return (uint16_t)((exponent + 127) << 7);
  return (uint16_t)(1u << (exponent - ({EXPONENT_MIN})));
}}
static inline int atlas_readout_admitted(uint16_t result, uint16_t bias) {{
  const uint16_t magnitude = result & 0x7fffu;
  return magnitude < 0x7f80u &&
         (magnitude < 0x7f7fu || (bias & 0x7fffu) < 0x7b00u || ((result ^ bias) & 0x8000u));
}}
"""]
    for index, ((inputs, outputs), image, standalone, resident, key) in enumerate(
            zip(ports, images, vpu, residency, keys, strict=True)):
        outputs = (outputs,) if isinstance(outputs, dict) else outputs
        symbol = f"tile_image_{index}"
        parts.append(program_array(symbol, image))
        if not standalone and key[-1] == "resident":
            panels, seeded, _, _, _, *row_count = key[:-1]
            parts.append(_row_tile_function(geometry, index, symbol, inputs, outputs, resident, panels,
                                            row_count[0] if row_count else 1, 3, packed=True, seeded=seeded))
            continue
        access = [f"{{{p['address']}u, {p['bytes']}u, ATLAS_HOST_DEVICE_READ}}" for p in inputs]
        access.extend(f"{{{p['address']}u, {p['bytes']}u, ATLAS_HOST_DEVICE_WRITE}}" for p in outputs)
        parts.append(f"static const atlas_host_buffer tile_buffers_{index}[] = {{{', '.join(access)}}};")
        if standalone:
            if key[0] == "cast":
                parts.append(_cast_launch(index, inputs[0], *outputs))
            continue
        panels, seeded, _, _, count = key[:5]
        if len(key) > 5 and count > 1:
            parts.append(_column_tile_function(geometry, index, symbol, inputs, outputs, resident, panels, count,
                                               key[5], len(access)))
            continue
        if len(key) > 5:
            parts.append(_row_tile_function(geometry, index, symbol, inputs, outputs, resident, panels, key[5],
                                            len(access)))
            continue
        if count > 1:
            parts.append(_tile_stream(geometry, index, symbol, inputs, outputs, panels, resident, len(access)))
            continue
        output, = outputs
        calls = []
        for position, port in enumerate(inputs[:2 * panels]):
            operand, count = ("activation", rows) if position % 2 == 0 else ("weight", cols)
            offset = position // 2 * width
            calls.append(f"""  atlas_panel(ctx->operand, {operand}, stride, offset + {offset}u, {operand}_rows, {count}u);
  if (ctx->io.write(ctx->io.context, {port['address']}u, ctx->operand, {port['bytes']}u)) return -2;""")
        if seeded:
            seed = inputs[2 * panels]
            calls.append(f"  if (ctx->io.write(ctx->io.context, {seed['address']}u, (const uint8_t *)ctx->result, {seed['bytes']}u)) return -2;")
        side_args = ""
        for load in resident["loads"]:
            name = _SIDE_NAMES[load["slot"]]
            side_args += f", const uint16_t *{name}"
            calls.append(f"  if (ctx->io.write(ctx->io.context, {load['address']}u, (const uint8_t *){name}, {cols * 2}u)) return -2;")
        parts.append(f"""
static int atlas_tile_{index}(atlas_authored_context *ctx, const uint8_t *activation, const uint8_t *weight,
                             size_t stride, size_t offset, size_t activation_rows, size_t weight_rows{side_args}) {{
{chr(10).join(calls)}
  int status = atlas_host_ensure_loaded(ctx->host, {symbol}, sizeof({symbol}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(access)}u);
  if (!status) status = atlas_host_wait_for_completion(ctx->host, ctx->polls);
  if (status) return status;
  return ctx->io.read(ctx->io.context, {output['address']}u, (uint8_t *)ctx->result, {output['bytes']}u) ? -2 : 0;
}}
""")
    return "\n".join(parts)


def _tile_stream(geometry, index, symbol, inputs, outputs, panels, resident, buffers):
    rows, cols, width = geometry.tile_m, geometry.tile_n, geometry.tile_k
    count = len(outputs)
    stride = inputs[2 * panels + len(resident["loads"])]["address"] - inputs[0]["address"]
    writes = []
    for position, port in enumerate(inputs[:2 * panels]):
        operand, extent = ("activation", rows) if position % 2 == 0 else ("weight", cols)
        writes.append(f"""    atlas_panel(ctx->operand, {operand}[tile], stride, {position // 2 * width}u, {operand}_rows[tile], {extent}u);
    if (ctx->io.write(ctx->io.context, {port['address']}u + tile * {stride}u, ctx->operand, {port['bytes']}u)) return -2;""")
    side_args = ""
    for i, load in enumerate(resident["loads"]):
        port = inputs[2 * panels + i]
        name = _SIDE_NAMES[load["slot"]]
        side_args += f", const uint16_t *{name}"
        writes.append(f"    if (ctx->io.write(ctx->io.context, {port['address']}u + tile * {stride}u, "
                      f"(const uint8_t *)({name} + tile * {cols}u), {cols * 2}u)) return -2;")
    return f"""
static int atlas_tiles_{index}(atlas_authored_context *ctx, const uint8_t *const *activation,
                              const uint8_t *const *weight, size_t stride, const size_t *activation_rows,
                              const size_t *weight_rows{side_args}) {{
  for (size_t tile = 0; tile < {count}u; ++tile) {{
{chr(10).join(writes)}
  }}
  int status = atlas_host_ensure_loaded(ctx->host, {symbol}, sizeof({symbol}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {buffers}u);
  if (!status) status = atlas_host_wait_for_completion(ctx->host, ctx->polls);
  if (status) return status;
  return ctx->io.read(ctx->io.context, {outputs[0]['address']}u, (uint8_t *)ctx->result,
                      {count * outputs[0]['bytes']}u) ? -2 : 0;
}}
"""


def _row_tile_function(geometry, index, symbol, inputs, outputs, resident, panels, count, buffers, *,
                       packed=False, seeded=False):
    rows, cols, width = geometry.tile_m, geometry.tile_n, geometry.tile_k
    calls = [f"  if (activation_rows <= {(count - 1) * rows}u) return -2;"]
    operand_ports = (port for port in inputs if port.get("index", (count + 1) * panels) < (count + 1) * panels)
    for port in operand_ports:
        panel, tile = divmod(port["index"], count + 1)
        if tile < count:
            source = f"activation + {tile * rows}u * stride"
            active = f"activation_rows - {tile * rows}u < {rows}u ? activation_rows - {tile * rows}u : {rows}u"
            calls.append(f"  atlas_panel(ctx->operand, {source}, stride, offset + {panel * width}u, {active}, {rows}u);")
        else:
            calls.append(f"  atlas_panel(ctx->operand, weight, stride, offset + {panel * width}u, weight_rows, {cols}u);")
        calls.append(f"  if (ctx->io.write(ctx->io.context, {port['address']}u, ctx->operand, {port['bytes']}u)) return -2;")
    if seeded:
        seed, = (p for p in inputs if p.get("index") == (count + 1) * panels)
        calls.append(f"  if (ctx->io.write(ctx->io.context, {seed['address']}u, (const uint8_t *)ctx->result, {seed['bytes']}u)) return -2;")
    side_args = ""
    for load in resident["loads"]:
        name = _SIDE_NAMES[load["slot"]]
        side_args += f", const uint16_t *{name}"
        calls.append(f"  if (ctx->io.write(ctx->io.context, {load['address']}u, (const uint8_t *){name}, {cols * 2}u)) return -2;")
    first, last = outputs[0], outputs[-1]
    total = last["address"] + last["bytes"] - first["address"]
    if total != count * geometry.result_bytes:
        raise ValueError("independent output tiles must occupy consecutive result frames")
    launch_buffers = f"tile_buffers_{index}"
    if packed:
        descriptor, = (p for p in inputs if "weight_descriptor" in p)
        lower, length = (descriptor["weight_descriptor"][name] for name in ("lower", "bytes"))
        beat = authored_weights.BEAT
        staged = min(p["address"] for p in inputs)
        calls.append(f"""  (void)weight_rows;
  const uintptr_t panel = (uintptr_t)weight + offset / {width}u * {geometry.register_bytes}u;
  const uint32_t command[{beat // 4}] = {{(uint32_t)((panel - {lower}u) / {beat}u)}};
  if (ctx->io.write(ctx->io.context, {descriptor['address']}u, (const uint8_t *)command, sizeof command)) return -2;
  ctx->weight_buffers[0] = (atlas_host_buffer){{{staged}u, {first['address'] - staged}u, ATLAS_HOST_DEVICE_READ}};
  ctx->weight_buffers[1] = (atlas_host_buffer){{panel, {length}u, ATLAS_HOST_DEVICE_READ}};
  ctx->weight_buffers[2] = (atlas_host_buffer){{{first['address']}u, {total}u, ATLAS_HOST_DEVICE_WRITE}};""")
        launch_buffers = "ctx->weight_buffers"
    return f"""
static int atlas_tile_{index}(atlas_authored_context *ctx, const uint8_t *activation, const uint8_t *weight,
                             size_t stride, size_t offset, size_t activation_rows, size_t weight_rows{side_args}) {{
{chr(10).join(calls)}
  int status = atlas_host_ensure_loaded(ctx->host, {symbol}, sizeof({symbol}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, {launch_buffers}, {buffers}u);
  if (!status) status = atlas_host_wait_for_completion(ctx->host, ctx->polls);
  if (status) return status;
  return ctx->io.read(ctx->io.context, {first['address']}u, (uint8_t *)ctx->result, {total}u) ? -2 : 0;
}}
"""


def _column_tile_function(geometry, index, symbol, inputs, outputs, resident, panels, count, row_count, buffers):
    rows, cols, width = geometry.tile_m, geometry.tile_n, geometry.tile_k
    shared = row_count * panels
    frame = inputs[shared + panels + len(resident["loads"])]["address"] - inputs[shared]["address"]
    writes = [f"  if (activation_rows <= {(row_count - 1) * rows}u || weight_rows <= {(count - 1) * cols}u) return -2;"]
    for position, port in enumerate(inputs[:shared]):
        panel, tile = divmod(position, row_count)
        active = f"activation_rows - {tile * rows}u < {rows}u ? activation_rows - {tile * rows}u : {rows}u"
        writes.append(f"  atlas_panel(ctx->operand, activation + {tile * rows}u * stride, stride, "
                      f"{panel * width}u, {active}, {rows}u);")
        writes.append(f"  if (ctx->io.write(ctx->io.context, {port['address']}u, ctx->operand, {port['bytes']}u)) return -2;")
    writes.extend([f"  for (size_t slice = 0; slice < {count}u; ++slice) {{",
                   f"    const uint8_t *slice_weight = weight + slice * {cols}u * stride;",
                   f"    const size_t slice_rows = weight_rows - slice * {cols}u < {cols}u ? "
                   f"weight_rows - slice * {cols}u : {cols}u;"])
    for panel, port in enumerate(inputs[shared:shared + panels]):
        writes.append(f"    atlas_panel(ctx->operand, slice_weight, stride, {panel * width}u, slice_rows, {cols}u);")
        writes.append(f"    if (ctx->io.write(ctx->io.context, {port['address']}u + slice * {frame}u, ctx->operand, "
                      f"{port['bytes']}u)) return -2;")
    side_args = ""
    for load, port in zip(resident["loads"], inputs[shared + panels:], strict=False):
        # The resident ABI names the last slice's sides; each slice writes its own.
        name = _SIDE_NAMES[load["slot"]]
        side_args += f", const uint16_t *{name}"
        writes.append(f"    if (ctx->io.write(ctx->io.context, {port['address']}u + slice * {frame}u, "
                      f"(const uint8_t *)({name} + slice * {cols}u), {cols * 2}u)) return -2;")
    writes.append("  }")
    first, last = outputs[0], outputs[-1]
    total = last["address"] + last["bytes"] - first["address"]
    if total != count * row_count * geometry.result_bytes:
        raise ValueError("streamed column slices must occupy consecutive result frames")
    return f"""
static int atlas_cols_{index}(atlas_authored_context *ctx, const uint8_t *activation, const uint8_t *weight,
                             size_t stride, size_t activation_rows, size_t weight_rows{side_args}) {{
{chr(10).join(writes)}
  int status = atlas_host_ensure_loaded(ctx->host, {symbol}, sizeof({symbol}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {buffers}u);
  if (!status) status = atlas_host_wait_for_completion(ctx->host, ctx->polls);
  if (status) return status;
  return ctx->io.read(ctx->io.context, {first['address']}u, (uint8_t *)ctx->result, {total}u) ? -2 : 0;
}}
"""


def _column_linear(geometry, shape, linear, per_channel, entry, *, widen, width, row_count, images):
    """Dispatch each row batch over `width` column slices per launch."""
    m, n, k, spatial = shape
    rows, cols = geometry.tile_m, geometry.tile_n
    group = cols // geometry.result_registers
    bias = linear.bias is not None
    span, step = width * cols, row_count * rows
    result_word = "uint32_t" if widen else "uint16_t"
    result_value = "(uint32_t)word << 16" if widen else "word"
    sides = ", tile_scale, tile_bias" if bias else ", tile_scale"
    calls = []
    for (count, tiles), index in sorted(images.items()):
        prefix = "if" if not calls else "else if"
        call = (f"atlas_cols_{index}(ctx, activation + row * {k}u, weight + col * {k}u, {k}u, mr, nr{sides})"
                if count > 1 else
                f"atlas_tile_{index}(ctx, activation + row * {k}u, weight + col * {k}u, {k}u, 0u, mr, nr{sides})")
        calls.append(f"      {prefix} (slices == {count}u && tiles == {tiles}u) status = {call};")
    calls.append("      else return -2;\n      if (status) return status;")
    # Side vectors for a whole run of slices exceed the host stack budget.
    bias_input = f"const uint16_t *bias = inputs[4];\n  static uint16_t tile_bias[{span}];" if bias else ""
    bias_copy = "tile_bias[j] = j < nr ? bias[col + j] : 0;" if bias else ""
    bias_guard = "if ((tile_bias[j] & 0x7fffu) >= 0x7f80u) return -3;" if bias else ""
    bias_word = f"tile_bias[slice * {cols}u + j]" if bias else "0"
    scale_index = "col + j" if per_channel else "0"
    slot = (f"((pixel / {spatial}u) * {n}u + channel) * {spatial}u + pixel % {spatial}u"
            if spatial is not None else f"pixel * {n}u + channel")
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  const uint8_t *activation = inputs[0], *weight = inputs[2];
  int32_t sx = *(const int32_t *)inputs[1];
  const int32_t *sw = inputs[3];
  {bias_input}
  {result_word} *result = outputs[0];
  static uint16_t tile_scale[{span}];
  int status;
  for (size_t col = 0; col < {n}u; col += {span}u) {{
    const size_t nr = {n}u - col < {span}u ? {n}u - col : {span}u;
    const size_t slices = (nr + {cols - 1}u) / {cols}u;
    for (size_t j = 0; j < slices * {cols}u; ++j) {{
      const int64_t exponent = j < nr ? (int64_t)sx + sw[{scale_index}] : 0;
      if (!atlas_scale_admitted(exponent)) return -3;
      tile_scale[j] = atlas_scale_word(exponent);
      {bias_copy}
      {bias_guard}
    }}
    for (size_t row = 0; row < {m}u; row += {step}u) {{
      const size_t mr = {m}u - row < {step}u ? {m}u - row : {step}u;
      const size_t tiles = (mr + {rows - 1}u) / {rows}u;
{chr(10).join(calls)}
      for (size_t slice = 0; slice < slices; ++slice) {{
        for (size_t j = 0; j < {cols}u && slice * {cols}u + j < nr; ++j) {{
          const size_t channel = col + slice * {cols}u + j;
          for (size_t i = 0; i < mr; ++i) {{
            const size_t pixel = row + i;
            const size_t physical = (slice * tiles + i / {rows}u) * {rows * cols}u + (j / {group}u) * {rows * group}u + (i % {rows}u) * {group}u + j % {group}u;
            const uint16_t word = ctx->result[physical];
            if (!atlas_readout_admitted(word, {bias_word})) return -3;
            result[{slot}] = {result_value};
          }}
        }}
      }}
    }}
  }}
  return 0;
}}
"""


def _tile_calls(geometry, k, selected, side_mask, weight_stride):
    calls, offset = [], 0
    for panels, images in selected:
        variants = []
        for mask, index in images.items():
            sides = "".join(f", {name}" for slot, name in enumerate(_SIDE_NAMES) if mask & (1 << slot))
            variants.append((mask, f"atlas_tile_{index}(ctx, activation + row * {k}u, weight + col * {weight_stride}u, "
                                   f"{k}u, {offset}u, mr, nr{sides})"))
        if len(variants) > 1:
            calls.append(f"      const unsigned side_mask = {side_mask};")
        for mask, call in variants[:-1]:
            prefix = "if" if (mask, call) == variants[0] else "else if"
            calls.append(f"      {prefix} (side_mask == {mask}u) status = {call};")
        prefix = "else " if len(variants) > 1 else ""
        calls.append(f"      {prefix}status = {variants[-1][1]};\n      if (status) return status;")
        offset += panels * geometry.tile_k
    return "\n".join(calls)


def _batched_calls(geometry, k, batched, weight_stride):
    """Dispatch a row batch to the image for its tile count and side mask."""
    rows = geometry.tile_m
    calls = ["      const unsigned side_mask = row ? 0u : first_mask;",
             f"      const size_t tiles = (mr + {rows - 1}u) / {rows}u;"]
    for (count, mask), index in sorted(batched.items()):
        sides = "".join(f", {name}" for slot, name in enumerate(_SIDE_NAMES) if mask & (1 << slot))
        prefix = "if" if len(calls) == 2 else "else if"
        calls.append(f"      {prefix} (tiles == {count}u && side_mask == {mask}u) status = atlas_tile_{index}("
                     f"ctx, activation + row * {k}u, weight + col * {weight_stride}u, {k}u, 0u, mr, nr{sides});")
    calls.append("      else return -2;\n      if (status) return status;")
    return "\n".join(calls)


def _linear(geometry, shape, linear, selected, per_channel, entry, *, widen=False, batched=None, packed=False):
    m, n, k, spatial = shape
    rows, cols = geometry.tile_m, geometry.tile_n
    group = cols // geometry.result_registers
    bias = linear.bias is not None
    result_word = "uint32_t" if widen else "uint16_t"
    result_value = "(uint32_t)word << 16" if widen else "word"
    scale_mask = "1u" if per_channel else "(col == 0)"
    step, physical_tile = rows, ""
    weight_stride = _align(k, geometry.tile_k) if packed else k
    if batched is None:
        calls = _tile_calls(geometry, k, selected, f"row ? 0u : {scale_mask} + {2 if bias else 0}u", weight_stride)
        row_index = "i"
    else:
        count, batched = batched
        step = count * rows
        calls = (f"      const unsigned first_mask = {scale_mask} + {2 if bias else 0}u;\n"
                 + _batched_calls(geometry, k, batched, weight_stride))
        physical_tile = f"(i / {rows}u) * {rows * cols}u + "
        row_index = f"(i % {rows}u)"
    bias_input = (f"const uint16_t *bias = inputs[4];\n  uint16_t tile_bias[{cols}];"
                  if bias else "")
    bias_copy = "tile_bias[j] = j < nr ? bias[col + j] : 0;" if bias else ""
    bias_guard = "if ((tile_bias[j] & 0x7fffu) >= 0x7f80u) return -3;" if bias else ""
    bias_word = "tile_bias[j]" if bias else "0"
    scale_index = "col + j" if per_channel else "0"
    slot = (f"((pixel / {spatial}u) * {n}u + channel) * {spatial}u + pixel % {spatial}u"
            if spatial is not None else f"pixel * {n}u + channel")
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  const uint8_t *activation = inputs[0], *weight = inputs[2];
  int32_t sx = *(const int32_t *)inputs[1];
  const int32_t *sw = inputs[3];
  {bias_input}
  {result_word} *result = outputs[0];
  int status;
  for (size_t col = 0; col < {n}u; col += {cols}u) {{
    const size_t nr = {n}u - col < {cols}u ? {n}u - col : {cols}u;
    uint16_t tile_scale[{cols}];
    for (size_t j = 0; j < {cols}u; ++j) {{
      const int64_t exponent = j < nr ? (int64_t)sx + sw[{scale_index}] : 0;
      if (!atlas_scale_admitted(exponent)) return -3;
      tile_scale[j] = atlas_scale_word(exponent);
      {bias_copy}
      {bias_guard}
    }}
    for (size_t row = 0; row < {m}u; row += {step}u) {{
      const size_t mr = {m}u - row < {step}u ? {m}u - row : {step}u;
{calls}
      for (size_t j = 0; j < nr; ++j) {{
        const size_t channel = col + j;
        for (size_t i = 0; i < mr; ++i) {{
          const size_t pixel = row + i;
          const size_t physical = {physical_tile}(j / {group}u) * {rows * group}u + {row_index} * {group}u + j % {group}u;
          const uint16_t word = ctx->result[physical];
          if (!atlas_readout_admitted(word, {bias_word})) return -3;
          result[{slot}] = {result_value};
        }}
      }}
    }}
  }}
  return 0;
}}
"""


def _vpu_write(position, operands, shape, strides, contiguous):
    slot = f"slots[j * {operands}u + {position}u]"
    if contiguous:
        return f"""      if (live && ctx->io.write(ctx->io.context, {slot},
                                (const uint8_t *)(operand_{position} + start), live * 2u)) return -2;"""
    offset = " + ".join(
        f"(flat / {prod(shape[axis + 1:])}u % {shape[axis]}u) * {step}u"
        for axis, step in enumerate(strides) if step and shape[axis] > 1
    ) or "0"
    return f"""      for (size_t i = 0; i < live; ++i) {{
        const size_t flat = start + i;
        (void)flat;
        tile[i] = operand_{position}[{offset}];
      }}
      if (live && ctx->io.write(ctx->io.context, {slot}, (const uint8_t *)tile, live * 2u)) return -2;"""


def _vpu_strides(shape, axes, view):
    source_strides = view["strides"] if view is not None and "shape" not in view else tuple(
        prod(shape[axis] for axis in axes[index + 1:] if axis is not None)
        for index in range(len(axes))
    )
    steps = [0] * len(shape)
    for axis, stride in zip(axes, source_strides, strict=True):
        if axis is not None and shape[axis] > 1:
            steps[axis] = stride
    return tuple(steps)


def _vpu(geometry, index, ports, shape, width, maps, entry, input_views=()):
    """Stream the live BF16 operands through a VPU image of width tiles per launch."""
    inputs, output = ports
    tile = geometry.result_bytes // 2
    count, operands = prod(shape), len(maps)
    slots = ", ".join(f"{port['address']}u" for port in sorted(inputs, key=lambda port: port["index"]))
    dense = _vpu_strides(shape, tuple(range(len(shape))), None)
    strides = [_vpu_strides(shape, axes, view)
               for axes, view in zip(maps, input_views or (None,) * operands, strict=True)]
    writes = "\n".join(_vpu_write(i, operands, shape, steps, steps == dense) for i, steps in enumerate(strides))
    scratch = f"\n  uint16_t tile[{tile}];" if any(steps != dense for steps in strides) else ""
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  {' '.join(f'const uint16_t *operand_{i} = inputs[{i}];' for i in range(operands))}
  uint16_t *result = outputs[0];{scratch}
  static const uint64_t slots[] = {{{slots}}};  /* vpu_image.ports: input slot j * operands + i */
  for (size_t base = 0; base < {count}u; base += {width * tile}u) {{
    for (size_t j = 0; j < {width}u; ++j) {{
      const size_t start = base + j * {tile}u;
      const size_t live = start >= {count}u ? 0 : {count}u - start < {tile}u ? {count}u - start : {tile}u;
{writes}
    }}
    int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
    if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs) + 1}u);
    if (!status) status = atlas_host_wait_for_completion(ctx->host, ctx->polls);
    if (status) return status;
    const size_t live = {count}u - base < {width * tile}u ? {count}u - base : {width * tile}u;
    if (ctx->io.read(ctx->io.context, {output['address']}u, (uint8_t *)(result + base), live * 2u)) return -2;
  }}
  return 0;
}}
"""


_VpuStreamKey = namedtuple("_VpuStreamKey", "family count")


def _ddr_vpu_count(tiles, needed, today, family, candidate):
    """Grow a DDR stream of `family` from today's proved count, or return None.

    Every candidate is a layout-optional image of the shared gate, so a linked
    DDR layout overflow may refuse it. A refused count halves the next bound,
    as for a column stream. On chip, or when no larger count is admitted, the
    indexed schedule stays.
    """
    if tiles.selection.onchip:
        return None
    limit = min([needed, *(key.count // 2 for key in tiles.layout_refusals
                           if isinstance(key, _VpuStreamKey) and key.family == family)])
    if limit <= today:
        return None
    best, low, high = None, today, min(2 * today, limit)

    def admit(count):
        nonlocal best
        key, build = candidate(count)
        if not tiles.admits(key, build, layout_optional=True):
            return False
        best = count, key, build
        return True

    while admit(high):
        if high == limit:
            break
        low, high = high, min(2 * high, limit)
    else:
        _search_counts(low + 1, high - 1, high - 1, admit)
    if best:
        launches = -(-needed // best[0])
        even = -(-needed // launches)
        if even < best[0]:
            admit(even)
    return best if best and -(-needed // best[0]) < -(-needed // today) else None


def _vpu_phase(tiles, row, op, entry, *, operand_maps, literal=None, input_views=()):
    selection = tiles.selection
    geometry = selection.geometry
    shape = op.results[0].type.get_shape()
    if literal is not None:
        row = bind_vpu_literal(row, literal)
        operand_maps = (operand_maps[1 - literal["operand"]],)
    count = prod(shape)
    needed = -(-count // (geometry.result_bytes // 2))
    limit = vpu_image.max_tiles(row, geometry)
    if not needed or not limit:
        raise ValueError("pointwise tiles do not fit the TileABI windows")
    launches = -(-needed // limit)
    width = -(-needed // launches)
    key = row.name, width, row.sequence

    def build(work):
        image, (inputs, outputs) = vpu_image.compile_image(row, width, selection.design, geometry,
                                                         selection.binaries, work)
        frame = (inputs, dict(outputs[0], bytes=width * geometry.result_bytes))
        return image, frame, True, None, work

    # Prove the existing indexed schedule before considering an optional stream.
    selection._prove(key, build)
    family = ("vpu-stream", row.name, row.sequence)

    def candidate(size):
        def stream(work):
            image, (inputs, outputs) = vpu_image.compile_stream_image(
                row, size, selection.design, geometry, selection.binaries, work)
            return image, (inputs, dict(outputs[0], bytes=size * geometry.result_bytes)), True, None, work
        return _VpuStreamKey(family, size), stream
    plan = _ddr_vpu_count(tiles, needed, width, family, candidate)
    if plan is not None:
        width, key, build = plan
        launches = -(-needed // width)
    index, _, ports, _, _ = tiles.image(key, build)
    operands = len(row.inputs)
    dma_bytes = launches * (operands + 1) * width * geometry.result_bytes
    return _vpu(geometry, index, ports, shape, width, operand_maps, entry, input_views), [index] * launches, dma_bytes


def _cast_launch(index, source, result, status):
    """Stage and read a leaf at the authored application's normal tile ABI."""
    return f"""
static int atlas_cast_{index}(atlas_authored_context *ctx, const uint8_t *input, uint8_t *output,
                              size_t input_bytes, size_t output_bytes) {{
  static const uint8_t zeros[2048] = {{0}};
  uint32_t status_word;
  const size_t pad = {source['bytes']}u - input_bytes;
  if (ctx->io.write(ctx->io.context, {source['address']}u, input, input_bytes)) return -2;
  if (pad && ctx->io.write(ctx->io.context, {source['address']}u + input_bytes, zeros, pad)) return -2;
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, 3u);
  if (!status) status = atlas_host_wait_for_completion(ctx->host, ctx->polls);
  if (status) return status;
  if (ctx->io.read(ctx->io.context, {status['address']}u, (uint8_t *)&status_word, sizeof status_word)) return -2;
  if (status_word) return -1;
  return output_bytes && ctx->io.read(ctx->io.context, {result['address']}u, output, output_bytes) ? -2 : 0;
}}
"""


def _cast_phase(tiles, row, shape, entry, *, discard=False):
    """Publish through the same bounded exact-float schedule and leaf proofs."""
    selection = tiles.selection
    geometry = selection.geometry
    request = exact_float_device.cast_request(row, prod(shape))
    base = geometry.input_base

    def leaf(body, window):
        plan = exact_float_device.prepare_plan(body, io_memory_base=base, io_memory_bytes=window)

        def build(folder):
            from merlin.compiler.semantic.target_binding import NativeCompilationError

            try:
                exact_float_device.compile_source(None, body, target_source=data_root(), destination=folder,
                                                  limits=None, io_memory_base=base, binaries=selection.binaries,
                                                  io_memory_bytes=window)
            except NativeCompilationError as error:
                raise ValueError(str(error)) from error
            ports = ([dict(address=plan.input_addresses[0], bytes=plan.input_bytes)],
                     (dict(address=plan.output_address, bytes=plan.output_bytes),
                      dict(address=plan.status_address, bytes=32)))
            for stage in ("virtual", "machine"):
                (folder / f"{stage}.mlir").write_bytes((folder / f"atlas-{stage}.mlir").read_bytes())
            return (folder / "program.bin").read_bytes(), ports, True, None, folder

        return plan, ("cast", row.name, plan.count), build

    schedule = exact_float_application.prepare_plan(request, io_memory_base=base)
    window = None
    if not selection.onchip and len(schedule.launches) > 1:
        frame = selection.memory.end - base
        floor = schedule.plan.descriptor()["io_memory_bytes"]
        while frame > floor:
            stream = exact_float_application.prepare_plan(request, io_memory_base=base, io_memory_bytes=frame)
            if len(stream.launches) >= len(schedule.launches):
                break
            if all(tiles.admits(*leaf(body, frame)[1:], layout_optional=True) for body in stream.bodies):
                schedule, window = stream, frame
                break
            frame //= 2
    indices, dma = [], []
    for body in schedule.bodies:
        plan, key, build = leaf(body, window)
        index, _, _, _, _ = tiles.image(key, build)
        indices.append(index)
        dma.append((plan.input_bytes * (1 + plan.requires_preflight), plan.output_bytes + 32))
    launches = [indices[call["body_index"]] for call in schedule.launches]
    loops = []
    for body_index in range(len(schedule.bodies)):
        # A uniform schedule uses at most one full body and one shorter tail.
        calls = [call for call in schedule.launches if call["body_index"] == body_index]
        call = calls[0]
        in_bytes, out_bytes = call["input_bytes"], call["output_bytes"]
        destination = ("NULL" if discard else
                       f"output + {call['output_offset_bytes']}u + slice * {out_bytes}u")
        loops.append(f"""
  for (size_t slice = 0; slice < {len(calls)}u; ++slice) {{
    int status = atlas_cast_{indices[body_index]}(context,
        input + {call['input_offset_bytes']}u + slice * {in_bytes}u,
        {destination}, {in_bytes}u, {0 if discard else out_bytes}u);
    if (status) return status;
  }}""")
    output_binding = "(void)outputs;" if discard else "uint8_t *output = outputs[0];"
    source = f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  const uint8_t *input = inputs[0];
  {output_binding}
{''.join(loops)}
  return 0;
}}
"""
    traffic = [dma[call["body_index"]] for call in schedule.launches]
    return source, launches, tuple(map(sum, zip(*traffic)))


def _layout_key(match, op):
    row, _, segments = match
    return row.name, op.result_types, json.dumps(segments, sort_keys=True)


def _layout_image(selection, segments, out):
    from itertools import accumulate

    from .layout_transport import virtual_rotary, virtual_transfers

    moved_bytes = tuple(prod(segment["counts"]) * segment["block_bytes"] for segment in segments)
    input_sizes = [0] * (max(segment["input"] for segment in segments) + 1)
    for segment, count in zip(segments, moved_bytes, strict=True):
        port = segment["input"]
        input_sizes[port] = max(input_sizes[port], segment.get("input_span_bytes", count))
    rotary = segments[0]["mode"] == "rotary"
    if rotary:
        input_sizes.extend(segments[0]["table_bytes"])
    size = sum(count * segment.get("repeat", 1) for count, segment in zip(moved_bytes, segments, strict=True))
    physical_size = (size + 31) // 32 * 32
    src = selection.geometry.input_base
    dst = src + sum(input_sizes)
    addresses = tuple(accumulate(input_sizes[:-1], initial=src))
    if rotary:
        virtual = virtual_rotary(segments[0], addresses, dst, physical_size)
    else:
        virtual = virtual_transfers(segments, input_addresses=addresses, output_address=dst,
                                    output_bytes=physical_size, io_memory_base=src)
    image, _, _ = vpu_image.compile_virtual(virtual, selection.design, selection.geometry,
                                            selection.binaries, out)
    inputs = [dict(address=address, bytes=count)
              for address, count in zip(addresses, input_sizes, strict=True)]
    output = dict(address=dst, bytes=physical_size)
    if segments[0]["mode"] == "neg":
        digest = source_family("aten.neg.default").arithmetic_sha256
        vpu_image._check_arithmetic(image, inputs, [output], digest, out, half_bytes=segments[0]["block_bytes"])
    if size != physical_size:
        output["logical_bytes"] = size
    return image, (inputs, output), True, None, out


def _layout_parts(segments):
    if len(segments) != 1 or segments[0]["mode"] == "dma":
        return (1,)
    segment, = segments
    groups = segment["counts"][0]
    if segment["mode"] == "word_gather":
        # Two scalar accesses per gathered halfword, two per copied 32-bit
        # word and 32 DMA operations make up the minimum work of each tile.
        minimum = prod(segment["counts"]) * (2 * 256 + 2 * 128 + 32)
        first = -(-minimum // functional_instruction_limit())
    else:
        first = 1
    return (parts for parts in range(first, groups + 1) if groups % parts == 0)


def _word_gather_phase(tiles, match, op, entry, segment, parts):
    from .layout_transport import transfer_dma_bytes

    groups, *counts = segment["counts"]
    groups_per_part = groups // parts
    key = _layout_key(match, op)
    launches, calls = [], []
    for part in range(parts):
        stripe = dict(segment, counts=[groups_per_part, *counts],
                      source_offset=part * groups_per_part * segment["source_strides"][0])
        index, _, ((source,), output), _, _ = tiles.image(
            (key, parts, part), lambda work, stripe=stripe: _layout_image(tiles.selection, (stripe,), work))
        launches.append(index)
        calls.append(f"""
  status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, 2u);
  if (!status) status = atlas_host_wait_for_completion(ctx->host, ctx->polls);
  if (status) return status;
  if (ctx->io.read(ctx->io.context, {output['address']}u,
                   (uint8_t *)outputs[0] + {part * output['bytes']}u, {output['bytes']}u)) return -2;""")
    c_source = f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  if (ctx->io.write(ctx->io.context, {source['address']}u, inputs[0], {source['bytes']}u)) return -2;
  int status;
{''.join(calls)}
  return 0;
}}
"""
    return c_source, launches, transfer_dma_bytes((segment,))


def _layout_phase(tiles, match, op, entry, *, parts=1):
    from .layout_transport import transfer_dma_bytes

    _, _, segments = match
    if segments[0]["mode"] == "word_gather":
        return _word_gather_phase(tiles, match, op, entry, segments[0], parts)
    if parts > 1:
        matrices, *tiles_per_matrix = segments[0]["counts"]
        segments = (dict(segments[0], counts=[matrices // parts, *tiles_per_matrix]),)

    def build(work):
        return _layout_image(tiles.selection, segments, work)

    index, _, (inputs, output), _, _ = tiles.image((_layout_key(match, op), parts), build)
    dst, size = output["address"], output.get("logical_bytes", output["bytes"])
    writes = []
    logical_input = {segment["input"]: segment["input_logical_bytes"]
                     for segment in segments if "input_logical_bytes" in segment}
    for i, port in enumerate(inputs):
        address, physical = port["address"], port["bytes"]
        logical = logical_input.get(i, physical)
        full, tail = divmod(logical, 32)
        full *= 32
        if full:
            writes.append(f"    if (ctx->io.write(ctx->io.context, {address}u, "
                          f"(const uint8_t *)inputs[{i}] + part * {logical}u, {full}u)) return -2;")
        if tail:
            writes.append(f"""    uint8_t tail_{i}[32] = {{0}};
    memcpy(tail_{i}, (const uint8_t *)inputs[{i}] + part * {logical}u + {full}u, {tail}u);
    if (ctx->io.write(ctx->io.context, {address + full}u, tail_{i}, 32u)) return -2;""")
    upload = "\n".join(writes)
    source = f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (status) return status;
  for (size_t part = 0; part < {parts}u; ++part) {{
{upload}
    status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs) + 1}u);
    if (!status) status = atlas_host_wait_for_completion(ctx->host, ctx->polls);
    if (status) return status;
    if (ctx->io.read(ctx->io.context, {dst}u, (uint8_t *)outputs[0] + part * {size}u, {size}u)) return -2;
  }}
  return 0;
}}
"""
    return source, [index] * parts, parts * transfer_dma_bytes(segments)


def _split_rotation_phase(tiles, shape, entry):
    selection = tiles.selection
    tokens, heads = prod(shape[:2]), shape[2]

    def build(work):
        virtual, ports = fp32_image.split_rotation(selection.geometry, tokens, heads)
        image, _, _ = vpu_image.compile_virtual(virtual, selection.design, selection.geometry,
                                                selection.binaries, work)
        return image, ports, True, None, work

    index, _, (inputs, outputs), _, _ = tiles.image(("split_rotation", tokens, heads), build)
    result, flag = outputs
    writes = "\n".join(
        f"  if (ctx->io.write(ctx->io.context, {port['address']}u, inputs[{i}], {port['bytes']}u)) return -2;"
        for i, port in enumerate(inputs))
    source = f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  uint32_t flag;
{writes}
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs) + len(outputs)}u);
  if (!status) status = atlas_host_wait_for_completion(ctx->host, ctx->polls);
  if (status) return status;
  if (ctx->io.read(ctx->io.context, {flag['address']}u, (uint8_t *)&flag, sizeof flag)) return -2;
  if (flag) return -3;
  return ctx->io.read(ctx->io.context, {result['address']}u, outputs[0], {result['bytes']}u) ? -2 : 0;
}}
"""
    return source, [index], sum(port["bytes"] for port in (*inputs, *outputs))


def _fp32_phase(tiles, match, op, entry, *,
                split_offsets=(), rotary=(), inputs=None, literal=None, split_rotation=False):
    if split_rotation:
        return _split_rotation_phase(tiles, op.results[0].type.get_shape(), entry)
    selection = tiles.selection
    geometry = selection.geometry
    row, maps = match
    shape = op.results[0].type.get_shape()
    values = inputs if inputs is not None else rotary[0].inputs if rotary else op.inputs
    widths = tuple(exact_float_device.DTYPE_WIDTHS[_dtype(value)[0]] for value in values[:len(maps)])
    if literal is not None:
        widths += (4,)
    narrow = _dtype(op.results[0])[0] == "bf16"
    output_width = 2 if narrow else 4
    count = prod(shape)
    lanes = fp32_image.tile_lanes(geometry, widths)
    if rotary and lanes % 64:
        raise ValueError("FP32 rotary tile must hold a whole number of full rows")
    needed = -(-count // lanes)
    # Each physical slice has two input spans, a result span and a status word.
    window = min(needed, geometry.input_slots // len(widths), geometry.output_slots - 1)
    if window <= 0:
        raise ValueError("FP32 row cannot fit the selected DMA windows")

    def candidate(size):
        def build(work):
            image, ports = fp32_image.lower_image(row, geometry, size, widths, selection.design,
                                                 selection.binaries, work, narrow=narrow)
            return image, ports, True, None, work
        return (row.name, size, widths, output_width), build

    def proves(size):
        try:
            selection._prove(*candidate(size))
        except (ValueError, subprocess.CalledProcessError):
            return False
        return True

    width = window if proves(window) else _search_counts(1, window - 1, window - 1, proves)
    if width < 1:
        raise ValueError("FP32 tile exceeds the instruction budget")
    launches = -(-needed // width)
    even = -(-needed // launches)
    if even < width and proves(even):
        width = even
    family = ("fp32-stream", row.name, widths, output_width)
    plan = _ddr_vpu_count(tiles, needed, width, family,
                          lambda size: (_VpuStreamKey(family, size), candidate(size)[1]))
    key, build = candidate(width)
    if plan is not None:
        width, key, build = plan
        launches = -(-needed // width)
    index, _, (inputs, outputs), _, _ = tiles.image(key, build)
    capacity = width * lanes
    pointers, copies = [], []
    for position, (axes, size, port) in enumerate(zip(maps, widths, inputs, strict=True)):
        dtype = f"uint{size * 8}_t"
        is_literal = literal is not None and position == len(maps) - 1
        if not is_literal:
            pointers.append(f"  const {dtype} *operand_{position} = inputs[{position}];")
        offset = " + ".join(
            f"(flat / {prod(shape[axis + 1:])}u % {shape[axis]}u) * "
            f"{prod(shape[later] for later in axes[index + 1:] if later is not None)}u"
            for index, axis in enumerate(axes) if axis is not None
        ) or "0"
        split = split_offsets[position] if split_offsets else None
        if is_literal:
            pack = f"      for (size_t i = 0; i < words; ++i) staging.words4[i] = 0x{literal:08x}u;"
        elif rotary:
            pointers.append(f"  const {dtype} *other_{position} = inputs[{position + 2}];")
            pack = f"""      for (size_t i = 0; i < words; ++i) {{
        const size_t flat = base + first + i;
        const size_t half = flat / 64u * 32u + flat % 32u;
        staging.words{size}[i] = (flat % 64u < 32u ? operand_{position} : other_{position})[half];
      }}"""
        elif split is not None:
            pack = f"""      for (size_t i = 0; i < words; ++i) {{
        const size_t flat = base + first + i;
        staging.words{size}[i] = operand_{position}[flat / 32u * 64u + flat % 32u + {split}u];
      }}"""
        elif axes == tuple(range(len(shape))):
            pack = f"      if (words) memcpy(staged, operand_{position} + base + first, words * {size}u);"
        elif not any(axis is not None for axis in axes):
            pack = f"      for (size_t i = 0; i < words; ++i) staging.words{size}[i] = operand_{position}[0];"
        else:
            pack = f"""      for (size_t i = 0; i < words; ++i) {{
        const size_t flat = base + first + i;
        staging.words{size}[i] = operand_{position}[{offset}];
      }}"""
        copies.append(f"""    for (size_t first = 0; first < {capacity}u; first += {lanes}u) {{
      const size_t left = first >= live ? 0 : live - first;
      const size_t words = left < {lanes}u ? left : {lanes}u;
{pack}
      memset(staged + words * {size}u, 0, ({lanes}u - words) * {size}u);
      if (ctx->io.write(ctx->io.context, {port['address']}u + first * {size}u,
                        staged, {lanes * size}u)) return -2;
    }}""")
    result, flag = outputs
    source = f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
{chr(10).join(pointers)}
  uint{output_width * 8}_t *result = outputs[0];
  union {{ uint32_t words4[{lanes}]; uint16_t words2[{lanes}];
{f'    uint64_t words8[{lanes}];' if 8 in widths else ''}
  }} staging;
  uint8_t *staged = (uint8_t *)&staging;
  uint32_t flag;
  for (size_t base = 0; base < {count}u; base += {capacity}u) {{
    const size_t live = {count}u - base < {capacity}u ? {count}u - base : {capacity}u;
{chr(10).join(copies)}
    int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
    if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs) + len(outputs)}u);
    if (!status) status = atlas_host_wait_for_completion(ctx->host, ctx->polls);
    if (status) return status;
    if (ctx->io.read(ctx->io.context, {flag['address']}u, (uint8_t *)&flag, sizeof flag)) return -2;
    if (flag) return -3;
    if (ctx->io.read(ctx->io.context, {result['address']}u, (uint8_t *)(result + base), live * {output_width}u)) return -2;
  }}
  return 0;
}}
"""
    return source, [index] * launches, launches * sum(port["bytes"] for port in (*inputs, *outputs))


def _staged_source(index, entry, ports, rows, width, stride, operands, output_dtype, *, finite=False, results=1, shared_weight=False):
    check = "if ((bits & 0x7f80u) == 0x7f80u) return -2;" if finite else ""
    inputs, outputs = ports
    parts = -(-width // vpu_image.TILE)
    tile_rows = vpu_image.LANES if width <= vpu_image.LANES else 1
    tile_width = vpu_image.TILE // tile_rows
    count = len(outputs) // results
    mask_writes = []
    for mask in inputs[count + parts if shared_weight else count * len(operands):]:
        physical = np.frombuffer(bytes.fromhex(mask["bf16_row_major"]), "<u2").reshape(32, 2, 16)
        words = ", ".join(f"0x{word:04x}" for word in physical.transpose(1, 0, 2).flat)
        name = f"mask_{mask['index']}"
        mask_writes.append(f"""  static const uint16_t {name}[] = {{{words}}};
  if (ctx->io.write(ctx->io.context, {mask['address']}u, (const uint8_t *){name}, sizeof {name})) return -2;""")

    pointers, writes = [], []
    for position, (name, value) in enumerate(operands):
        port = inputs[position * count if shared_weight else position]
        step = 1 if shared_weight else len(operands)
        dtype = port["dtype"]
        element = {"bf16": "uint16_t", "f32": "uint32_t"}[dtype]
        lanes = port["bytes"] // (2 if dtype == "bf16" else 4)
        if _dtype(value)[0] != dtype or lanes != (1024 if dtype == "bf16" else vpu_image._score_lanes(width)):
            raise ValueError("staged input differs from its physical port")
        guard = "if ((bits & 0x7fffffffu) >= 0x7f7f8000u) return -2;" if dtype == "f32" else check
        pointers.append(f"  const {element} *{name} = inputs[{position}];")
        source = f"{name}[offset]" if name == "x" else f"{name}[c]"
        live = f"r < {rows}u && c < {width}u" if name == "x" else f"c < {width}u"
        offset = (f"          size_t offset = ((r / {stride}u) * {width}u + c) * {stride}u + r % {stride}u;\n"
                  if name == "x" else "")
        row_coordinate = f"        size_t r = row_base + i / {tile_width}u;\n" if name == "x" else ""
        writes.append(f"""      {element} tile[{lanes}];
      for (size_t i = 0; i < {lanes}u; ++i) {{
        size_t c = col_base + i % {tile_width}u;
{row_coordinate}        {element} bits = 0;
        if ({live}) {{
{offset}          bits = {source};
          {guard}
        }}
        tile[(i % 32u) / 16u * {lanes // 2}u + (i / 32u) * 16u + i % 16u] = bits;
      }}
      if (ctx->io.write(ctx->io.context, {port['address']}u + t * {step}u * sizeof tile,
                        (const uint8_t *)tile, sizeof tile)) return -2;""")
        if len(operands) > 1:
            condition = f"if (t < {parts}u) " if shared_weight and position else ""
            writes[-1] = f"      {condition}{{\n" + textwrap.indent(writes[-1], "  ") + "\n      }"
    store = "bits" if output_dtype == "bf16" else "(uint32_t)bits << 16"
    coordinates = f"""      size_t row_base = base + (t / {parts}u) * {tile_rows}u;
      size_t col_base = (t % {parts}u) * 1024u;"""
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
{chr(10).join(pointers)}
{chr(10).join(mask_writes)}
  for (size_t base = 0; base < {rows}u; base += {count // parts * tile_rows}u) {{
    for (size_t t = 0; t < {count}u; ++t) {{
{coordinates}
{chr(10).join(writes)}
    }}
    int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
    if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs) + len(outputs)}u);
    if (!status) status = atlas_host_wait_for_completion(ctx->host, ctx->polls);
    if (status) return status;
    for (size_t slot = 0; slot < {results}u; ++slot) {{
      uint{16 if output_dtype == "bf16" else 32}_t *result = outputs[slot];
      for (size_t t = 0; t < {count}u; ++t) {{
        uint16_t tile[1024];
{textwrap.indent(coordinates, "  ")}
        if (ctx->io.read(ctx->io.context, {outputs[0]['address']}u + (slot * {count}u + t) * sizeof tile,
                         (uint8_t *)tile, sizeof tile)) return -2;
        for (size_t i = 0; i < 1024u; ++i) {{
          size_t r = row_base + i / {tile_width}u, c = col_base + i % {tile_width}u;
          if (r < {rows}u && c < {width}u) {{
            size_t offset = ((r / {stride}u) * {width}u + c) * {stride}u + r % {stride}u;
            uint16_t bits = tile[(i % 32u) / 16u * 512u + (i / 32u) * 16u + i % 16u];
            {check}
            result[offset] = {store};
          }}
        }}
      }}
    }}
  }}
  return 0;
}}
"""


def _staged_phase(tiles, match, op, entry, *, mapping=None, image_dir=None):
    selection = tiles.selection
    geometry = selection.geometry
    row, _, operands, width, stride = match
    dtype, shape = _dtype(operands[0])
    policy = selection.design.reduction_policy(mapping) if mapping is not None else {}
    f32_input = dtype == "f32"
    if policy and f32_input != (policy["entry"] == "f32_rne"):
        raise ValueError("staged input differs from the selected reduction policy")
    output_dtype, _ = _dtype(op.results[0])
    rows = prod(shape) // width
    tile_rows = vpu_image.LANES if width <= vpu_image.LANES else 1
    groups = -(-rows // tile_rows)
    parts = -(-width // vpu_image.TILE)
    limit = vpu_image.staged_tile_limit(row, width, geometry, f32_input=f32_input) // parts
    if limit < 1:
        raise ValueError("a staged reduction group does not fit the TileABI windows")
    launches = -(-groups // limit)
    count = -(-groups // launches) * parts
    key = row, width, count, f32_input

    def build(work):
        work = image_dir or work
        image, ports = vpu_image.compile_staged_image(
            row, count, selection.design, geometry, selection.binaries, work, group_width=width, stream=stream,
            f32_input=f32_input)
        return image, ports, True, None, work

    stream = False
    group_count = None
    if image_dir is None and not selection.onchip and row.name in ("rms_norm", "softmax"):
        splits = 1
        while splits < launches:
            count = -(-groups // splits) * parts
            stream = True
            candidate = row, width, count, "stream", f32_input
            if tiles.admits(candidate, build):
                key, launches = candidate, -(-groups // (count // parts))
                break
            splits *= 2
        else:
            count, stream = key[2], False
    elif image_dir is None and not selection.onchip:
        selection._prove(key, build)
        family = ("staged-stream", row, width)

        def candidate(size):
            def stream(work):
                image, ports = vpu_image.compile_stream_image(
                    row, size * parts, selection.design, geometry, selection.binaries, work, group_width=width)
                return image, ports, True, None, work
            return _VpuStreamKey(family, size), stream
        plan = _ddr_vpu_count(tiles, groups, count // parts, family, candidate)
        if plan is not None:
            group_count, key, build = plan
            launches = -(-groups // group_count)

    index, _, ports, _, _ = tiles.image(key, build)
    source = _staged_source(index, entry, ports, rows, width, stride,
                            tuple(zip(row.inputs, operands, strict=True)), output_dtype,
                            finite=f32_input or policy.get("nonfinite") == "forbid")
    dma_bytes = launches * _staged_dma_bytes(ports, group_count)
    return source, [index] * launches, dma_bytes


def _staged_dma_bytes(ports, groups=None):
    """Bytes one staged launch moves. A stream reloads its masks in each of its `groups` iterations."""
    inputs, outputs = ports
    total = sum(port["bytes"] for port in (*inputs, *outputs))
    if groups is None:
        return total
    return total + (groups - 1) * sum(port["bytes"] for port in inputs if "bf16_row_major" in port)


def _attention_contract(op):
    _, lhs = _dtype(op.lhs_codes)
    _, rhs = _dtype(op.rhs_codes)
    if len(lhs) < 2 or len(rhs) < 2 or any(size <= 0 for size in lhs + rhs):
        raise ValueError("attention requires nonempty static operands")
    batch, m, k = lhs[:-2], *lhs[-2:]
    n = rhs[-2]
    exponents = (_dtype(op.lhs_exp), _dtype(op.rhs_exp))
    if (rhs[:-2] != batch or rhs[-1] != k or _dtype(op.result) != ("f32", batch + [m, n])
            or any(dtype != "i32" or shape not in ([], batch + [1, 1]) for dtype, shape in exponents)):
        raise ValueError("attention requires matching batches and a scalar or per-matrix exponent")
    literals = _literals(op)
    shift = literals.get("pop_shift", 0)
    if type(shift) is not int or shift != 0:
        raise ValueError("unsupported attention readout shift")
    return prod(batch), m, n, k, tuple(not shape for _, shape in exponents)


def _attention(geometry, shape, selected, entry):
    batch, m, n, k, shared = shape
    lhs_index, rhs_index = ("0" if whole else "matrix" for whole in shared)
    rows, cols = geometry.tile_m, geometry.tile_n
    group = cols // geometry.result_registers
    first_matrix = " && !matrix" if all(shared) else ""
    calls = _tile_calls(geometry, k, selected, f"!row && !col{first_matrix}", k)
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  const uint8_t *lhs = inputs[0], *rhs = inputs[2];
  const int32_t *lhs_exp = inputs[1], *rhs_exp = inputs[3];
  float *result = outputs[0];
  for (size_t matrix = 0; matrix < {batch}u; ++matrix) {{
    const uint8_t *activation = lhs + matrix * {m * k}u;
    const uint8_t *weight = rhs + matrix * {n * k}u;
    const int64_t exponent = (int64_t)lhs_exp[{lhs_index}] + rhs_exp[{rhs_index}];
    if (!atlas_scale_admitted(exponent)) return -3;
    const uint16_t scale = atlas_scale_word(exponent);
    uint16_t tile_scale[{cols}];
    for (size_t j = 0; j < {cols}u; ++j) tile_scale[j] = scale;
    for (size_t row = 0; row < {m}u; row += {rows}u) {{
      const size_t mr = {m}u - row < {rows}u ? {m}u - row : {rows}u;
      for (size_t col = 0; col < {n}u; col += {cols}u) {{
        const size_t nr = {n}u - col < {cols}u ? {n}u - col : {cols}u;
        int status;
{calls}
        for (size_t i = 0; i < mr; ++i) {{
          for (size_t j = 0; j < nr; ++j) {{
            const size_t physical = (j / {group}u) * {rows * group}u + i * {group}u + j % {group}u;
            const uint16_t word = ctx->result[physical];
            if (!atlas_readout_admitted(word, 0)) return -3;
            result[(matrix * {m}u + row + i) * {n}u + col + j] = atlas_float((uint32_t)word << 16);
          }}
        }}
      }}
    }}
  }}
  return 0;
}}
"""


def _address(address):
    return f"(void *)(uintptr_t)UINT64_C({address})"


def _driver(deployment, workspace, sources):
    outputs = deployment["outputs"]
    host_map = deployment["host_map"]
    adapter = f"""#pragma once
#include "capsule_combined.h"
#define MERLIN_DEPLOYMENT_IMEM_BASE UINT64_C({host_map['imem_address']})
#define MERLIN_DEPLOYMENT_CSR_BASE UINT64_C({host_map['csr_address']})
#define MERLIN_DEPLOYMENT_IMEM_BYTES {host_map['imem_bytes']}u
#define MERLIN_DEPLOYMENT_MAX_POLLS {deployment['max_polls']}u
_Static_assert(MERLIN_DEPLOYMENT_MAX_POLLS <= SIZE_MAX, "host poll budget exceeds size_t");
int merlin_deployment_bind(atlas_host *, atlas_tile_memory_io, size_t);
int merlin_deployment_run(void);
typedef struct {{ uintptr_t address; size_t bytes; const char *name; const char *role; }} atlas_authored_hash_range;
extern const atlas_authored_hash_range merlin_deployment_hash_ranges[];
extern const size_t merlin_deployment_hash_count;
"""
    hashes = ",\n  ".join(f"{{{row['address']}u, {row['bytes']}u, \"{row['id']}\", \"{row['role']}\"}}" for row in outputs)
    policy = deployment["provider"].get("imem_residency")
    if policy:
        storage = (f"static uint32_t imem_copy[{policy['copy_words']}];\n"
                   f"static atlas_host_image_slot image_slots[{policy['slots']}];\n")
        keep = f"imem_copy, {policy['copy_words']}u, image_slots, {policy['slots']}u"
    else:
        storage, keep = "", "NULL, 0, NULL, 0"
    return adapter, f"""
{storage}static atlas_authored_context driver;
const atlas_authored_hash_range merlin_deployment_hash_ranges[] = {{
  {hashes}
}};
const size_t merlin_deployment_hash_count = {len(outputs)}u;
int merlin_deployment_bind(atlas_host *host, atlas_tile_memory_io io, size_t polls) {{
  if (!host || !io.write || !io.read || polls < MERLIN_DEPLOYMENT_MAX_POLLS) return -1;
  int status = atlas_host_keep_images(host, {keep});
  if (status) return status;
  driver.host = host;
  driver.io = io;
  driver.polls = polls;
  return 0;
}}
int merlin_deployment_run(void) {{
  if (!driver.host || driver.host->active) return -1;
  static const void *const inputs[] = {{{', '.join(_address(addr) for addr in sources)}}};
  static void *const outputs[] = {{{', '.join(_address(row['address']) for row in outputs)}}};
  return merlin_forward(&driver, inputs, outputs, {_address(workspace['address'])}, {workspace['bytes']}u);
}}
"""


def _quantize_phase(entry, quantizer, writes):
    fixed, groups = _quantizer_contract(quantizer)
    return emit_pack(entry, count=prod(quantizer.input.type.get_shape()),
                     fixed=fixed, groups=groups, dtype=_dtype(quantizer.input)[0],
                     code_index=writes.index(quantizer.results[0]),
                     exponent_index=writes.index(quantizer.results[1]))


def _device_quantize_phase(tiles, op, entry, writes, *, view=None):
    selection = tiles.selection
    geometry = selection.geometry
    _quantizer_contract(op)
    plan = authored_quantize.plan_for(op, _literals(op), geometry.input_base)
    if plan is None:
        raise ValueError("activation quantizer has no device plan")
    mapping = None
    if view is not None:
        from merlin.runtime.view_map import dense_strides

        shape = tuple(view.get("shape", op.input.type.get_shape()))
        strides = tuple(view["strides"])
        if strides != dense_strides(shape):
            if plan.dtype != "bf16" or not plan.batches():
                raise ValueError("forwarded quantizer input requires batched BF16 uploads")
            mapping = shape, strides
    outputs = [writes.index(result) for result in op.results]

    def materialize(image_plan):
        key = ("quantizer", image_plan)

        def build(work):
            image, ports = authored_quantize.lower_image(image_plan, selection.design, geometry,
                                                         selection.binaries, work)
            return image, ports, True, None, work

        index, _, _, _, _ = tiles.image(key, build)
        return index

    batches = plan.batches()
    if not batches:
        split = plan.split()
        if not split:
            raise ValueError("activation quantizer has no device batches")
        partial, pack = split
        first, second = materialize(partial), materialize(pack)
        source = authored_quantize.split_source(partial, pack, (first, second), entry, outputs)
        return source, ([dict(image=first, groups=1, **partial.traffic())] * (2 * pack.groups)
                        + [dict(image=second, groups=pack.groups, **pack.traffic())])

    helpers, launches, dispatches = {}, [], []
    start = 0
    for batch in batches:
        index = materialize(batch)
        helper = f"{entry}_batch_{start if mapping else index}"
        helpers[helper] = authored_quantize.source(batch, index, helper, outputs, mapping, start)
        dispatches.append((helper, start))
        launches.append(dict(image=index, groups=batch.groups, **batch.traffic()))
        start += batch.elements
    if len(batches) == 1:
        source = authored_quantize.source(plan, launches[0]["image"], entry, outputs, mapping)
    else:
        source = authored_quantize.batch_source(plan, entry, outputs, helpers, dispatches, mapped=mapping is not None)
    return source, launches


def _attention_groups(tiles, panels, total, score_scale):
    readout = QK_SCALE.name if score_scale else "scale"
    geometry = tiles.selection.geometry
    window = min(geometry.output_slots, geometry.input_slots * geometry.result_bytes
                 // (2 * panels * geometry.register_bytes + geometry.tile_n * 2))
    best, high = None, min(total, window)
    limit = high if tiles.selection.onchip else total

    def plan(count):
        sizes = [count] * (total // count) + [total % count] * bool(total % count)
        images = {size: _tile_image(tiles, panels, False, readout, 1, size) for size in dict.fromkeys(sizes)}
        admitted = all(tiles.admits(*image, layout_optional=size > high)
                       for size, image in images.items() if size > 1)
        return (sizes, images) if admitted else None

    def admit(count):
        nonlocal best
        if candidate := plan(count):
            best = candidate
            return True
        return False

    _search_counts(2, high, limit, admit)
    if best is None:
        return None
    sizes, images = best
    return sizes, {size: tiles.image(*image)[0] for size, image in images.items()}


def _streamed_attention(geometry, shape, sizes, images, entry):
    batch, m, n, k, shared = shape
    lhs_index, rhs_index = ("0" if whole else "matrix" for whole in shared)
    rows, cols = geometry.tile_m, geometry.tile_n
    group = cols // geometry.result_registers
    count = max(sizes)
    dispatch = []
    for position, (size, index) in enumerate(sorted(images.items(), reverse=True)):
        call = (f"atlas_tiles_{index}(ctx, activation, weight, {k}u, activation_rows, weight_rows, tile_scale)"
                if size > 1 else f"atlas_tile_{index}(ctx, activation[0], weight[0], {k}u, 0u, activation_rows[0], "
                                 "weight_rows[0], tile_scale)")
        condition = "" if position + 1 == len(images) else f"if (queued == {size}u) "
        dispatch.append(f"        {'else ' if position else ''}{condition}status = {call};")
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  const uint8_t *lhs = inputs[0], *rhs = inputs[2];
  const int32_t *lhs_exp = inputs[1], *rhs_exp = inputs[3];
  float *result = outputs[0];
  const uint8_t **activation = ctx->activation, **weight = ctx->weight;
  size_t *activation_rows = ctx->activation_rows, *weight_rows = ctx->weight_rows, *origin = ctx->origin;
  uint16_t *tile_scale = ctx->tile_scale;
  size_t queued = 0;
  for (size_t matrix = 0; matrix < {batch}u; ++matrix) {{
    const int64_t exponent = (int64_t)lhs_exp[{lhs_index}] + rhs_exp[{rhs_index}];
    if (!atlas_scale_admitted(exponent)) return -3;
    const uint16_t scale = atlas_scale_word(exponent);
    for (size_t row = 0; row < {m}u; row += {rows}u) {{
      for (size_t col = 0; col < {n}u; col += {cols}u) {{
        activation[queued] = lhs + matrix * {m * k}u + row * {k}u;
        weight[queued] = rhs + matrix * {n * k}u + col * {k}u;
        activation_rows[queued] = {m}u - row < {rows}u ? {m}u - row : {rows}u;
        weight_rows[queued] = {n}u - col < {cols}u ? {n}u - col : {cols}u;
        origin[queued] = (matrix * {m}u + row) * {n}u + col;
        for (size_t j = 0; j < {cols}u; ++j) tile_scale[queued * {cols}u + j] = scale;
        if (++queued < {count}u && !(matrix + 1 == {batch}u && row + {rows}u >= {m}u && col + {cols}u >= {n}u)) continue;
        int status;
{chr(10).join(dispatch)}
        if (status) return status;
        for (size_t tile = 0; tile < queued; ++tile) {{
          for (size_t i = 0; i < activation_rows[tile]; ++i) {{
            for (size_t j = 0; j < weight_rows[tile]; ++j) {{
              const size_t physical = tile * {rows * cols}u + (j / {group}u) * {rows * group}u + i * {group}u + j % {group}u;
              const uint16_t word = ctx->result[physical];
              if (!atlas_readout_admitted(word, 0)) return -3;
              result[origin[tile] + i * {n}u + j] = atlas_float((uint32_t)word << 16);
            }}
          }}
        }}
        queued = 0;
      }}
    }}
  }}
  return 0;
}}
"""


def _attention_phase(tiles, adapter, operation, entry, *, score_scale=False):
    geometry = tiles.selection.geometry
    shape = _attention_contract(operation)
    batch, m, n, k = shape[:4]
    per_matrix = -(-m // geometry.tile_m) * -(-n // geometry.tile_n)
    segments = list(geometry.segments(k))
    groups = (_attention_groups(tiles, segments[0][0], batch * per_matrix, score_scale)
              if len(segments) == 1 and batch * per_matrix > 1 else None)
    if groups is not None:
        sizes, images = groups
        return _streamed_attention(geometry, shape, sizes, images, entry), [images[size] for size in sizes]
    reuse = m > geometry.tile_m or n > geometry.tile_n or (batch > 1 and all(shape[4]))
    selected = _tiles(tiles, k, bias=False, first_masks=(1, 0) if reuse else (1,), score_scale=score_scale)
    launches = [images[int(row == col == 0 and (matrix == 0 or not all(shape[4])))] if len(images) > 1
                else next(iter(images.values()))
                for matrix in range(batch) for row in range(0, m, geometry.tile_m)
                for col in range(0, n, geometry.tile_n) for _, images in selected]
    return _attention(geometry, shape, selected, entry), launches


def _linear_phase(tiles, adapter, operation, entry, *, packed=False):
    geometry = tiles.selection.geometry
    quantizer = operation.lhs_codes.owner
    if not isinstance(quantizer, QuantizeActOp):
        raise ValueError("authored linear requires a typed activation quantizer")
    shape = _linear_contract(adapter, quantizer, operation)
    m, n, k, _ = shape
    per_channel = _dtype(operation.rhs_exp)[1] == [n, 1]
    bias = operation.bias is not None
    bias_mask = 2 if bias else 0
    masks = [1 + bias_mask]
    if not per_channel and n > geometry.tile_n:
        masks.append(bias_mask)
    if m > geometry.tile_m and 0 not in masks:
        masks.append(0)
    widen = _dtype(operation.result)[0] == "f32"
    row_tiles = -(-m // geometry.tile_m)
    plan = _row_batches(tiles, k, bias=bias, masks=masks, row_tiles=row_tiles)
    single = len(list(geometry.segments(k))) == 1
    row_count = plan[0] if plan is not None else 1 if single else None
    col_tiles = -(-n // geometry.tile_n)
    # Resident packed weights keep one column tile per image.
    columns = None if row_count is None or packed else _column_streams(
        tiles, k, bias=bias, col_tiles=col_tiles, row_sizes=sorted({row_count, row_tiles % row_count} - {0}))
    if columns is not None:
        width, admitted = columns
        used = [(min(width, col_tiles - first), min(row_count, row_tiles - row))
                for first in range(0, col_tiles, width) for row in range(0, row_tiles, row_count)]
        images = {use: tiles.image(*admitted[use])[0] for use in dict.fromkeys(used)}
        return _column_linear(geometry, shape, operation, per_channel, entry, widen=widen, width=width,
                              row_count=row_count, images=images), [images[use] for use in used]
    if plan is not None:
        count, admitted = plan
        used = [(min(count, row_tiles - first), 0 if first else int(per_channel or col == 0) + bias_mask)
                for col in range(0, n, geometry.tile_n) for first in range(0, row_tiles, count)]
        singles = tuple(mask for mask in masks if (1, mask) in used and 1 not in admitted)
        selected = _tiles(tiles, k, bias=bias, first_masks=singles, resident=packed) if singles else None
        images = {}
        for size, mask in dict.fromkeys(used):
            if size == 1 and 1 not in admitted:
                images[size, mask] = selected[0][1][mask]
            else:
                key, build = admitted[size][mask]
                images[size, mask] = (tiles.resident(key) if packed else tiles.image(key, build))[0]
        launches = [images[use] for use in used]
        return _linear(geometry, shape, operation, selected, per_channel, entry, widen=widen,
                       batched=(count, images), packed=packed), launches
    selected = _tiles(tiles, k, bias=bias, first_masks=masks, resident=packed)
    launches = [images[0 if row else int(per_channel or col == 0) + bias_mask] if len(images) > 1
                else next(iter(images.values()))
                for col in range(0, n, geometry.tile_n) for row in range(0, m, geometry.tile_m)
                for _, images in selected]
    return _linear(geometry, shape, operation, selected, per_channel, entry, widen=widen, packed=packed), launches


_HOST_BUILDERS = {"quantize_act": _quantize_phase}
_DEVICE_BUILDERS = {"qlinear": _linear_phase, "qconv2d": _linear_phase,
                    "qk_matmul": _attention_phase, "pv_matmul": _attention_phase}


def _packed_parameters(mixed, selection):
    """Admit a packed representation only when it serves every placed user."""
    from .authored_images import ImageTiles

    adapter = mixed.adapter
    consumers = defaultdict(list)
    for region, step in zip(mixed.manifest["regions"], mixed.graph.steps, strict=True):
        storage = [mixed.graph.storage(slot) for slot in step.inputs]
        slots = set(storage).intersection(adapter.constants)
        if not slots:
            continue
        keys = region["operations"]
        row = family(adapter.intrinsics.get(keys[0], ("",))[0]) if len(keys) == 1 else None
        operation = adapter.nodes[keys[0]] if (step.target == "device" and row is not None
                                                and row.name in ("qlinear", "qconv2d")) else None
        for slot in slots:
            eligible = (operation is not None and storage.count(slot) == 1 and slot in step.inputs
                        and adapter.slots[slot] is operation.rhs_codes)
            consumers[slot].append(operation if eligible else None)
    packed = set()
    for slot, uses in consumers.items():
        if slot in adapter.returns or None in uses:
            continue
        planned = ImageTiles(selection, building=False)
        try:
            for operation in uses:
                _linear_phase(planned, adapter, operation, "packed_weight_probe")
            for key in planned:
                selection.resident_weights(key)
        except (ValueError, subprocess.CalledProcessError):
            continue
        packed.add(slot)
    return packed


def _host_phase(directory, entry, reads, writes, ops, profile, members):
    rv64, params, temporary_bytes = compile_region(directory, entry, reads, writes, ops, profile)
    objcopy = llvm_tool("llvm-objcopy")
    rv64 = rename_phase(rv64, directory, entry, objcopy)

    native_dir = directory / "native"
    native_dir.mkdir()
    (native_dir / "host.llvm.mlir").write_bytes((directory / "host.llvm.mlir").read_bytes())
    record = json.loads((directory / "compile.json").read_text())
    compiler = shlex.split(os.environ.get("ATLAS_AUTHORED_HOST_CC", "cc"))
    triple = subprocess.check_output([*compiler, "-dumpmachine"], text=True).strip()
    native = link_input(native_dir, record, parameter_count=len(params) + bool(temporary_bytes),
                        target_triple=triple, object_flags=_native_object_flags(triple, ops))
    native = rename_phase(native, native_dir, entry, objcopy)
    phase = dict(entry=entry, rv64=f"{entry}.rv64.o", native=f"{entry}.native.o")
    members[f"handoff/{phase['rv64']}"] = rv64.read_bytes()
    members[f"handoff/{phase['native']}"] = native.read_bytes()
    return phase, params, temporary_bytes


def _retry_layout(make_tiles, publish, *, replan=None):
    """Refuse layout-optional images until the layout fits, or raise the first overflow with the last as context."""
    refusals, first = set(), None
    for attempt in count():
        tiles = make_tiles()
        tiles.layout_refusals = refusals
        try:
            return publish(tiles, attempt)
        except DeviceWindowOverflow as error:
            first = first or error
            if not tiles.selection.exclude_largest(tiles):
                raise first
            if replan is not None:
                replan()


def qualify_onchip(adapter):
    """Size the full linked layout while optional device sites can still fall back."""
    selection = adapter.image_selection

    def replan():
        adapter.staged.clear()
        if hasattr(adapter, "layouts"):
            adapter.layouts.clear()
            adapter.layout_inputs.clear()
        adapter._place()

    with TemporaryDirectory(prefix="atlas-onchip-layout-") as directory:
        def publish(tiles, attempt):
            mixed = MixedProgram(adapter, _describe(adapter, views=adapter.views), "")
            _publish_application(mixed, Path(directory) / str(attempt) / "application", clock=1,
                                 runtime=data_root() / "runtime", tiles=tiles, window_only=True)

        _retry_layout(lambda: selection.publication(selection.design, selection.binaries,
                                                    onchip=True, target_memory=None), publish, replan=replan)


def qualify_chains(mixed):
    """Check the linked DDR footprint before saving the selected dispatches."""
    selection = mixed.adapter.image_selection
    with TemporaryDirectory(prefix="atlas-chain-layout-") as directory:
        publish_application(mixed, selection.design, Path(directory) / "application", clock=1,
                            binaries=selection.binaries, runtime=data_root() / "runtime",
                            target_memory=selection.target_memory, window_only=True)


def publish_application(mixed, design, out, *, clock, binaries, runtime, onchip=False, target_memory=None,
                        window_only=False):
    selection = mixed.adapter.image_selection
    if selection is None:
        raise ValueError("application placement requires an image selection target")
    def make_tiles():
        return selection.publication(design, binaries, onchip=onchip, target_memory=target_memory)

    if onchip:
        _publish_application(mixed, out, clock=clock, runtime=runtime, tiles=make_tiles())
        return

    def publish(packed, host_root=None):
        def packed_tiles():
            tiles = make_tiles()
            tiles.packed_weights = packed
            return tiles

        host_phases = {}
        _retry_layout(packed_tiles, lambda tiles, _: _publish_application(
            mixed, out, clock=clock, runtime=runtime, tiles=tiles, host_phases=host_phases, host_root=host_root,
            window_only=window_only))

    packed = _packed_parameters(mixed, selection)
    try:
        publish(packed)
    except DeviceWindowOverflow as error:
        if not packed:
            raise
        # Panel padding and resident image variants must fit the existing window.
        with TemporaryDirectory(prefix="atlas-dense-parameters-") as directory:
            try:
                publish(set(), Path(directory))
            except DeviceWindowOverflow:
                raise error


def _publish_application(mixed, out, *, clock, runtime, tiles, window_only=False, host_root=None, host_phases=None):
    adapter, manifest = mixed.adapter, mixed.manifest
    layouts = getattr(adapter, "layouts", {})
    affine_views = manifest.get("affine_views", {})
    selection = tiles.selection
    geometry = selection.geometry
    host_root = out.parent if host_root is None else host_root
    inputs = (*adapter.inputs, *adapter.constants)
    types = {slot: Param(slot, str(value.type.element_type), value.type.get_shape())
             for slot, value in adapter.slots.items() if hasattr(value.type, "get_shape")}
    phases, entries, sources, members, sequences = [], [], [], {}, []
    if host_phases is None:
        host_phases = {}
    aliases = {}
    host_temporaries = {}
    calls = [dict(placement="accelerator" if step.target == "device" else "host",
                  context_index=i, launches_per_invocation=0) for i, step in enumerate(mixed.graph.steps)]
    for index, (region, step) in enumerate(zip(manifest["regions"], mixed.graph.steps, strict=True)):
        launches = []
        ops = [adapter.nodes[key] for key in region["operations"]]
        entry = f"atlas_phase_{index}"
        reads = [adapter.slots[key] for key in step.inputs]
        writes = [adapter.slots[key] for key in step.outputs]
        implementation = adapter.intrinsics.get(region["operations"][0], ("",))[0] if len(ops) == 1 else ""
        row = family(implementation) or vpu_family(implementation)
        if step.target == "device" and len(ops) > 1:
            from .connected import phase

            dispatch = adapter.chains[tuple(region["operations"])]

            def operands(op):
                if op in adapter.reductions:
                    return adapter.staged[op][2]
                if isinstance(op, GenericOp):
                    _, chain = vpu_match(op)
                    return chain[0].inputs
                return op.operands

            expected_inputs = list(dict.fromkeys(v for op in ops for v in operands(op) if v.owner not in ops))
            block = dispatch.regions[0].block
            *body, end = block.ops
            values = dict(zip(block.args, expected_inputs, strict=True))
            for op, tile in zip(ops, body, strict=True):
                if [values[v] for v in tile.operands] != list(operands(op)):
                    raise ValueError("chain member operands differ from the source")
                values.update(zip(tile.results, op.results, strict=True))
            if (reads != expected_inputs or writes != [values[v] for v in end.operands]
                    or [v.type for v in reads] != [v.type for v in dispatch.operands]):
                raise ValueError("chain differs from its placed dispatch")
            source, launches, details = phase(tiles, adapter, dispatch, entry)
            sources.append(source)
            entries.append((entry, None))
            calls[index].update(details, launches_per_invocation=1)
        elif implementation == dense_alias.IMPLEMENTATION:
            op, = ops
            if reads != [adapter.dense_aliases[op]] or writes != list(op.results):
                raise ValueError("same-order view differs from its bound source and result")
            aliases[step.outputs[0]] = step.inputs[0]
            site, = op.attributes["prov.original_sites"]
            calls[index].update(elided_sites=[site.data], source_buffer=step.inputs[0])
            entries.append((entry, None))
        elif step.target == "host" and row is not None and row.name in _HOST_BUILDERS:
            sources.append(_HOST_BUILDERS[row.name](entry, ops[0], writes))
            entries.append((entry, None))
        elif step.target == "device" and len(ops) == 1 and ops[0] in getattr(adapter, "gathers", {}):
            from .authored_gather import gather_phase

            op, = ops
            operands, selected, plan = adapter.gathers[op]
            if implementation != selected or tuple(reads) != operands or writes != list(op.results):
                raise ValueError("gather differs from its authenticated dense boundary")
            site, = op.attributes["prov.original_sites"]
            table_slot = step.inputs[-1]
            parameter = table_slot if not selection.onchip and table_slot in adapter.constants else None
            if selected == "static_gather":
                source, launches, dma_bytes = gather_phase(tiles, plan, entry, parameter=parameter)
                details = dict(source_gather_map=adapter.gather_sites[site.data]["mapping"],
                               dma_bytes_per_invocation=2 * dma_bytes)
            elif selected == "live_gather":
                from .live_gather_device import live_gather_phase

                source, launches, dma_bytes = live_gather_phase(tiles, plan, entry, parameter=parameter)
                details = dict(index_input=step.inputs[0], dma_bytes_per_invocation=dma_bytes)
            else:
                raise ValueError("unknown gather implementation")
            if parameter is not None:
                details["table_parameter"] = parameter
            sources.append(source)
            entries.append((entry, None))
            calls[index].update(details, family=selected, source_sites=[site.data], launches_per_invocation=len(launches))
        elif step.target == "device" and row is not None and isinstance(ops[0], QuantizeActOp):
            if len(ops) != 1 or reads != list(ops[0].operands) or set(writes) != set(ops[0].results):
                raise ValueError("activation quantizer must publish its source operand and both results")
            source, quantizer_launches = _device_quantize_phase(
                tiles, ops[0], entry, writes, view=affine_views.get(step.inputs[0]))
            launches = [batch["image"] for batch in quantizer_launches]
            sources.append(source)
            finite = sum(batch["load_bytes"] + batch["store_bytes"] for batch in quantizer_launches)
            extra = sum(batch["groups"] * batch["exceptional_group_load_bytes"] for batch in quantizer_launches)
            source_site, = ops[0].attributes["prov.original_sites"]
            reference_site = adapter.quantizer_reference_sites[source_site.data]
            calls[index].update(family=row.name, launches_per_invocation=len(launches),
                                dma_bytes_per_invocation=finite, dma_max_bytes_per_invocation=finite + extra,
                                quantizer_launches=quantizer_launches, source_sites=[source_site.data],
                                reference_sites=[reference_site])
            entries.append((entry, None))
        elif step.target == "device" and row is not None and row.cast:
            op, = ops
            match = vpu_match(op)
            if (match is None or match[0] != row or reads != list(op.inputs)
                    or writes not in ([], list(op.results))):
                raise ValueError("authored cast differs from the placed typed source")
            # A fused consumer may leave the placed cast without a live result.
            source, launches, (load_bytes, store_bytes) = _cast_phase(
                tiles, row, op.results[0].type.get_shape(), entry, discard=not writes)
            sources.append(source)
            calls[index].update(family=row.name, launches_per_invocation=len(launches),
                                dma_bytes_per_invocation=load_bytes + store_bytes,
                                dma_load_bytes_per_invocation=load_bytes, dma_store_bytes_per_invocation=store_bytes,
                                source_sites=[site.data for site in op.attributes["prov.original_sites"]])
            entries.append((entry, None))
        elif step.target == "device" and row is QK_SCALE:
            producer = adapter.qk_scales[ops[0]]
            if reads != list(producer.operands):
                raise ValueError("QK score scale differs from its contraction's operand order")
            source, launches = _attention_phase(tiles, adapter, producer, entry, score_scale=True)
            sources.append(source)
            calls[index].update(family=row.name, launches_per_invocation=len(launches),
                                source_sites=[site.data for site in ops[0].attributes["prov.original_sites"]],
                                unit=selection.unit, fused_producer_site=producer.attributes["prov.original_sites"].data[0].data)
            entries.append((entry, None))
        elif step.target == "device" and row is not None and row.fp32_binary:
            op = ops[0]
            if reads != list(adapter.covered_inputs(op)):
                raise ValueError("FP32 phase differs from its bound source operand order")
            match = adapter.fp32_binaries[op]
            producer = adapter.fp32_cast_producers.get(op, op)
            layout = adapter.fp32_layout(op)
            rotary = layout["rotary"]
            source, launches, dma_bytes = _fp32_phase(tiles, match, op, entry, **layout)
            sources.append(source)
            calls[index].update(family=row.name, launches_per_invocation=len(launches),
                                dma_bytes_per_invocation=dma_bytes)
            if rotary:
                calls[index]["source_families"] = {
                    site.data: name for arithmetic, name in zip(rotary, ("fp32_sub", "fp32_add"), strict=True)
                    for site in arithmetic.attributes["prov.original_sites"]}
                if op in adapter.split_rotations:
                    maps = adapter.split_rotations[op]
                    calls[index]["product_operand_maps"] = maps
                    calls[index]["source_families"].update(dict.fromkeys(maps, "fp32_mul"))
                    producer_views = tuple(value.owner.inputs[0].owner for value in rotary[0].inputs)
                else:
                    producer_views = ()
                calls[index]["elided_sites"] = sorted({
                    site.data for member in (*adapter._rotary_cover[producer], *producer_views, producer)
                    for site in member.attributes.get("prov.original_sites", ())
                    if site.data not in calls[index]["source_families"]})
            else:
                calls[index]["source_sites"] = [site.data for site in producer.attributes["prov.original_sites"]]
                if len(row.inputs) > 1:
                    calls[index]["source_operand_maps"] = match[1]
                if producer in adapter.fp32_split_sites:
                    calls[index]["elided_sites"] = sorted({
                        site.data for view in adapter.fp32_split_sites[producer]
                        for site in view.attributes["prov.original_sites"]})
            for cast in adapter.fp32_casts.get(op, ()):
                cast_row, _ = vpu_match(cast)
                site, = cast.attributes["prov.original_sites"]
                calls[index].setdefault("source_families", {})[site.data] = cast_row.name
            entries.append((entry, None))
        elif step.target == "device" and row is not None and row.sequence:
            if row.plan == "staged_row":
                match = adapter.staged[ops[0]]
                mapping = None
                if ops[0] in adapter.reductions:
                    mapping, calls[index]["reduction_interface"] = adapter.reductions[ops[0]]
                if reads != match[2]:
                    raise ValueError("a VPU phase differs from its source operand order")
                source, launches, dma_bytes = _staged_phase(tiles, match, ops[0], entry, mapping=mapping)
            else:
                literal = adapter.vpu_literal(ops[0])
                _, chain = vpu_match(ops[0], literal)
                operands = list(chain[0].inputs)
                if literal is not None:
                    operands.pop(literal["operand"])
                if reads != operands:
                    raise ValueError("a VPU phase differs from its source operand order")
                maps = vpu_operand_maps(row, chain[0])
                shape = ops[0].results[0].type.get_shape()
                if maps != (tuple(range(len(shape))),) * len(maps):
                    calls[index]["source_operand_maps"] = maps
                if literal is not None:
                    calls[index]["source_literal"] = literal
                input_views = tuple(affine_views.get(slot) for slot in step.inputs)
                source, launches, dma_bytes = _vpu_phase(
                    tiles, row, ops[0], entry, operand_maps=maps, literal=literal, input_views=input_views)
            sources.append(source)
            calls[index].update(family=row.name, launches_per_invocation=len(launches),
                                dma_bytes_per_invocation=dma_bytes,
                                source_sites=[site.data for site in ops[0].attributes["prov.original_sites"]])
            entries.append((entry, None))
        elif step.target == "device" and len(ops) == 1 and ops[0] in layouts:
            op, = ops
            if reads != list(adapter.layout_inputs[op]) or writes != list(op.results):
                raise ValueError("device layout differs from its dense source boundary")
            match, parts = layouts[op]
            source, launches, dma_bytes = _layout_phase(tiles, match, op, entry, parts=parts)
            sources.append(source)
            entries.append((entry, None))
            site, = op.attributes["prov.original_sites"]
            calls[index].update(family=match[0].name, source_sites=[site.data], **match[1],
                                launches_per_invocation=len(launches), dma_bytes_per_invocation=dma_bytes)
        elif step.target == "device":
            if len(ops) != 1 or reads != list(ops[0].operands):
                raise ValueError("authored contraction differs from placed operand order")
            if row is None or row.placement != "device":
                raise ValueError("the Atlas device phase requires one typed contraction")
            parameter = step.inputs[2] if row.name in ("qlinear", "qconv2d") else None
            if parameter in tiles.packed_weights:
                source, launches = _linear_phase(tiles, adapter, ops[0], entry, packed=True)
                calls[index]["weight_parameter"] = parameter
            else:
                source, launches = _DEVICE_BUILDERS[row.name](tiles, adapter, ops[0], entry)
            sources.append(source)
            calls[index].update(launches_per_invocation=len(launches), unit=selection.unit)
            entries.append((entry, None))
        else:
            if index not in host_phases:
                objects = {}
                phase, params, temporary_bytes = _host_phase(host_root / f"host-{index}", entry, reads, writes,
                                                          ops, HostProfile.load(runtime.parent), objects)
                host_phases[index] = phase, params, temporary_bytes, objects
            phase, params, temporary_bytes, objects = host_phases[index]
            members.update(objects)
            phases.append(phase)
            entries.append((entry, params))
            if temporary_bytes:
                host_temporaries[entry] = temporary_bytes
        sequences.append(launches)
    if not tiles:
        raise ValueError("the authored deployment needs an Atlas device contraction")
    graph, returns, entries = dense_alias.bind_driver(mixed.graph, adapter.returns, inputs, types, entries, aliases)
    driver = static_driver(graph, inputs=inputs, returns=returns, types=types, entries=entries,
                           host_temporaries=host_temporaries)
    placement, plans, workspace, params, offsets = _layout(
        adapter, types, tiles, sequences=sequences, clock=clock, workspace_bytes=driver.workspace_bytes, calls=calls)
    if window_only:
        return
    mapped = {row["id"]: row["address"] for row in placement["inputs"]}
    mapped.update({key: placement["parameters"]["address"] + offset for key, offset in offsets.items()})
    header, binding = _driver(placement, workspace, [mapped[key] for key in inputs])
    headers = runtime_headers(runtime)
    combined_h = (headers["atlas_host_layout.h"] + headers["atlas_host.h"].replace('#include "atlas_host_layout.h"', ""))
    source = '#include "deployment_adapter.h"\n' + (runtime / "atlas_host.c").read_text().replace('#include "atlas_host.h"', "")
    _, images, ports, vpu, residency = zip(*tiles.values(), strict=True)
    source += driver.source + _tile_source(geometry, images, ports, vpu, residency, tiles) + "\n".join(sources) + binding
    members.update({
        "deployment.json": placement, "application-c.json": {},
        "handoff/abi.json": {"source": "capsule_combined.c", "header": "capsule_combined.h", "host_phases": phases},
        "handoff/capsule_combined.c": source.encode(), "handoff/capsule_combined.h": combined_h.encode(),
        "handoff/deployment_adapter.h": header.encode(), "handoff/parameters.bin": params,
    })
    for index, (image, plan) in enumerate(zip(images, plans, strict=True)):
        members[f"tiles/{index}/program.bin"] = image
        members[f"tiles/{index}/execution_plan.json"] = plan
    inventory = {name: _write(out, name, value) for name, value in members.items()}
    _write(out, "manifest.json", {"schema": "atlas.oot.application.v1", "mixed_sha256": mixed.program_sha256,
                                  "stage_artifacts": inventory})
