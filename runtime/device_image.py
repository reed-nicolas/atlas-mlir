"""Replay raw Atlas tile images on the pinned penguin-perfmodel."""

from math import prod
from pathlib import Path

from xdsl.dialects.builtin import Float8E4M3FNType, TensorType, bf16

from atlas_mlir.exactness.penguin_model import bus_target, penguin_identity, run_program
from atlas_mlir_native.layout import pack_bf16_pair_halves, unpack_bf16_pair_halves
from atlas_mlir_native.tile_abi import MAPPING


def _ports(rows, types):
    ports = []
    for index, (row, tensor) in enumerate(zip(rows, types, strict=True)):
        fp8 = isinstance(tensor.element_type, Float8E4M3FNType)
        size = prod(tensor.get_shape()) * (1 if fp8 else 2)
        layout = "row_major" if fp8 else "bf16_column_halves"
        dtype = "fp8_e4m3fn" if fp8 else "bf16"
        address = row["address"]
        if (row["index"] != index or row["bytes"] != size or row["layout"] != layout or row["dtype"] != dtype
                or type(address) is not int or address % size or bus_target(address, size)[0] != "dram"):
            raise ValueError(f"Atlas image ABI port {index} differs from its typed tile")
        ports.append((address, size))
    return ports


def bind_image(image, signature, *, design):
    m, n, k = design.software["mappings"][MAPPING]["tile"]
    if (design.name != "atlas" or image.record["mapping"] != MAPPING
            or image.abi["schema"] != "atlas.oot.tile-abi.v1"
            or not 0 < len(image.code) <= design.software["configuration"]["imem_bytes"]):
        raise ValueError("expected an Atlas MXU1 tile image")

    inputs, outputs = signature.inputs.data, signature.outputs.data
    fp8 = Float8E4M3FNType()
    result = TensorType(bf16, (m, n))
    if (inputs[:2] != (TensorType(fp8, (m, k)), TensorType(fp8, (n, k)))
            or inputs[2:] not in ((), (result,)) or outputs != (result,)):
        raise ValueError("expected a single MXU1 tile with an optional BF16 seed")
    sources = _ports(image.abi["inputs"], inputs)
    sinks = _ports(image.abi["outputs"], outputs)
    spans = sorted(sources + sinks)
    if any(address + size > next_address for (address, size), (next_address, _) in zip(spans, spans[1:])):
        raise ValueError("overlapping Atlas image ABI ports")
    binary = Path(penguin_identity()["binary"])
    ranges = design.reduction_policy(MAPPING)["encoding"]["admitted_codes"]
    admitted = {code for lo, hi in ranges for code in range(lo, hi + 1)}

    def invoke(values, _context):
        preloads = []
        for i, (value, (address, size)) in enumerate(zip(values, sources, strict=True)):
            if type(value) is not bytes or len(value) != size:
                raise ValueError(f"wrong Atlas tile input byte count for port {i}")
            if i < 2 and not admitted.issuperset(value):
                raise ValueError("FP8 input byte outside the selected MXU1 contract")
            preloads.append((address, value if i < 2 else pack_bf16_pair_halves(value)))
        run = run_program(image.code, dram=preloads, dump_dram=sinks, binary=binary,
                          max_cycles=1_000_000, interlocked=True, timeout=60)
        if not run.halted or run.halt not in ("ebreak", "ecall"):
            raise RuntimeError(f"Penguin image failed: {run.stop}, {run.halt}, {run.error}")
        (base, size), = sinks
        end = base
        stores = sorted((row["addr"], row["bytes"]) for row in run.dma
                        if row["op"] == "store" and row["mem"] == "dram")
        for address, length in stores:
            if address != end:
                raise RuntimeError("Penguin image wrote outside its contiguous output")
            end += length
        if end != base + size:
            raise RuntimeError("Penguin image did not store the declared result")
        return tuple(unpack_bf16_pair_halves(data) for data in run.dram)

    return invoke
