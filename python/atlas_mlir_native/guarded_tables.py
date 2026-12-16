"""Typed, exhaustive proofs for the two integer-table lowering recipes."""

from copy import deepcopy
from dataclasses import replace
from functools import partial
from hashlib import sha256
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from merlin.compiler.placement.guarded import Alternative, select_guarded

from .reference_eval import device
from .table_device import Table, table_phase


def _hash(raw):
    return sha256(raw).hexdigest()


def scaled_words(lut, scales):
    if (lut.dtype != np.float32 or lut.shape != (256,) or scales.dtype != np.int32
            or not scales.size or scales.min() < -126 or scales.max() > 127):
        raise ValueError("unsupported decoder or scale domain")
    raw = lut.view(np.uint32)
    high = (raw >> 16).astype(np.int32)
    nonzero = (high & 32767) != 0
    fields = (high >> 7) & 255
    if np.any(raw & 65535) or np.any(nonzero & ((fields == 0) | (fields == 255))):
        raise ValueError("decoder requires exact normal BF16 words or signed zeros")
    domain = np.unique(scales)[:, None]
    shifted = fields[nonzero] + domain
    if np.any((shifted <= 0) | (shifted >= 255)):
        raise ValueError("scaled decoder would leave the normal range")
    words = (high + np.where(nonzero, domain * 128, 0)).astype("<u2")
    reference = device.bf16_bits(lut * np.exp2(domain.astype(np.float32)))
    if not np.array_equal(words, reference):
        raise ValueError("scaled decoder disagrees with FP32 multiply and BF16 RNE")
    return words


def _reference_row(positions, literal, index, exponent):
    import torch

    logs = torch.tensor(positions, dtype=torch.float32) * float(literal)
    # Avoid CPU-specific FP32 unary approximations. Round each result before its next use.
    angle = (index * logs.double().exp().float()).double()
    pair = torch.cat((angle.sin(), angle.cos())).float().bfloat16().float()
    if not pair.isfinite().all():
        raise ValueError("nonfinite reference table row")
    fraction, power = torch.frexp(pair.abs())
    # Round the normalized significand before enforcing the E4M3 exponent range.
    mantissa = (fraction * 16).round().int() - 8
    magnitude = (power - 1 - exponent + 7) * 8 + mantissa
    normal = (pair.abs() >= torch.finfo(torch.bfloat16).tiny) & (magnitude >= 8)
    codes = magnitude.clamp_max(126) | (pair.signbit().int() << 7)
    return torch.where(normal, codes, 0).byte().numpy()


def packed_rows(positions, literal, exponent, extent, supplier):
    if (positions.dtype != np.int64 or positions.ndim != 1 or not 16 <= positions.size <= 1024
            or positions.size & (positions.size - 1) or not 1 <= extent <= 512
            or not -127 <= exponent <= 127 or not np.isfinite(literal)):
        raise ValueError("unsupported packed row domain")

    def unary(name, x):
        words = (supplier.call_bits(name, int(word)) for word in x.view(np.uint32).flat)
        return np.fromiter(words, dtype=np.uint32).view(np.float32).reshape(x.shape)

    with np.errstate(over="raise", invalid="raise"):
        frequencies = unary("expf", positions.astype(np.float32) * np.float32(literal))
        angles = np.arange(extent, dtype=np.float32)[:, None] * frequencies
        values = np.concatenate([unary(name, angles) for name in ("sinf", "cosf")], axis=1)
    if not np.isfinite(values).all():
        raise ValueError("table contains a nonfinite value")
    codes, scale = device.quantize_act(values, "static", "tensor", "ref", exponent)
    if scale.shape != () or scale.dtype != np.int32 or int(scale) != exponent:
        raise ValueError("unexpected quantizer exponent")
    if codes.shape != (extent, 2 * positions.size) or codes.dtype != np.uint8:
        raise ValueError("unexpected table row layout")
    for index in range(extent):
        if not np.array_equal(codes[index], _reference_row(positions, literal, index, exponent)):
            raise ValueError("table row differs from the ordered source expression")
    return codes.tobytes()


def _unary(op, name):
    from xdsl.dialects.arith import FastMathFlagsAttr
    from .mixed_authored import _at, _stage, _unary_body

    shape = op.results[0].type.get_shape()
    return (op.library_call is None and _at(op, "prov.aten") == f"aten.{name}.default"
            and _stage(op, (f"math.{name}", "linalg.yield"), op.attributes.get("prov.original_sites"),
                       shape, (tuple(range(len(shape))),)) and _unary_body(op)
            and op.body.block.first_op.fastmath == FastMathFlagsAttr("none")
            and op.inputs[0].type == op.results[0].type and str(op.inputs[0].type.element_type) == "f32")


def _packed(adapter, ops, slots):
    from merlin.runtime.host_math_supplier import HostMath, POLICY_PATH
    from atlas_mlir.deployment_stages import _host_math, _QUALIFIED_POLICY
    from .authored_application import _quantizer_contract

    literal_op, _, exp, _, _, mul, _, sine, _, cosine, concat, cast, quant = ops
    literal = adapter.fp32_layout(literal_op)["literal"]
    positions = adapter.constants.get(slots["positions"])
    exponent, _ = _quantizer_contract(quant)
    if (literal is None or positions is None or exponent is None or slots["index"] not in adapter.inputs
            or not all(_unary(op, kind) for op, kind in ((exp, "exp"), (sine, "sin"), (cosine, "cos")))
            or str(mul.inputs[0].type.element_type) != "i64" or mul.inputs[0].type.get_shape() != (1, 1)
            or mul.inputs[1].type.get_shape() != (1, positions.size)
            or mul.results[0].type.get_shape() != (1, positions.size)
            or adapter.fp32_binaries[mul][1] != ((0, None), (0, 1))
            or concat.dim.value.data != 1 or tuple(concat.operands) != (sine.results[0], cosine.results[0])
            or adapter._checked_cast(cast, "f32_to_bf16") is None
            or quant.input.type.get_shape() != (1, 2 * positions.size)
            or _hash(POLICY_PATH.read_bytes()) != _QUALIFIED_POLICY):
        return None
    extent = 100
    with TemporaryDirectory(prefix="table-math-") as directory:
        config = _host_math(Path(directory))
        supplier = HostMath(config["build_dir"])
        value = np.uint32(literal).view(np.float32)
        data = packed_rows(positions, value, exponent, extent, supplier)
    plan = Table(extent, 2 * positions.size, data, _hash(data), exponent)
    return plan, dict(source=slots["positions"], guard=dict(extent=extent, slot_bytes=32), supplier=_QUALIFIED_POLICY,
                      positions=_hash(positions.tobytes()), multiplier=literal, exponent=exponent)


def _scaled(adapter, ops, slots):
    scales, codes, _, lookup, _, product = ops
    lut = adapter.constants.get(slots["lut"])
    stored = adapter.constants.get(slots["scales"])
    scale_plan, code_plan, decoder = [adapter.gathers[op][2] for op in (scales, codes, lookup)]
    shape = codes.results[0].type.get_shape()
    if (lut is None or stored is None or slots["weights"] not in adapter.constants
            or scale_plan.wrap_negative or code_plan.wrap_negative or not decoder.wrap_negative
            or scale_plan.row_bytes != 4 or scale_plan.extent != code_plan.extent
            or scales.results[0].type.get_shape() != (*shape[:-1], 1)
            or str(codes.results[0].type.element_type) != "i8"
            or product.results[0].type.get_shape() != shape
            or str(product.results[0].type.element_type) != "bf16"
            or adapter.fp32_binaries[product][1] != (tuple(range(len(shape))), (*range(len(shape)-1), None))):
        return None
    words = scaled_words(lut, stored)
    data = lut.tobytes()
    plan = Table(prod(shape[:-1]), shape[-1], data, _hash(data))
    plan.check()
    return plan, dict(source=slots["scales"], scales=_hash(stored.tobytes()), cases=words.size, words=_hash(words.tobytes()))


def _admit(adapter, prove, rows, slots):
    try:
        result = prove(adapter, [adapter.nodes[row["key"]] for row in rows], slots)
        if result is None:
            return None
        plan, proof = result
        batches = 1
        while not adapter.image_selection.allows(table_phase, plan, "proof", batches):
            if plan.exponent is not None or plan.rows % 16:
                return None
            plan = replace(plan, rows=plan.rows // 2)
            batches *= 2
        proof.update(digest=plan.digest, rows=plan.rows, width=plan.width, batches=batches)
        adapter.tables[rows[-1]["key"]] = plan
        return proof
    except (ValueError, FloatingPointError):
        return None


def select(adapter, program):
    adapter.tables = {}
    adapter.table_choices = []
    if adapter.image_selection.onchip:
        return []

    def device_row(op, reads, *writes):
        return op, "device", reads, writes

    def unary(source, dest):
        empty = dest + "_empty"
        return (("tensor.empty", "host", (), (empty,)), ("linalg.generic", "host", (source, empty), (dest,)))

    packed = (
        device_row("vpu.fp32_mul", ("positions",), "log"),
        *unary("log", "freq"),
        device_row("atlas.dense_alias", ("index",), "scalar"),
        device_row("atlas.dense_alias", ("freq",), "vector"),
        device_row("vpu.fp32_mul", ("scalar", "vector"), "angle"),
        *unary("angle", "sine"), *unary("angle", "cosine"),
        device_row("aten.cat.default", ("sine", "cosine"), "pair"),
        device_row("aten.to.dtype", ("pair",), "rounded"),
        device_row("atlas.quantize_act", ("rounded",), "codes", "exponent"),
    )
    scaled = (
        device_row("live_gather", ("ids", "scales"), "powers"),
        device_row("live_gather", ("ids", "weights"), "codes"),
        device_row("vpu.u8_to_i64", ("codes",), "indices"),
        device_row("live_gather", ("indices", "lut"), "decoded"),
        device_row("vpu.fp32_integral_exp2", ("powers",), "factors"),
        device_row("vpu.fp32_mul", ("decoded", "factors"), "result"),
    )
    choices = select_guarded(program, (
        Alternative("packed_rows", packed, 5, ("scalar",), partial(_admit, adapter, _packed)),
        Alternative("scaled_words", scaled, 2, ("codes", "powers", "lut"), partial(_admit, adapter, _scaled)),
    ))
    adapter.table_choices = deepcopy(choices)
    return choices


def bind(mixed, tiles, aliases, sources):
    driver, records = [], []
    adapter = mixed.adapter
    selected = mixed.manifest.get("guarded_tables", [])
    if selected != getattr(adapter, "table_choices", []):
        raise ValueError("guarded table selection changed before binding")
    for choice in selected:
        start, end = choice["first"], choice["last"]
        key = mixed.manifest["regions"][end]["operations"][-1]
        plan = adapter.tables[key]
        proof = choice["proof"]
        if ((plan.digest, plan.rows, plan.width, plan.exponent)
                != (proof["digest"], proof["rows"], proof["width"], proof.get("exponent"))):
            raise ValueError("table differs from selected proof")
        reads = [aliases.get(slot, slot) for slot in choice["inputs"]]
        expected = proof["scales"] if plan.exponent is None else proof["positions"]
        if _hash(adapter.constants[proof["source"]].tobytes()) != expected:
            raise ValueError("table source changed after selection")
        if plan.exponent is None and adapter.constants[reads[-1]].tobytes() != plan.data:
            raise ValueError("decoder changed after selection")
        entry = f"atlas_table_{start}"
        source, launches, dma = table_phase(tiles, plan, entry, proof["batches"])
        sources.append(source)
        guard = proof.get("guard")
        driver.append(dict(entry=entry, start=f"atlas_phase_{start}", end=f"atlas_phase_{end}",
                           inputs=reads, outputs=choice["outputs"], guard=guard))
        records.append(dict(choice, bound_inputs=reads, images=launches, dma_bytes=dma))
    return driver, records
