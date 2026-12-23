"""Torch capture rules for the exact Atlas vector tile operations."""

from functools import partial

import numpy as np
import torch

from .pack_lane import pack_bf16_lane


@torch.library.custom_op("atlas_contract::relu_bf16", mutates_args=())
def relu_bf16(value: torch.Tensor) -> torch.Tensor:
    if value.dtype != torch.bfloat16:
        raise ValueError("Atlas sign-clearing ReLU requires BF16 lanes")
    bits = value.view(torch.int16)
    return torch.where(bits < 0, 0, bits).view(torch.bfloat16)


@relu_bf16.register_fake
def _relu_fake(value):
    return torch.empty_like(value)


def _codes(value, scale_code):
    if value.device.type != "cpu" or value.dtype != torch.bfloat16:
        raise ValueError("Atlas reference pack expects a CPU BF16 tile")
    bits = value.detach().contiguous().view(torch.uint16).numpy()
    codes = np.fromiter((pack_bf16_lane(int(word), scale_code) for word in bits.flat),
                        dtype=np.uint8, count=bits.size)
    return torch.from_numpy(codes.reshape(bits.shape)).view(torch.float8_e4m3fn)


@torch.library.custom_op("atlas_contract::pack_fp8", mutates_args=())
def pack_fp8(value: torch.Tensor, scale_code: int) -> torch.Tensor:
    return _codes(value, scale_code)


@pack_fp8.register_fake
def _pack_fake(value, scale_code):
    return torch.empty_like(value, dtype=torch.float8_e4m3fn)


@torch.library.custom_op("atlas_contract::transpose_fp8", mutates_args=())
def transpose_fp8(codes: torch.Tensor) -> torch.Tensor:
    """Element (j, i) of one E4M3 tile is source (i, j). Every code keeps its byte."""
    if codes.dtype != torch.float8_e4m3fn or codes.shape != (32, 32):
        raise ValueError("expected one E4M3 tile")
    return codes.view(torch.uint8).t().contiguous().view(torch.float8_e4m3fn)


@transpose_fp8.register_fake
def _transpose_fake(codes):
    return torch.empty_like(codes)


def bf16_word(number):
    """Round an FP32 constant to the nearest BF16, as Atlas takes every vector input."""
    bits = int(np.float32(number).view(np.uint32))
    return bits + 0x7fff + (bits >> 16 & 1) >> 16


def _operand(tile, literal):
    if (tile is None) == (literal is None):
        raise ValueError("an Atlas lane takes one second operand")
    return tile if literal is None else torch.tensor(literal, dtype=torch.uint16).view(torch.bfloat16)


ABSENT = -1 << 31


@torch.library.custom_op("atlas_contract::peak_exponent", mutates_args=())
def peak_exponent(value: torch.Tensor, seed: torch.Tensor | None = None) -> torch.Tensor:
    """Floor of log2 of the largest finite nonzero magnitude of one tile, or ABSENT when it has none.

    A seed is the exponent of the tiles before this one, and the result is the larger of the two.
    """
    if value.dtype != torch.bfloat16 or value.shape != (32, 32):
        raise ValueError("expected one BF16 tile")
    if seed is not None and (seed.dtype != torch.int32 or seed.shape != (1, 1)):
        raise ValueError("expected one signed tile exponent as the seed")
    magnitude = value.float().abs()
    peak = torch.where(magnitude.isfinite(), magnitude, 0).max()
    exponent = int(torch.frexp(peak).exponent) - 1 if peak else ABSENT
    return torch.full((1, 1), exponent if seed is None else max(exponent, int(seed)), dtype=torch.int32)


@peak_exponent.register_fake
def _peak_fake(value, seed=None):
    return torch.empty((1, 1), dtype=torch.int32)


@torch.library.custom_op("atlas_contract::pack_scaled", mutates_args=())
def pack_scaled(value: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    if exponent.dtype != torch.int32 or exponent.shape != (1, 1):
        raise ValueError("expected one signed tile exponent")
    return _codes(value, min(max(int(exponent), -127), 127) + 127)


@pack_scaled.register_fake
def _scaled_fake(value, exponent):
    return torch.empty_like(value, dtype=torch.float8_e4m3fn)


@torch.library.custom_op("atlas_contract::bias_bf16", mutates_args=())
def bias_bf16(value: torch.Tensor, bias: torch.Tensor | None, literal: int | None = None) -> torch.Tensor:
    """Add a BF16 tile, a row, or a constant given as its BF16 word."""
    from scripts.tile_flow.hw_fixtures import vadd_trunc

    bias = _operand(bias, literal)
    if value.dtype != torch.bfloat16 or bias.dtype != torch.bfloat16:
        raise ValueError("Atlas truncating bias requires BF16 lanes")
    bits = vadd_trunc(value.view(torch.uint16).int(), bias.view(torch.uint16).int())
    return bits.short().view(torch.bfloat16)


@bias_bf16.register_fake
def _bias_fake(value, bias, literal=None):
    return torch.empty_like(value)


@torch.library.custom_op("atlas_contract::sub_bf16", mutates_args=())
def sub_bf16(x: torch.Tensor, y: torch.Tensor | None, literal: int | None = None) -> torch.Tensor:
    """Subtract a BF16 tile, or a constant given as its BF16 word, with the truncation of the sum."""
    return bias_bf16(x, -_operand(y, literal))


@sub_bf16.register_fake
def _sub_fake(x, y, literal=None):
    return torch.empty_like(x)


@torch.library.custom_op("atlas_contract::mul_bf16", mutates_args=())
def mul_bf16(x: torch.Tensor, y: torch.Tensor | None, literal: int | None = None) -> torch.Tensor:
    """Multiply by a matching BF16 tile, or by a constant given as its BF16 word."""
    factor = _operand(y, literal)
    if x.dtype != torch.bfloat16 or factor.dtype != x.dtype or y is not None and y.shape != x.shape:
        raise ValueError("Atlas products require matching BF16 lanes")
    product = x * factor
    return product.masked_fill(product.isnan(), torch.nan)  # Atlas gives every NaN as 0x7fc0


@mul_bf16.register_fake
def _mul_fake(x, y, literal=None):
    return torch.empty_like(x)


@torch.library.custom_op("atlas_contract::max_bf16", mutates_args=())
def max_bf16(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Keep the larger word of each lane. As the VPU orders them, -0 is below +0 and a NaN lies beyond its infinity."""
    if x.dtype != torch.bfloat16 or y.dtype != x.dtype or x.shape != y.shape:
        raise ValueError("Atlas maximum requires matching BF16 lanes")
    keys = [torch.where(bits < 0, bits ^ 0x7fff, bits) for bits in (x.view(torch.int16), y.view(torch.int16))]
    return torch.where(keys[0] > keys[1], x, y)


@max_bf16.register_fake
def _max_fake(x, y):
    return torch.empty_like(x)


def decompositions(design):
    from m2m.ir.decompositions import DecompResult

    from merlin.oot.repository.hooks import build_lane

    def lower(name, hint, operands, metadata, _):
        # A literal word follows the tensors, and a pack scale can also come by name.
        literals = [v for v in (*metadata["_fx_args"], *metadata.get("_fx_kwargs", {}).values()) if type(v) is int]
        init, body = build_lane(design, name, *operands, *literals)
        # A seeded reduction needs no initial value of its own.
        return DecompResult(ops=[op for op in (init, body) if op is not None], result=body.results[0],
                            pattern_hint=hint)

    lanes = {"mul_bf16": ("scale", "mul"), "sub_bf16": ("subtract", "sub"), "bias_bf16": ("bias", "bias"),
             "max_bf16": ("maximum", "max"), "relu_bf16": ("relu", "unary_lane"),
             "pack_fp8": ("pack_fp8", "unary_lane"),
             "peak_exponent": ("peak_exponent", "unary_lane"), "pack_scaled": ("pack_scaled", "unary_lane"),
             "transpose_fp8": ("transpose", "unary_lane")}
    return {f"atlas_contract.{op}.default": partial(lower, *lane) for op, lane in lanes.items()}
