"""Certify FP32 SiLU followed by a static E4M3 pack on a finite add domain."""

import numpy as np

from .reference_eval import device


def _keys(x):
    bits = x.view(np.uint32)
    return np.where(bits >> 31, ~bits, bits ^ np.uint32(0x80000000))


def _reference(x, exponent):
    with np.errstate(over="ignore", under="ignore"):
        exp = np.exp(-x.astype(np.float64)).astype(np.float32)
        y = x / (np.float32(1) + exp)
    bits = y.view(np.uint32)
    upper, lower = bits >> 16, bits & 65535
    upper += (lower > 32768) | ((lower == 32768) & (upper % 2 == 1))
    rounded = (upper << 16).view(np.float32)
    if not np.isfinite(rounded).all():
        raise ValueError("SiLU result exceeds finite BF16 range")
    frac, power = np.frexp(np.abs(rounded))
    magnitude = (power - 2 - exponent + 7) * 8 + np.rint(frac * 16).astype(np.int32)
    codes = np.minimum(magnitude, 126) | (np.signbit(rounded).astype(np.int32) << 7)
    return np.where((np.abs(rounded) >= np.finfo(np.float32).tiny) & (magnitude >= 8), codes, 0).astype(np.uint8)


def transitions(bias, exponent, supplier):
    if (bias.dtype != np.float32 or bias.ndim != 1 or not np.isfinite(bias).all()
            or type(exponent) is not int or not -127 <= exponent <= 127):
        raise ValueError("unsupported static SiLU domain")
    offsets = np.unique(bias.view(np.uint32)).view(np.float32)
    if not 1 <= offsets.size <= 1024:
        raise ValueError("unsupported bias domain size")
    words = np.r_[0xff7f:0x7fff:-1, 0:0x7f80].astype(np.uint32)
    values = (words << 16).view(np.float32)
    runs = []
    for start in range(0, len(offsets), 16):
        with np.errstate(over="raise"):
            x = values + offsets[start:start+16, None]
        args, inverse = np.unique((-x).view(np.uint32), return_inverse=True)
        results = (supplier.call_bits("expf", int(word)) for word in args)
        exp = np.fromiter(results, np.uint32, len(args)).view(np.float32)[inverse].reshape(x.shape)
        with np.errstate(under="ignore"):
            y = x / (np.float32(1) + exp)
        codes, scale = device.quantize_act(y, "static", "tensor", "ref", exponent)
        if scale.shape != () or scale.dtype != np.int32 or int(scale) != exponent or codes.dtype != np.uint8:
            raise ValueError("unexpected static pack result")
        changes = np.ones(x.shape, bool)
        changes[:, 1:] = codes[:, 1:] != codes[:, :-1]
        runs.append((_keys(x[changes]), codes[changes]))
    keys, codes = (np.concatenate(group) for group in zip(*runs))
    order = keys.argsort()
    keys, codes = keys[order], codes[order]
    changes = np.r_[True, codes[1:] != codes[:-1]]
    keys, codes = keys[changes], codes[changes]
    if keys.size > 2048 // 5 or np.any(keys[1:] <= keys[:-1]):
        raise ValueError("invalid SiLU transition table")
    for offset in offsets:
        x = np.add(values.astype(np.float64), float(offset)).astype(np.float32)
        mask = np.where(np.signbit(x), np.uint32(0xffffffff), np.uint32(0x80000000))
        indices = np.searchsorted(keys, x.view(np.uint32) ^ mask, side="right") - 1
        if indices.min() < 0 or not np.array_equal(codes[indices], _reference(x, exponent)):
            raise ValueError("SiLU table differs from the ordered source expression")
    return keys, codes
