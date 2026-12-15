"""Captured inner-axis FP32 arithmetic on Atlas scalar words."""

from . import vpu_image
from .float_virtual import Builder, S
from .fp32_image import HIDDEN, INFINITY, MAGNITUDE, SIGN, add, round_pack, unpack


def _divide(b, numerator, denominator, exponent):
    op, c, cmp, choose = b.binary, b.constant, b.compare, b.select
    small = cmp("ult", numerator, denominator)
    exponent = op("sub", exponent, small)

    def step(_, values):
        remainder, quotient = values
        take = cmp("ule", denominator, remainder)
        remainder = choose(op("sub", remainder, denominator), remainder, take)
        return [op("shl", remainder, c(1)), op("or", op("shl", quotient, c(1)), take)]

    # Two extra quotient bits plus a sticky remainder feed round_pack.
    remainder, quotient = b.loop("divide", 26, [op("shl", numerator, small), c(0)], step)
    value = op("or", op("shl", quotient, c(1)), cmp("ne", remainder, c(0)))
    tiny = cmp("ult", op("add", exponent, c(256)), c(257))
    shift = choose(op("sub", c(1), exponent), c(0), tiny)
    shift = choose(shift, c(27), cmp("ult", shift, c(27)))
    shifted = op("shr", value, shift)
    sticky = cmp("ne", op("shl", shifted, shift), value)
    return round_pack(b, op("or", shifted, sticky), choose(c(1), exponent, tiny))


def _sqrt(b, magnitude):
    op, c, cmp, choose = b.binary, b.constant, b.compare, b.select
    significand, exponent = unpack(b, magnitude)
    biased = op("add", exponent, c(127))
    pairs = op("shl", significand, op("add", c(7), op("and", biased, c(1))))

    def step(_, values):
        bits, remainder, root = values
        remainder = op("or", op("shl", remainder, c(2)), op("shr", bits, c(30)))
        trial = op("or", op("shl", root, c(2)), c(1))
        take = cmp("ule", trial, remainder)
        remainder = choose(op("sub", remainder, trial), remainder, take)
        return [op("shl", bits, c(2)), remainder, op("or", op("shl", root, c(1)), take)]

    _, remainder, root = b.loop("root", 24, [pairs, c(0), c(0)], step)
    # The midpoint squared is root**2 + root + 1/4.
    rounded = op("add", root, cmp("ult", root, remainder))
    return rounded, op("shr", biased, c(1))


def _rsqrt(b, word):
    op, c, cmp = b.binary, b.constant, b.compare
    magnitude = op("and", word, c(MAGNITUDE))
    zero = cmp("eq", magnitude, c(0))
    invalid = op("and", cmp("ule", c(INFINITY), word), cmp("ne", word, c(SIGN)))
    root, exponent = _sqrt(b, magnitude)
    result = _divide(b, c(HIDDEN), root, op("sub", c(254), exponent))
    return b.select(op("or", word, c(INFINITY)), result, zero), invalid


def _mean(b, width, count, base):
    op, c, cmp = b.binary, b.constant, b.compare
    groups, tail = divmod(width - 512, 32)

    def accumulate(total, word, flags):
        value, invalid = add(b, total, word)
        return [value, op("or", flags, invalid)]

    def row(index, state):
        address, flags = state
        b.save("source", b.dma_load(address, 2048))
        b.save("suffix", b.dma_load(op("add", address, c(2048)), (width - 512) * 4))
        zero = b.splat(0)
        b.save("chains", zero)

        def fold(slot, start, length, dest, mask, bad):
            def term(i, state):
                lane = op("and", i, c(mask))
                value, invalid = accumulate(b.load(dest, lane, 4), b.load(slot, (i, start), 4), state[0])
                b.store(dest, lane, value, 4)
                return [invalid]

            return b.loop(f"fold_{slot}_{start}", length, [bad], term)[0] if length else bad

        flags = fold("suffix", 0, groups * 32, "chains", 31, flags)
        b.save("prefix", zero)
        flags = fold("source", 0, 512, "prefix", 31, flags)
        flags = fold("prefix", 0, 32, "chains", 31, flags)
        flags = fold("suffix", groups * 32, tail, "chains", 7, flags)
        flags = fold("chains", 8, 24, "chains", 7, flags)

        def lane(offset, values):
            return accumulate(values[0], b.load("chains", offset, 4), values[1])

        total, bad = b.loop("lane", 8, [c(0), flags], lane)
        magnitude = op("and", total, c(MAGNITUDE))
        significand, exponent = unpack(b, magnitude)
        result = _divide(b, significand, c(width << 14), op("sub", exponent, c(9)))
        special = op("or", cmp("eq", magnitude, c(0)), cmp("eq", magnitude, c(INFINITY)))
        result = b.select(magnitude, result, special)
        b.store("result", index, op("or", result, op("and", total, c(SIGN))), 4)
        return [op("add", address, c(width * 4)), bad]

    return b.loop("row", count, [c(base), c(0)], row)[-1]


def lower_image(geometry, width, count, design, binaries, out):
    if not 0 < count <= 512 or width != 1 and not (512 < width < 1024 and width % 8 == 0):
        raise ValueError("unsupported FP32 row geometry")
    base = geometry.input_base
    size = 32 * ((count * 4 + 31) // 32)
    length = size if width == 1 else count * width * 4
    inputs = [dict(index=0, address=base, bytes=length, dtype="f32", layout="dense")]
    outputs = [dict(index=0, address=base + length, bytes=size, dtype="f32", layout="dense"),
               dict(index=1, address=base + length + size, bytes=32, dtype="i32", layout="status")]
    lines = [
        "module {",
        f'  func.func @fp32_norm() -> {S} attributes '
        f'{{atlas.input_dram_base = {base} : i64, atlas.input_dram_bytes = {length} : i64, '
        f'atlas.output_dram_base = {base + length} : i64, atlas.output_dram_bytes = {size + 32} : i64}} {{',
        f'    %start = "atlas.virtual_start"() : () -> {S}',
    ]
    b = Builder(lines)
    op, c = b.binary, b.constant
    zero = b.splat(0)
    scratch = () if width == 1 else ("suffix", "chains", "prefix")
    for slot in ("source", "result", "status", *scratch):
        b.slot(slot)
        b.save(slot, zero)

    def scalar(index, flags):
        result, invalid = _rsqrt(b, b.load("source", index, 4))
        b.store("result", index, result, 4)
        return [op("or", flags[0], invalid)]

    if width == 1:
        b.save("source", b.dma_load(c(base), length))
        bad, = b.loop("scalar", count, [c(0)], scalar)
    else:
        bad = _mean(b, width, count, base)
    b.store("status", 0, bad, 4)
    b.dma_store(c(base + length), b.restore("result"), size)
    b.dma_store(c(base + length + size), b.restore("status"), 32)
    lines.extend((f"    return {b.state} : {S}", "  }", "}"))
    image, _, _ = vpu_image.compile_virtual("\n".join(lines) + "\n", design, geometry, binaries, out)
    return image, (inputs, outputs)
