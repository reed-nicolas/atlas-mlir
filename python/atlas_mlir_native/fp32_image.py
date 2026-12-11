"""IEEE FP32 pointwise images using Atlas scalar integer instructions."""

from . import vpu_image
from .float_virtual import Builder, S

SIGN = 0x80000000
MAGNITUDE = 0x7FFFFFFF
INFINITY = 0x7F800000
HIDDEN = 0x00800000


def add(builder, left, right):
    """Return an FP32 sum and an invalid-input bit.

    The aligned significands have three low bits for guard, round and sticky.
    Cancellation requiring more than one left shift only occurs with exponent
    gaps zero or one, for which the alignment retained every input bit.
    """
    op, cmp, choose, c = builder.binary, builder.compare, builder.select, builder.constant

    def imm(kind, value, bits):
        return op(kind, value, c(bits))

    left_abs = imm("and", left, MAGNITUDE)
    right_abs = imm("and", right, MAGNITUDE)
    swap = cmp("ult", left_abs, right_abs)
    large = choose(right_abs, left_abs, swap)
    small = choose(left_abs, right_abs, swap)
    sign = imm("and", choose(right, left, swap), SIGN)
    opposite = imm("shr", op("xor", left, right), 31)
    inf = c(INFINITY)
    large_inf = cmp("eq", large, inf)
    bad = op("or", cmp("ult", inf, large),
             op("and", opposite, op("and", large_inf, cmp("eq", small, inf))))

    large_exp = imm("shr", large, 23)
    small_exp = imm("shr", small, 23)
    exponent = op("add", large_exp, cmp("eq", large_exp, c(0)))
    other_exp = op("add", small_exp, cmp("eq", small_exp, c(0)))
    gap = op("sub", exponent, other_exp)
    gap = choose(gap, c(27), cmp("ult", gap, c(27)))
    large = imm("shl", op("or", imm("and", large, HIDDEN - 1),
                          imm("shl", cmp("ne", large_exp, c(0)), 23)), 3)
    small = imm("shl", op("or", imm("and", small, HIDDEN - 1),
                          imm("shl", cmp("ne", small_exp, c(0)), 23)), 3)
    shifted = op("shr", small, gap)
    sticky = cmp("ne", op("shl", shifted, gap), small)
    small = op("or", shifted, sticky)
    value = choose(op("sub", large, small), op("add", large, small), opposite)
    carry = imm("shr", value, 27)
    value = choose(op("or", imm("shr", value, 1), imm("and", value, 1)), value, carry)
    exponent = op("add", exponent, carry)
    sign = choose(op("and", left, right), sign, cmp("eq", value, c(0)))
    sign = imm("and", sign, SIGN)
    # Count leading zeros with five bounded steps. The exponent stops at one
    # so subnormals retain their original spacing through rounding.
    for bits in (16, 8, 4, 2, 1):
        shift = op("and", cmp("ult", value, c((HIDDEN << 3) >> (bits - 1))),
                   cmp("ult", c(bits), exponent))
        delta = imm("shl", shift, bits.bit_length() - 1) if bits > 1 else shift
        value = op("shl", value, delta)
        exponent = op("sub", exponent, delta)
    result = round_pack(builder, value, exponent)
    return op("or", choose(inf, result, large_inf), sign), bad


def round_pack(builder, value, exponent):
    """Round an extended significand once, ties to even, and encode its exponent."""
    op, cmp, choose, c = builder.binary, builder.compare, builder.select, builder.constant
    # Adding three plus the retained low bit implements ties to even.
    significand = op("shr", value, c(3))
    increment = op("add", c(3), op("and", significand, c(1)))
    significand = op("shr", op("add", value, increment), c(3))
    encoded = op("add", op("shl", op("sub", exponent, c(1)), c(23)), significand)
    encoded = choose(significand, encoded, cmp("ult", significand, c(HIDDEN)))
    return choose(c(INFINITY), encoded, cmp("ule", c(INFINITY), encoded))


def ports(geometry, tiles, widths):
    lanes = geometry.result_bytes // 4
    base = geometry.input_base
    inputs = []
    for index, width in enumerate(widths):
        size = tiles * lanes * width
        inputs.append(dict(index=index, address=base, bytes=size,
                           dtype="f32" if width == 4 else "bf16", layout="dense"))
        base += size
    size = tiles * geometry.result_bytes
    outputs = [dict(index=0, address=base, bytes=size, dtype="f32", layout="dense"),
               dict(index=1, address=base + size, bytes=32, dtype="i32", layout="status")]
    return inputs, outputs


def virtual_program(row, geometry, tiles, widths, inputs, outputs):
    lanes = geometry.result_bytes // 4
    lines = [
        "module {",
        f'  func.func @fp32_binary() -> {S} attributes '
        f'{{atlas.input_dram_base = {inputs[0]["address"]} : i64, '
        f'atlas.input_dram_bytes = {sum(port["bytes"] for port in inputs)} : i64, '
        f'atlas.output_dram_base = {outputs[0]["address"]} : i64, '
        f'atlas.output_dram_bytes = {sum(port["bytes"] for port in outputs)} : i64}} {{',
        f'    %start = "atlas.virtual_start"() : () -> {S}',
    ]
    builder = Builder(lines)
    c, op = builder.constant, builder.binary
    zero = builder.splat(0)
    for slot in ("left", "right", "result", "status"):
        builder.slot(slot)
        builder.save(slot, zero)

    def tile_body(index, values):
        bad, *addresses = values
        for slot, address, width in zip(("left", "right"), addresses[:2], widths, strict=True):
            builder.save(slot, builder.dma_load(address, lanes * width))

        def lane_body(lane, flags):
            words = []
            for slot, width in zip(("left", "right"), widths, strict=True):
                value = builder.load(slot, lane, width)
                words.append(op("shl", value, c(16)) if width == 2 else value)
            if row.fp32_binary == "sub":
                words[1] = op("xor", words[1], c(SIGN))
            result, invalid = add(builder, *words)
            builder.store("result", lane, result, 4)
            return [op("or", flags[0], invalid)]

        bad, = builder.loop("lane", lanes, [bad], lane_body)
        builder.dma_store(addresses[2], builder.restore("result"), geometry.result_bytes)
        return [bad, *(op("add", address, c(lanes * width))
                       for address, width in zip(addresses, (*widths, 4), strict=True))]

    initial = [c(0), *(c(port["address"]) for port in (*inputs, outputs[0]))]
    bad, *_ = builder.loop("tile", tiles, initial, tile_body)
    builder.store("status", 0, bad, 4)
    builder.dma_store(c(outputs[1]["address"]), builder.restore("status"), 32)
    lines.extend((f"    return {builder.state} : {S}", "  }", "}"))
    return "\n".join(lines) + "\n"


def compile_image(row, geometry, tiles, widths, design, binaries, out):
    inputs, outputs = ports(geometry, tiles, widths)
    source = virtual_program(row, geometry, tiles, widths, inputs, outputs)
    image, _, _ = vpu_image.compile_virtual(source, design, geometry, binaries, out)
    return image, (inputs, outputs)
