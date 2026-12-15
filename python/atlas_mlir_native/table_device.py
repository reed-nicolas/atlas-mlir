"""Guarded integer table images, with status outside the private data outputs."""

from dataclasses import dataclass
from hashlib import sha256

from .authored_quantize import align_dma
from .float_virtual import Builder, S
from .vpu_image import compile_virtual


@dataclass(frozen=True)
class Table:
    rows: int
    width: int
    data: bytes
    digest: str
    exponent: int | None = None
    entries: int = 0

    def check(self):
        if sha256(self.data).hexdigest() != self.digest:
            raise ValueError("table digest changed")
        if self.entries:
            if (not 1 <= self.entries <= 2048 // 5 or len(self.data) != 5 * self.entries
                    or self.exponent is None or not -127 <= self.exponent <= 127
                    or self.rows != 1 or not 1 <= self.width <= 131072):
                raise ValueError("invalid transition table")
            return
        if (not 1 <= self.rows <= 512 or self.width & (self.width - 1)
                or not 32 <= self.width <= 2048):
            raise ValueError("unsupported table geometry")
        if self.exponent is None:
            if (self.rows % 8 or self.width < 1024 or len(self.data) != 1024
                    or self.rows * self.width > 131072):
                raise ValueError("unaligned scaled table")
        elif len(self.data) != self.rows * self.width or not -127 <= self.exponent <= 127:
            raise ValueError("invalid packed table")


def _packed(b, plan, inputs, outputs):
    index, table = inputs
    codes, exponent, status = outputs
    c, op = b.constant, b.binary
    b.save("indices", b.dma_load(c(index), 32))
    low, high = b.load("indices", 0, 4), b.load("indices", 1, 4)
    valid = op("and", b.compare("eq", high, c(0)), b.compare("ult", low, c(plan.rows)))
    bounded = b.select(low, c(0), b.compare("ult", low, c(plan.rows)))
    hit = b.value(f"arith.cmpi ne, {valid}, {c(0)} : i32")
    b.lines.append(f"    cf.cond_br {hit}, ^read({b.state} : {S}), ^end({b.state},{c(1)} : {S},i32)")
    b.lines.append(f"  ^read(%read_state: {S}):")
    b.state = "%read_state"
    address = op("add", c(table), op("shl", bounded, c(plan.width.bit_length() - 1)))
    b.dma_store(c(codes), b.dma_load(address, plan.width), plan.width)
    b.store("result", 0, c(plan.exponent), 4)
    b.dma_store(c(exponent), b.restore("result"), 32)
    b.lines.append(f"    cf.br ^end({b.state},{c(0)} : {S},i32)")
    b.lines.append(f"  ^end(%end_state: {S}, %error: i32):")
    b.state = "%end_state"
    b.store("status", 0, "%error", 4)
    b.dma_store(c(status), b.restore("status"), 32)


def _scaled(b, plan, inputs, outputs):
    codes, scales, table = inputs
    result, status = outputs
    c, op = b.constant, b.binary
    b.save("lut", b.dma_load(c(table), 1024))
    b.save("scales", b.dma_load(c(scales), plan.rows * 4))

    def tile(index, unused):
        address = op("add", c(codes), op("shl", index, c(10)))
        b.save("indices", b.dma_load(address, 1024))
        row = op("shr", index, c(plan.width.bit_length() - 11)) if plan.width > 1024 else index
        adjustment = op("shl", b.load("scales", row, 4), c(7))

        def decode(lane, unused):
            code = b.load("indices", lane, 1)
            word = b.load("lut", op("and", code, c(255)), 4)
            high = op("shr", word, c(16))
            nonzero = b.compare("ne", op("and", high, c(32767)), c(0))
            delta = op("and", op("sub", c(0), nonzero), adjustment)
            b.store("result", lane, op("add", high, delta), 2)
            return []

        b.checked_lane_groups("decode", 1024, [], decode)
        destination = op("add", c(result), op("shl", index, c(11)))
        b.dma_store(destination, b.restore("result"), 2048)
        return []

    b.loop("tile", plan.rows * plan.width // 1024, [], tile)
    b.dma_store(c(status), b.restore("status"), 32)


def _transitions(b, plan, inputs, outputs):
    values, table = inputs
    codes, exponent, status = outputs
    c, op = b.constant, b.binary
    b.save("lut", b.dma_load(c(table), align_dma(len(plan.data))))

    def tile(index, errors):
        address = op("add", c(values), op("shl", index, c(7)))
        b.save("indices", b.dma_load(address, 128))

        def lookup(lane, errors):
            word = b.load("indices", lane, 4)
            magnitude = op("and", word, c(0x7fffffff))
            invalid = b.compare("ult", c(0x7f7fffff), magnitude)
            sign = op("sub", c(0), op("shr", word, c(31)))
            key = op("xor", word, op("or", sign, c(0x80000000)))
            pos = c(0)
            # The strides sum to entries - 1, so even the last probe stays in bounds.
            power = 1 << (plan.entries.bit_length() - 1)
            strides = [plan.entries - power] if plan.entries > power else []
            while power > 1:
                power //= 2
                strides.append(power)
            for stride in strides:
                step = c(stride)
                probe = op("add", pos, step)
                below = b.compare("ult", key, b.load("lut", probe, 4))
                pos = op("add", pos, op("and", step, op("sub", below, c(1))))
            b.store("result", lane, b.load("lut", (pos, 4 * plan.entries), 1), 1)
            return [op("or", errors[0], invalid)]

        errors = b.loop("lookup", 32, errors, lookup)
        address = op("add", c(codes), op("shl", index, c(5)))
        b.dma_store(address, b.restore("result"), 32)
        return errors

    error, = b.loop("tile", align_dma(plan.width) // 32, [c(0)], tile)
    b.store("status", 0, error, 4)
    b.save("result", b.splat(0))
    b.store("result", 0, c(plan.exponent), 4)
    b.dma_store(c(exponent), b.restore("result"), 32)
    b.dma_store(c(status), b.restore("status"), 32)


def virtual_table(plan, base):
    plan.check()
    packed = plan.exponent is not None
    size = plan.width * plan.rows
    slots = ("indices", "result", "status")
    if plan.entries:
        reads = [4 * align_dma(size), align_dma(len(plan.data))]
        writes = [align_dma(size), 32, 32]
        slots += ("lut",)
        emit = _transitions
    elif packed:
        reads, writes = [32, size], [plan.width, 32, 32]
        emit = _packed
    else:
        reads, writes = [size, plan.rows * 4, 1024], [2 * size, 32]
        slots += ("lut", "scales")
        emit = _scaled
    ports = []
    cursor = base
    for count in reads + writes:
        ports.append(dict(address=cursor, bytes=count))
        cursor += count
    inputs, outputs = ports[:len(reads)], ports[len(reads):]
    lines = ["module {", f"  func.func @integer_table() -> {S} attributes {{atlas.input_dram_base = {base} : i64, "
             f"atlas.input_dram_bytes = {sum(reads)} : i64, atlas.output_dram_base = {base+sum(reads)} : i64, "
             f"atlas.output_dram_bytes = {sum(writes)} : i64}} {{",
             f'    %start = "atlas.virtual_start"() : () -> {S}']
    b = Builder(lines)
    for name in slots:
        b.slot(name)
    zero = b.splat(0)
    for name in slots:
        b.save(name, zero)
    emit(b, plan, [p["address"] for p in inputs], [p["address"] for p in outputs])
    lines.extend((f"    return {b.state} : {S}", "  }", "}"))
    return "\n".join(lines) + "\n", (inputs, tuple(outputs))


def table_phase(tiles, plan, entry, batches=1):
    if (type(batches) is not int or batches <= 0 or (batches > 1 and plan.exponent is not None and not plan.entries)
            or ((plan.entries or plan.exponent is None) and batches * plan.width * plan.rows > 131072)):
        raise ValueError("invalid integer table batch count")
    selected = tiles.selection
    virtual, ports = virtual_table(plan, selected.geometry.input_base)

    def build(work):
        image, _, _ = compile_virtual(virtual, selected.design, selected.geometry, selected.binaries, work)
        return image, ports, True, None, work

    key = ("integer_table", plan.rows, plan.width, plan.exponent, plan.entries)
    index, _, (reads, writes), _, _ = tiles.image(key, build)
    packed = plan.exponent is not None
    literal = ""
    if packed:
        literal = f"static const uint8_t {entry}_data[{reads[-1]['bytes']}] = {{" + ",".join(map(str, plan.data)) + "};\n"
    transfers = []
    for i, port in enumerate(reads):
        count = port["bytes"]
        pointer = f"(const uint8_t *)inputs[{i}] + batch * {count}u"
        if plan.entries and i == 0 and plan.width % 32:
            live = 4 * plan.width
            transfers.extend([f"    uint8_t tail[{count - live}] = {{0}};",
                              f"    if (ctx->io.write(ctx->io.context, {port['address'] + live}u, tail, sizeof tail)) return -2;"])
            count = live
            pointer = f"(const uint8_t *)inputs[0] + batch * {live}u"
        if i == len(reads) - 1:
            pointer = f"{entry}_data" if packed else f"inputs[{i}]"
        transfers.append(f"    if (ctx->io.write(ctx->io.context, {port['address']}u, {pointer}, {count}u)) return -2;")
    copies = []
    for i, port in enumerate(writes[:-1]):
        count = 4 if i else plan.width if plan.entries else port["bytes"]
        pointer = "outputs[1]" if i else f"(uint8_t *)outputs[0] + batch * {count}u"
        copies.append(f"    if (ctx->io.read(ctx->io.context, {port['address']}u, {pointer}, {count}u)) return -2;")
    source = f"""
{literal}int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  for (size_t batch = 0; batch < {batches}u; ++batch) {{
    uint32_t error;
{chr(10).join(transfers)}
    int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
    if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(reads)+len(writes)}u);
    if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
    if (status) return status;
    if (ctx->io.read(ctx->io.context, {writes[-1]['address']}u, (uint8_t *)&error, sizeof error)) return -2;
    if (error) return -1;
{chr(10).join(copies)}
  }}
  return 0;
}}
"""
    traffic = sum(p["bytes"] for p in (*reads, *writes))
    if packed and not plan.entries:
        traffic -= (plan.rows - 1) * plan.width
    return source, [index] * batches, traffic * batches
