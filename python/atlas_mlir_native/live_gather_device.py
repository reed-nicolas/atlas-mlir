"""Counted gathers with an INT64 preflight and private DMA results."""

from math import gcd
from subprocess import CalledProcessError

from .float_virtual import Builder, S
from .vpu_image import compile_virtual

_INDEX_WORDS_PER_TILE = 2048 // 8


def virtual_gather(plan, table, indices, result, status, count):
    width = plan.row_bytes
    lanes = gcd(count, _INDEX_WORDS_PER_TILE)
    input_base = min(table, indices)
    input_end = max(table + plan.table_bytes, indices + count * 8)
    lines = [
        "module {",
        f"  func.func @live_gather() -> {S} attributes {{atlas.input_dram_base = {input_base} : i64, "
        f"atlas.input_dram_bytes = {input_end - input_base} : i64, "
        f"atlas.output_dram_base = {result} : i64, atlas.output_dram_bytes = {status + 32 - result} : i64}} {{",
        f'    %start = "atlas.virtual_start"() : () -> {S}',
    ]
    b = Builder(lines)
    c, op, cmp = b.constant, b.binary, b.compare
    for slot in ("indices", "row", "result", "status"):
        b.slot(slot)
    zero = b.splat(0)
    for slot in ("indices", "row", "result", "status"):
        b.save(slot, zero)

    def read_words(lane, *, high=False):
        word = op("shl", lane, c(1))
        low = b.load("indices", word, 4)
        return (low, b.load("indices", (word, 1), 4)) if high else low

    def validate(lane, carried):
        low, high = read_words(lane, high=True)
        valid = op("and", cmp("eq", high, c(0)), cmp("ult", low, c(plan.extent)))
        if plan.wrap_negative:
            wrapped = op("and", cmp("eq", high, c(-1)), cmp("uge", low, c(-plan.extent)))
            valid = op("or", valid, wrapped)
        return [op("or", carried[0], op("xor", valid, c(1)))]

    def index_tile(tile):
        return op("add", c(indices), op("shl", tile, c((lanes * 8).bit_length() - 1)))

    def scan(tile, carried):
        b.save("indices", b.dma_load(index_tile(tile), lanes * 8))
        return b.loop("check_index", lanes, carried, validate)

    bad, = b.loop("check_tile", count // lanes, [c(0)], scan)
    accepted = b.value(f"arith.cmpi eq, {bad}, {c(0)} : i32")
    lines.append(f"    cf.cond_br {accepted}, ^gather({b.state} : {S}), ^done({b.state},{bad} : {S},i32)")
    lines.append(f"  ^gather(%gather_state: {S}):")
    b.state = "%gather_state"

    if plan.cached:
        b.save("row", b.dma_load(c(table), plan.table_bytes))

    def gather(tile, unused):
        address = index_tile(tile)
        destination = op("add", c(result), op("shl", tile, c((lanes * width).bit_length() - 1)))
        b.save("indices", b.dma_load(address, lanes * 8))

        def copy(lane, unused):
            index = read_words(lane)
            if plan.wrap_negative:
                negative = op("sub", c(0), op("shr", index, c(31)))
                index = op("add", index, op("and", negative, c(plan.extent)))
            # Expose the range in local SSA for the DMA and VMEM verifiers.
            # The zero arm is unreachable with the preflighted input window.
            index = b.select(index, c(0), cmp("ult", index, c(plan.extent)))
            if width == 4:
                if not plan.cached:
                    beat = op("shl", op("shr", index, c(3)), c(5))
                    b.save("row", b.dma_load(op("add", c(table), beat), 32))
                    index = op("and", index, c(7))
                b.store("result", lane, b.load("row", index, 4), 4)
            else:
                shift = c(width.bit_length() - 1)
                source = op("add", c(table), op("shl", index, shift))
                output = op("add", destination, op("shl", lane, shift))
                b.dma_store(output, b.dma_load(source, width), width)
            return []

        b.loop("copy_row", lanes, [], copy)
        if width == 4:
            b.dma_store(destination, b.restore("result"), lanes * width)
        return []

    b.loop("gather_tile", count // lanes, [], gather)
    lines.append(f"    cf.br ^done({b.state},{c(0)} : {S},i32)")
    lines.append(f"  ^done(%done_state: {S}, %status_code: i32):")
    b.state = "%done_state"
    b.store("status", 0, "%status_code", 4)
    b.dma_store(c(status), b.restore("status"), 32)
    lines.extend((f"    return {b.state} : {S}", "  }", "}"))
    return "\n".join(lines) + "\n"


def live_gather_phase(tiles, plan, entry, *, parameter=None):
    """Prove the exact image for each slice before generating its host dispatch."""
    selection = tiles.selection
    base = selection.geometry.input_base
    index_base = base + plan.table_bytes
    result_base = index_base + plan.count * 8
    result_bytes = plan.count * plan.row_bytes
    status = result_base + result_bytes
    commands, launches = [], []

    def candidate(first, count):
        indices = index_base + first * 8
        result = result_base + first * plan.row_bytes

        def build(work, table=None):
            if table is None:
                table = base
            elif table % 32 or table < status + 32:
                raise ValueError("live gather parameter must be aligned and outside staging")
            ports = ([dict(address=table, bytes=plan.table_bytes), dict(address=indices, bytes=count * 8)],
                     (dict(address=result, bytes=count * plan.row_bytes), dict(address=status, bytes=32)))
            virtual = virtual_gather(plan, table, indices, result, status, count)
            image, _, _ = compile_virtual(virtual, selection.design, selection.geometry, selection.binaries, work)
            return image, ports, True, None, work

        return ("live_gather", plan, first, count), build

    batch = plan.count
    alignment = 8 if plan.row_bytes == 4 else 4
    while True:
        slices = [candidate(first, min(batch, plan.count - first)) for first in range(0, plan.count, batch)]
        try:
            for key, build in slices:
                selection._prove(key, build)
            break
        except (ValueError, CalledProcessError):
            if batch == alignment:
                raise
            batch = ((batch // alignment + 1) // 2) * alignment

    for key, build in slices:
        index, _, _, _, _ = tiles.image(key, build, parameter=parameter)
        launches.append(index)
        commands.append(f"""
  status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, 4u);
  if (!status) status = atlas_host_wait_for_completion(ctx->host, ctx->polls);
  if (status) return status;
  if (ctx->io.read(ctx->io.context, {status}u, (uint8_t *)&status_word, sizeof status_word)) return -2;
  if (status_word) return -1;""")

    # The image guards its own slice. Check the whole input before an earlier
    # slice could load the table or the host could stage a caller-owned table.
    lower = -plan.extent if plan.wrap_negative else 0
    preflight = f"""
  for (size_t i = 0; i < {plan.count}u; ++i) {{
    int64_t index;
    memcpy(&index, (const uint8_t *)inputs[1] + i * sizeof index, sizeof index);
    if (index < {lower} || index >= {plan.extent}) return -1;
  }}""" if parameter is None or len(launches) > 1 else ""
    stage = (f"\n  if (ctx->io.write(ctx->io.context, {base}u, inputs[0], {plan.table_bytes}u)) return -2;"
             if parameter is None else "")
    source = f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  uint32_t status_word;
  int status;{preflight}{stage}
  if (ctx->io.write(ctx->io.context, {index_base}u, inputs[1], {plan.count * 8}u)) return -2;
  {''.join(commands)}
  return ctx->io.read(ctx->io.context, {result_base}u, outputs[0], {result_bytes}u) ? -2 : 0;
}}
"""
    row_load_bytes = plan.table_bytes * len(launches) if plan.cached else plan.count * max(32, plan.row_bytes)
    return source, launches, 16 * plan.count + row_load_bytes + result_bytes + 32 * len(launches)
