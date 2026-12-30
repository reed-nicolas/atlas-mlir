"""Lossless packing of constant refills with a near-duplicate suffix."""
from dataclasses import replace
from struct import iter_unpack, pack

from .launch_link import PLACE, VMEM_BUS_BASE, VMEM_BYTES, _tool

PAGE = 2 * PLACE
SCRATCH = VMEM_BYTES - PAGE


def _match(slabs):
    # Search tile boundaries, then extend the best suffix a page at a time.
    first = slabs[0]
    if len(first) < 2 * PAGE or len(first) % PAGE:
        return None

    def misses(back, n):
        return sum(x != y for x, y in zip(first[-n:], first[-n-back:-back]))

    back = min(range(PAGE, len(first) - PAGE + 1, PLACE), key=lambda d: misses(d, PAGE))
    length = 0
    while length + PAGE <= min(back, len(first) - back) and misses(back, length + PAGE) * 16 <= length + PAGE:
        length += PAGE
    if not length:
        return None
    patches = [[(j, y) for j, (x, y) in enumerate(zip(s[-length-back:-back], s[-length:])) if x != y] for s in slabs]
    size = max(1, (max(map(len, patches)) + 63) // 64) * 256
    # Price the shorter line loop, staging DMA, serial page copies, and scalar corrections.
    # Charge twice the local cost (311 cycles per copy and 11 per record), and 17 cycles
    # per added instruction word. The measured line load delivers 0.252 bytes per cycle.
    pages, records = length // PAGE, size // 4
    decode = 2 * ((len(first) - length + size) // 256) + 46 + 6 * (pages - 1) + 11 * (records - 1)
    if (size > PAGE or
            len(slabs) * ((length - size) / .252 - 2 * (311 * (pages + 1) + decode)) <= 44 * 17):
        return None
    return length, back, size, patches


def _stream(enc, calls):
    """Recognize the complete two-pass constant load ending with a four-channel drain."""
    def advance(r, n):
        return enc("ADDI", rd=r, rs1=r, immediate=n)

    waits = [enc("DMA_WAIT_ANY", channel=i) for i in range(calls.CHANNELS)]
    for host, local in ((2, 4), (3, 5)):
        if host == 3:
            yield advance(6, 8)
        for channel, wait in enumerate(waits):
            yield wait
            yield enc("DMA_LOAD_ANY", local_address_register=local, channel=channel,
                      host_address_register=host, size_register=1)
            yield advance(local, calls.LINE // 4)
            if channel + 1 == calls.CHANNELS:
                yield calls.aimed(enc("BNE", rs1=local, rs2=6, immediate_4_1=0, immediate_10_5=0,
                                      immediate_11=0, immediate_12=0), -15)
            yield advance(host, calls.LINE)
    yield from waits


def _restore(enc, calls, dst, total, scratch, length, back, size):
    """Stage corrections before overwriting them. A record holds the VMEM byte address above the value."""
    def add(rd, rs, n):
        return enc("ADDI", rd=rd, rs1=rs, immediate=n & 4095)

    def li(r, n):
        return [enc("LUI", rd=r, upper_immediate=(n + 2048) >> 12), add(r, r, n)]

    def again(r, s, distance):
        return calls.aimed(enc("BNE", rs1=r, rs2=s, immediate_4_1=0, immediate_10_5=0,
                               immediate_11=0, immediate_12=0), distance)

    def copy():
        return [enc("DMA_LOAD_ANY", local_address_register=4, channel=0, host_address_register=5, size_register=1),
                enc("DMA_WAIT_ANY", channel=0)]

    end = dst + total
    tail = end - length
    bus = VMEM_BUS_BASE
    words = [*li(1, size), *li(4, scratch // 4), *li(5, bus + tail), *copy(),
             *li(1, PAGE), *li(4, tail // 4), *li(5, bus + tail - back), *li(6, end // 4),
             *copy(), add(4, 4, PAGE // 4), add(5, 5, PAGE // 2), again(4, 6, -4), add(5, 5, PAGE // 2),
             *li(1, scratch), *li(4, scratch + size),
             enc("LW", rd=5, rs1=1, immediate=0), enc("DELAY", cycles=4),
             enc("SRLI", rd=6, rs1=5, shift=8), enc("SB", rs1=6, rs2=5, immediate_low=0, immediate_high=0),
             add(1, 1, 4), again(1, 4, -5), calls.NOP,
             *li(1, length - size), enc("ADD", rd=2, rs1=2, rs2=1), enc("ADD", rd=3, rs1=3, rs2=1),
             *li(4, end // 4), add(5, 4, 8), add(6, 5, 0), add(1, 0, 32)]
    return li(6, (tail + size) // 4), words


def track(code, offset, design, streams):
    """Follow the load-atlas-lines loop during the linker's existing placement walk."""
    from merlin.contracts import isa

    pattern = list(_stream(lambda op, **kw: isa.encode(design.isa["instructions"], op, kw), _tool("transfer_calls")))
    pattern = pack(f"<{len(pattern)}I", *pattern)
    start = code.find(pattern)
    if start < 0 or start % 4 or code.find(pattern, start + 1) >= 0:
        return None
    events = []
    streams[offset + start // 4] = events
    left = 0

    def visit(pc, regs):
        nonlocal left
        if 4 * (pc - 1) != start:
            return
        if left:
            left -= 1
            return
        n, src, upper, local, second, stop = [regs.get(k, (None,))[0] for k in range(1, 7)]
        if (None in (src, local, stop) or (n, upper, second) != (32, src + 32, local + 8)
                or stop <= local or (stop - local) % 64):
            streams.pop(offset + start // 4, None)
            return
        left = (stop - local) // 64 - 1
        events.append((src, local * 4, (stop - local) * 4))

    return visit


def rewrite(code, sites, design):
    """Shorten only the load bound, then restore the suffix and all six loop registers."""
    from merlin.contracts import isa

    calls = _tool("transfer_calls")
    words = [w for w, in iter_unpack("<I", code)]

    def enc(op, **kw):
        return isa.encode(design.isa["instructions"], op, kw)

    edits, pattern = {}, list(_stream(enc, calls))
    for pc, dst, total, length, back, size, _ in sites:
        end = pc + len(pattern)
        if words[pc:end] != pattern or pc in edits or end in edits:
            raise ValueError("unexpected load loop")
        edits[pc], edits[end] = _restore(enc, calls, dst, total, SCRATCH, length, back, size)
        for i, w in enumerate(words):
            if w & 127 == 23 or (w & 127 in (99, 111) and not pc <= i < end and
                                (i == pc - 1 or pc < i + calls._distance(w) < end)):
                raise ValueError("address-sensitive load loop")

    # A backward branch to the first wait must also reload the shortened bound.
    out = []
    for pc, word in enumerate(words):
        out.extend(edits.get(pc, ()))
        if word & 127 in (99, 111):
            target = pc + calls._distance(word)
            word = calls.aimed(word, target + sum(len(v) for k, v in edits.items() if k < target) - len(out))
        out.append(word)
    result = pack(f"<{len(out)}I", *out)
    if _tool("check_dma_ring").check_binary(result)["status"] != "PASS":
        raise ValueError("packed DMA order")
    _tool("check_delay_floors").require_floors(design, result)
    return result


def pack_launch(launch, slots, arena, design, capacity):
    """Only change complete, privately owned constant ranges. Never move a port."""
    sites, writes = [], []
    for pc, events in launch.streams:
        if not events:
            continue
        src, dst, total = events[0]
        if (src - slots.base, total * len(events)) not in slots.private or dst % 32 or dst + total > SCRATCH:
            continue
        if any(event != (src + i * total, dst, total) for i, event in enumerate(events)):
            continue
        slabs = [arena[a - slots.base:a - slots.base + total] for a, _, _ in events]
        if not (match := _match(slabs)):
            continue
        length, back, size, patches = match
        sites.append((pc, dst, total, length, back, size, [a for a, _, _ in events]))
        for (a, _, _), slab, diff in zip(events, slabs, patches, strict=True):
            padded = diff + [(0, slab[-length])] * (size // 4 - len(diff))
            records = b"".join(pack("<I", (dst + total - length + j) << 8 | value) for j, value in padded)
            writes.append((a - slots.base + total - length, records + bytes(length - size)))
    if not sites:
        return launch
    try:
        code = rewrite(launch.code, sites, design)
    except ValueError:
        return launch
    if len(code) > capacity:
        return launch
    for at, payload in writes:
        arena[at:at + len(payload)] = payload
    return replace(launch, code=code, packed=tuple(sites))


def unpack(launches, base, resident):
    """Reconstruct the original loader bytes for independent comparison with every image input."""
    original = bytearray(resident)
    for launch in launches:
        for _, dst, total, length, back, size, sources in launch.packed:
            for src in sources:
                pos = src - base + total - length
                original[pos:pos + length] = resident[pos - back:pos + length - back]
                for record, in iter_unpack("<I", resident[pos:pos + size]):
                    i = (record >> 8) - (dst + total - length)
                    if not 0 <= i < length:
                        raise ValueError("patch leaves the refill")
                    original[pos + i] = record & 255
    return original


def transfers(rows, sites):
    """Require the two original half-line passes, then predict every shortened and local DMA in order."""
    starts = {src: (dst, total, length, back, size)
              for _, dst, total, length, back, size, sources in sites for src in sources}
    rows = iter(rows)
    for row in rows:
        src = row[1]
        if src not in starts:
            yield row
            continue
        dst, total, length, back, size = starts.pop(src)
        for half in (0, 32):
            for offset in range(half, total, 64):
                item = next(rows, None) if offset else row
                if item != ("load", src + offset, dst + offset, 32):
                    raise ValueError("unexpected original refill")
                if offset < total - length + size:
                    yield item
        tail = dst + total - length
        yield "load", VMEM_BUS_BASE + tail, SCRATCH, size
        for offset in range(0, length, PAGE):
            yield "load", VMEM_BUS_BASE + tail - back + offset, tail + offset, PAGE
    if starts:
        raise ValueError("missing original refill")
