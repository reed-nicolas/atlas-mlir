"""Shorten whole-tile transfer calls without changing the port or VMEM layout."""

from collections import defaultdict
from itertools import groupby

from .launch_link import VMEM_BYTES, _tool, _walk


def live_lines(rows, width, halves):
    """The live 32-byte lines of a 32 by 32 BF16 tile."""
    return sum(1 << (part * 32 + row if halves else row * 2 + part)
               for part in range(2) if width > part * 32 for row in range(rows))


def omitted(specs, direction):
    """The half lines that a shortened launch leaves out, in DRAM."""
    return {address + i * 32 for op, address, size, mask in specs if op == direction
            for i in range(size // 32) if not mask >> i & 1}


def _runs(lines):
    for _, group in groupby(enumerate(lines), lambda item: item[1] - item[0]):
        values = [line for _, line in group]
        yield values[0], len(values)


WAITS = [0x200007F | ch << 12 for ch in range(4)]


def add(rd, rs, immediate):
    return 0x13 | rd << 7 | rs << 15 | (immediate & 0xFFF) << 20


def _clear(pointer):
    return [0x2023 | pointer << 15 | offset << 7 for offset in range(0, 32, 4)] + [add(pointer, pointer, 32)]


STREAM_WORDS = 37  # Two sets of four loads, one branch, and four final waits.


def _stream(tool, words, abi, moves, by_port):
    """Skip a common zero suffix in the four-channel loop over both halves of FP8 lines."""
    loop = abi.get("loop", {})
    size = loop.get("streamed_bytes", 0)
    base = next((at for old, _, at in moves if old == loop.get("streamed_base")), None)
    if base is None or not size or size % 4096 or loop.get("rounds") != 1:
        return None
    specs = [by_port.get(at) for at in range(base, base + size, 1024)]
    if None in specs or len({spec[2:] for spec in specs}) != 1:
        return None
    tile, mask = specs[0][2:]
    rows = mask.bit_count()
    if any(spec[0] for spec in specs) or tile != 1024 or rows not in (2, 4, 8) or mask != (1 << rows) - 1:
        return None
    for pc in range(len(words) - STREAM_WORDS + 1):
        if words[pc] != WAITS[0]:
            continue
        a, b = words[pc + 1], words[pc + 17]
        half, end = a >> 20 & 31, words[pc + 31] >> 20 & 31
        host, other = a >> 15 & 31, b >> 15 & 31
        local, upper = a >> 7 & 31, b >> 7 & 31
        if len({0, half, end, host, other, local, upper}) != 7:
            continue

        def loads(live):
            # Keep the standalone DMA order when a tile ends before all four channels have loaded a half.
            group = min(4, live // 2)
            run = []
            for i in range(8):
                ch = i % 4
                src, dst = (other, upper) if i // group % 2 else (host, local)
                step = 64 + (1024 - live * 32 if (i + 1) % group == 0 else 0)
                run += [WAITS[ch], tool.LOAD | ch << 12 | dst << 7 | src << 15 | half << 20, add(dst, dst, step // 4)]
                if i == 7:
                    run.append(tool.aimed(0x1063 | local << 15 | end << 20, -31))
                run.append(add(src, src, step))
            return run + WAITS

        if words[pc:pc + STREAM_WORDS] != loads(32):
            continue
        if any(pc < i + tool._distance(w) < pc + STREAM_WORDS for i, w in enumerate(words)
               if w & 127 in (99, 111) and not pc <= i < pc + STREAM_WORDS):
            continue
        # VMEM addresses of a DMA count words and those of a scalar store count bytes.
        clear = WAITS + [0x201013 | rd << 7 | rs << 15 for rd, rs in ((upper, local), (half, end))]
        clear += _clear(upper) + [tool.aimed(0x1063 | upper << 15 | half << 20, -9), tool.NOP,
                                  0x2801067, add(half, 0, 32), add(upper, local, 8)]

        def check(reg):
            start = reg(local)
            return (start is not None and 0 <= start * 4 <= VMEM_BYTES - size and start % 8 == 0
                    and reg(half) == 32 and reg(upper) == start + 8
                    and reg(end) == start + size // 4 and reg(host) == base and reg(other) == base + 32)

        return pc, specs, check, clear + loads(rows)
    return None


def _insert(tool, words, pc, body):
    """Replace the load loop and redirect branches that cross it."""
    extra = len(body) - STREAM_WORDS
    for i, word in enumerate(words):
        if word & 127 in (99, 111):
            distance = tool._distance(word)
            words[i] = tool.aimed(word, distance + extra * ((i + distance > pc) - (i > pc)))
    words[pc:pc + STREAM_WORDS] = body


def _body(transfer, command, registers, halves, size, mask, slot):
    dram, vmem, _, link, half, host, local, left, _ = registers

    def loop(body, count):
        if count == 1:
            return body
        branch = transfer.aimed(0x1063 | left << 15, -len(body) - 1)
        return [add(left, 0, count), *body, add(left, left, -1), branch, transfer.NOP]

    words = [slot, add(half, 0, 32)]
    fields = (host << 7 | local << 15 if command == transfer.STORE else host << 15 | local << 7) | half << 20
    for parity in range(2):
        local_start, local_step = (parity * (size // 8), 8) if halves else (parity * 8, 16)
        for start, count in _runs(row for row in range(size // 64) if mask >> (2 * row + parity) & 1):
            words += [add(host, dram, start * 64 + parity * 32), add(local, vmem, local_start + start * local_step)]
            groups, tail = divmod(count, len(WAITS))

            def batch(n):
                return [word for channel in range(n) for word in
                        (WAITS[channel], command | channel << 12 | fields, add(host, host, 64), add(local, local, local_step))]

            if groups:
                words += loop(batch(len(WAITS)), groups)
            if tail:
                words += batch(tail)
    words += WAITS
    if command == transfer.LOAD:
        # A removed input line was zero. Restore exactly those bytes even when a previous image used the VMEM slot.
        missing = (i % 2 * (size // 64) + i // 2 if halves else i for i in range(size // 32) if not mask >> i & 1)
        for start, count in _runs(sorted(missing)):
            words += [0x201013 | host << 7 | vmem << 15, add(host, host, start * 32)]
            words += loop(_clear(host), count)
        words.append(0x2801067)
    return [*words, 0x100067 | link << 15, transfer.NOP]


def compact(code, moved, words, abi, moves, design, specs):
    """Specialize only calls whose every execution has the same shape and whose ports have no other users."""
    tool = _tool("transfer_calls")
    calls, inside = tool._routines(words)
    if not inside or len(inside) != len(words) - min(inside):
        return words, ()
    forms = {pc: tool.routine_form(words[first:], words[pc] >> 7 & 31)
             for pc, first in calls.items() if words[pc + 1] != tool.NOP}
    lines = {at: spec for spec in specs for at in range(spec[1], spec[1] + spec[2], 32)}
    stream = _stream(tool, words[:min(inside)], abi, moves, lines)
    seen, streamed = defaultdict(set), []

    def visit(pc, write, address, size, reg):
        # A load of even one output line may observe a previous store. Refuse ambiguous footprints too.
        spec = lines.get(address)
        if size != 32 or address % 32:
            raise ValueError("unproven tile access")
        if stream and stream[0] <= pc < stream[0] + STREAM_WORDS:
            if not streamed and (pc != stream[0] + 1 or not stream[2](reg)):
                raise ValueError("unexpected streamed load pointers")
            streamed.append(address)
            return
        seen[pc].add(spec)
        if spec and pc in forms and write == spec[0]:
            registers, step, halves = forms[pc]
            if (step == 64 and reg(registers[0]) == spec[1] and reg(registers[2]) == spec[2]
                    and (not halves or spec[2] == tool.TILE)):
                return
        seen[pc].add(None)

    _walk(moved, abi, design, unmoved=code, transfer=visit)
    kept = {pc: next(iter(uses))[2:] for pc, uses in seen.items()
            if None not in uses and len({spec[2:] for spec in uses}) == 1}
    applied = {spec for pc in kept for spec in seen[pc]}
    if stream:
        stream_pc, tiles, _, stream_body = stream
        if streamed != [at + group + half + line for _, at, _, _ in tiles for group in range(0, 1024, 256)
                        for half in (0, 32) for line in range(0, 256, 64)]:
            return words, ()
        applied.update(tiles)
    if not applied or any(applied & uses for pc, uses in seen.items() if pc not in kept):
        return words, ()
    rebuilt, blocks = words[:min(inside)], {}
    for pc, first in calls.items():
        if pc in kept:
            registers, _, halves = forms[pc]
            body = _body(tool, words[first + 6] & tool.STORE, registers, halves, *kept[pc], words[pc + 1])
            rebuilt[pc + 1] = tool.NOP
        else:
            body = [words[i] for i, start in inside.items() if start == first]
        key = tuple(body)
        if key not in blocks:
            blocks[key] = len(rebuilt)
            rebuilt += body
        rebuilt[pc] = tool.call(words[pc] >> 7 & 31, blocks[key] - pc)
    if stream:
        _insert(tool, rebuilt, stream_pc, stream_body)
    return rebuilt, [spec for spec in specs if spec in applied]
