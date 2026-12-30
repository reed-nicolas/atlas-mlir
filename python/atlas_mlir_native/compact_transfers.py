"""Shorten whole-tile transfer calls without changing the port or VMEM layout."""

from collections import defaultdict
from itertools import groupby
import struct

from .launch_link import VMEM_BYTES, _ports, _tool, _walk


def live_lines(rows, width, stride, halves):
    """A rectangle of ROWS live rows and WIDTH live bytes per row, in the physical tile layout."""
    if halves:
        half = stride // 2
        return sum(1 << (part * 32 + row) for part in range(2) for row in range(rows) if width > part * half)
    return sum(((1 << (-(-width // 32))) - 1) << (row * (stride // 32)) for row in range(rows))


def omitted(specs, direction):
    """The half lines that a shortened launch leaves out, in DRAM."""
    return {address + i * 32 for op, address, size, mask in specs if op == direction
            for i in range(size // 32) if not mask >> i & 1}


def _runs(lines):
    for _, group in groupby(enumerate(lines), lambda item: item[1] - item[0]):
        values = [line for _, line in group]
        yield values[0], len(values)


def add(rd, rs, immediate):
    return 0x13 | rd << 7 | rs << 15 | (immediate & 0xFFF) << 20


def _stream(tool, words, abi, by_port):
    """A pair of four-channel loops loads the even and odd half-lines of a run of FP8 tiles.

    Admit only one complete run with the same live prefix in each tile. Advance both pointers over each
    zero suffix. Clearing the destination before loading leaves the live bytes to the original DMAs.
    """
    loop = abi.get("loop", {})
    base, size = loop.get("streamed_base"), loop.get("streamed_bytes", 0)
    if base is None or not size or size % 4096 or loop.get("rounds") != 1:
        return None
    specs = [by_port.get((False, at)) for at in range(base, base + size, 1024)]
    if None in specs or len({spec[2:] for spec in specs}) != 1:
        return None
    tile, mask = specs[0][2:]
    rows = mask.bit_count()
    if tile != 1024 or rows not in (2, 4, 8) or mask != (1 << rows) - 1:
        return None
    waits = [0x200007F | ch << 12 for ch in range(4)]
    for pc, word in enumerate(words[:-38]):
        if word != waits[0]:
            continue
        a, b = words[pc + 1], words[pc + 19]
        half, end = a >> 20 & 31, words[pc + 15] >> 20 & 31
        host, other = a >> 15 & 31, b >> 15 & 31
        local, upper = a >> 7 & 31, b >> 7 & 31
        if len({0, half, end, host, other, local, upper}) != 7:
            continue

        def body(src, dst, live):
            run = []
            for ch, wait in enumerate(waits):
                step = 64 + (1024 - live * 32 if (ch + 1) % (live // 2) == 0 else 0)
                run += [wait, tool.LOAD | ch << 12 | dst << 7 | src << 15 | half << 20, add(dst, dst, step // 4)]
                if ch == 3:
                    run.append(tool.aimed(0x1063 | dst << 15 | end << 20, -len(run)))
                run.append(add(src, src, step))
            return run

        def pair(live):
            return body(host, local, live) + [add(end, end, 8)] + body(other, upper, live) + waits

        if words[pc:pc + 39] != pair(32):
            continue
        if any(pc < i + tool._distance(w) < pc + 39 for i, w in enumerate(words)
               if w & 127 in (99, 111) and not pc <= i < pc + 39):
            continue
        # VMEM addresses of a DMA count words and those of a scalar store count bytes.
        clear = waits + [0x201013 | rd << 7 | rs << 15 for rd, rs in ((upper, local), (half, end))]
        clear += [0x2023 | upper << 15 | offset << 7 for offset in range(0, 32, 4)]
        clear += [add(upper, upper, 32), tool.aimed(0x1063 | upper << 15 | half << 20, -9), tool.NOP,
                  0x2801067, add(half, 0, 32), add(upper, local, 8)]

        def check(reg):
            start = reg(local)
            return (start is not None and 0 <= start * 4 <= VMEM_BYTES - size and start % 8 == 0
                    and reg(half) == 32 and reg(upper) == start + 8
                    and reg(end) == start + size // 4 and reg(host) == base and reg(other) == base + 32)

        return pc, specs, check, clear + pair(rows)
    return None


def _insert(tool, words, pc, body):
    """Replace the pair of loops and redirect branches that cross it."""
    extra = len(body) - 39
    for i, word in enumerate(words):
        if word & 127 in (99, 111):
            distance = tool._distance(word)
            words[i] = tool.aimed(word, distance + extra * ((i + distance > pc) - (i > pc)))
    words[pc:pc + 39] = body


def _body(transfer, command, registers, halves, size, mask, slot):
    dram, vmem, _, link, half, host, local, left, _ = registers

    def delay(cycles):
        return 0x1067 | cycles << 20

    def loop(body, count):
        if count == 1:
            return body
        branch = transfer.aimed(0x1063 | left << 15, -len(body) - 1)
        return [add(left, 0, count), *body, add(left, left, -1), branch, transfer.NOP]

    words = [slot, add(half, 0, 32)]
    waits = [0x200007F | channel << 12 for channel in range(transfer.CHANNELS)]
    fields = (host << 7 | local << 15 if command == transfer.STORE else host << 15 | local << 7) | half << 20
    for parity in range(2):
        local_start, local_step = (parity * (size // 8), 8) if halves else (parity * 8, 16)
        for start, count in _runs(row for row in range(size // 64) if mask >> (2 * row + parity) & 1):
            words += [add(host, dram, start * 64 + parity * 32), add(local, vmem, local_start + start * local_step)]
            groups, tail = divmod(count, len(waits))

            def batch(n):
                return [word for channel in range(n) for word in
                        (waits[channel], command | channel << 12 | fields, add(host, host, 64), add(local, local, local_step))]

            if groups:
                words += loop(batch(len(waits)), groups)
            if tail:
                words += batch(tail)
    words += waits
    if command == transfer.LOAD:
        # A removed input line was zero. Restore exactly those bytes even when a previous image used the VMEM slot.
        missing = []
        for i in range(size // 32):
            if not mask >> i & 1:
                missing.append(i % 2 * (size // 64) + i // 2 if halves else i)
        for start, count in _runs(sorted(missing)):
            words += [0x201013 | host << 7 | vmem << 15, add(host, host, start * 32)]
            words += loop([0x2023 | host << 15 | offset << 7 for offset in range(0, 32, 4)]
                          + [add(host, host, 32)], count)
        words.append(delay(40))
    return [*words, 0x100067 | link << 15, transfer.NOP]


def compact(code, words, abi, design, specs):
    """Return compacted relocated words and the specs they implement.

    A whole transfer call has one fixed shape at every execution. A port seen by an unsupported
    call or a direct DMA stays whole, including at any other call using it.
    """
    if not specs:
        return words, ()
    tool = _tool("transfer_calls")
    original = [w for w, in struct.iter_unpack("<I", code)]
    try:
        calls, inside = tool._routines(original)
    except ValueError:
        return words, ()
    if not inside or len(inside) != len(words) - min(inside):
        return words, ()
    forms = {pc: tool.routine_form(original[first:], original[pc] >> 7 & 31)
             for pc, first in calls.items() if original[pc + 1] != tool.NOP}
    by_port = {(write, old): (write, old, size, mask) for write, old, size, mask in specs}
    port = {write: _ports([(old, size, old) for op, old, size, _ in specs if op == write]) for write in (False, True)}
    seen, blocked = defaultdict(set), set()
    stream = _stream(tool, original, abi, by_port)
    # Only the main block stays at its original position when the routines are rebuilt.
    if stream and stream[0] + 39 > min(inside):
        return words, ()
    streamed = []

    def visit(pc, write, address, size, reg):
        if stream and stream[0] <= pc < stream[0] + 39:
            if not streamed and (pc != stream[0] + 1 or not stream[2](reg)):
                raise ValueError("unexpected streamed load pointers")
            streamed.append(address)
            return
        shape = None
        if match := port[write](address, 1):
            spec = by_port[write, match[0]]
            if pc in forms:
                registers, step, halves = forms[pc]
                if (step == 64 and size == 32 and reg(registers[0]) == spec[1] and reg(registers[2]) == spec[2]
                        and (not halves or spec[2] == tool.TILE)):
                    shape = spec[2:]
            if shape is None:
                blocked.add(spec)
            seen[pc].add((spec, shape))
        else:
            seen[pc].add((None, None))

    try:
        _walk(code, abi, design, transfer=visit)
    except ValueError:
        return words, ()
    while True:
        bad = {spec for uses in seen.values() if len({None if spec in blocked else shape for spec, shape in uses}) > 1
               for spec, _ in uses if spec is not None}
        if bad <= blocked:
            break
        blocked.update(bad)
    kept = {pc: shape for pc, uses in seen.items() for spec, shape in uses if spec not in blocked and shape is not None}
    if stream:
        stream_pc, tiles, _, stream_body = stream
        if streamed != [old + i for parity in (0, 32) for _, old, _, _ in tiles for i in range(parity, 1024, 64)]:
            return words, ()
        if set(tiles).intersection(spec for uses in seen.values() for spec, _ in uses):
            return words, ()
    if not kept and not stream:
        return words, ()
    rebuilt, blocks = words[:min(inside)], {}
    for pc, first in calls.items():
        slot = words[pc + 1]
        if pc in kept:
            size, mask = kept[pc]
            registers, _, halves = forms[pc]
            command = words[first + 6] & tool.STORE
            body = _body(tool, command, registers, halves, size, mask, slot)
            rebuilt[pc + 1] = tool.NOP
        else:
            body = [words[i] for i, start in inside.items() if start == first]
        key = tuple(body)
        if key not in blocks:
            blocks[key] = len(rebuilt)
            rebuilt += body
        rebuilt[pc] = tool.call(words[pc] >> 7 & 31, blocks[key] - pc)
    applied = {spec for pc, uses in seen.items() if pc in kept for spec, _ in uses}
    if stream:
        try:
            _insert(tool, rebuilt, stream_pc, stream_body)
        except ValueError:
            return words, ()
        applied.update(tiles)
    return rebuilt, tuple(spec for spec in specs if spec in applied)
