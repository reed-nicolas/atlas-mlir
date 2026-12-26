"""Keep one copy of a run of words that an image repeats, and call it.

Two runs are equal when only the DRAM addresses in them differ. A call states the addresses that differ in registers of
their own, and the run copies each one with an ADDI in place of its LUI. So every word of a run issues in the cycle that it
had, and a call adds only its addresses, two redirects, and their delay slots. The VMEM places, the ports, and the DMAs of an
image stay, and `written_out` shows the same program to every check.
"""
from __future__ import annotations

import struct

import numpy as np
from check_delay_floors import _HALTS, _SCALAR_LOADS, _registers, decode_image
from transfer_calls import NOP, _JALR, _routines, aimed, call, distance, written_out

LEAST = 16  # The words that a run has to save.
_PLACE, _LOW, _CALL = 1 << 40, 1 << 41, 1 << 42


def call_runs(design, image, constants):
    """Return IMAGE with its repeated runs called, and the calls, or the image and None.

    CONSTANTS has the words of each DRAM address, a LUI and an ADDI or a LUI alone.
    """
    words = [word for word, in struct.iter_unpack("<I", image)]
    decoded = decode_image(design, image)
    calls, inside = _routines(words)
    rows = {row["id"]: row for row in design.isa["instructions"]}
    used = {index for name, row in decoded for access in ("read", "write")
            for file, index in _registers(rows[name], row, access) if file == "scalar_register"}
    free = [r for r in range(1, 32) if r not in used]
    if len(free) < 2:
        return image, None
    link, *names = free
    lows = {low: high for high, *rest in constants for low in rest}
    highs = {high for high, *_ in constants}
    key = np.array([_PLACE | word & 0xFFF if pc in highs else _LOW | word & 0xFFFFF if pc in lows
                    else _CALL | calls[pc] if pc in calls else word for pc, word in enumerate(words)], dtype=np.uint64)
    end = min(inside, default=len(words))
    # A run may start or end only where no redirect, no delay slot, and no late write of a scalar load is near.
    jumps = {pc: pc + distance(word) for pc, word in enumerate(words) if word & 0x7F in (0x6F, 0x63) and pc not in calls}
    shut = np.zeros(end + 1, bool)
    for pc, (name, _) in enumerate(decoded[:end]):
        if pc in jumps or pc in calls:
            shut[pc + 1] = True
        if name in _SCALAR_LOADS:
            shut[pc + 1:pc + 5] = True
        if name in _HALTS or name.startswith("CSR"):
            shut[pc:pc + 2] = True
    for pc, to in jumps.items():
        if pc < end:
            shut[min(pc, to) + 1:max(pc + 1, to) + 1] = True
    for low, high in lows.items():
        shut[high + 1:low + 1] = True
    halts = np.cumsum([0] + [name in _HALTS or name.startswith("CSR") for name, _ in decoded[:end]])
    places = np.cumsum([0] + [pc in highs for pc in range(end)])
    taken, chosen = np.zeros(end + 1, int), []
    # The hash of each prefix, twice, so that equal runs of any length are found. The words are compared below.
    prefix, full = [], (1 << 64) - 1
    for base in 0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F:
        total, power = np.zeros(end + 1, np.uint64), np.ones(end + 1, np.uint64)
        for pc in range(end):
            word = int(key[pc]) * 0xD6E8FEB86659FD93
            total[pc + 1] = (int(total[pc]) * base + (word ^ word >> 29)) & full
            power[pc + 1] = int(power[pc]) * base & full
        prefix.append((total, power))

    def best(length):
        """The equal runs of LENGTH words that save the most."""
        starts = np.arange(end - length + 1)
        good = ~shut[starts] & ~shut[starts + length] & (halts[starts + length] == halts[starts]) & (
            taken[starts + length] == taken[starts]) & (places[starts + length] - places[starts] <= len(names))
        starts = starts[good]
        if len(starts) < 2:
            return 0, ()
        with np.errstate(over="ignore"):
            (a, p), (b, q) = prefix
            mark = (a[starts + length] - a[starts] * p[length]) ^ (b[starts + length] - b[starts] * q[length]) * np.uint64(3)
        order = np.argsort(mark, kind="stable")
        starts, mark = starts[order], mark[order]
        found = (0, ())
        for group in np.split(starts, np.flatnonzero(mark[1:] != mark[:-1]) + 1):
            if len(group) < 2 or (len(group) - 1) * length <= found[0]:
                continue
            kept, at = [], -1
            for start in group:
                if start >= at and (key[start:start + length] == key[group[0]:group[0] + length]).all():
                    kept.append(int(start))
                    at = start + length
            if len(kept) < 2:
                continue
            ports = _ports(kept, length)
            cost = sum(len(port) for port in ports) + 2
            saved = len(kept) * (length - cost) - length - 2
            found = max(found, (saved, tuple(kept)))
        return found

    def _ports(starts, length):
        """The places of a run whose addresses differ, each as the offsets of its LUI and its ADDI."""
        ports = []
        for at in range(length):
            if starts[0] + at in highs:
                low = [pc - starts[0] for pc, high in lows.items() if high == starts[0] + at and pc < starts[0] + length]
                port = (at, *low)
                if len({tuple(words[start + n] for n in port) for start in starts}) > 1:
                    ports.append(port)
        return ports

    lengths = range(LEAST // 2, min(end // 2, 4096) + 1)
    bound = {length: None for length in lengths}
    while True:
        # A round can only lower what a length saves, so an old number is a bound.
        top = (0, 0, ())
        for length in sorted(lengths, key=lambda n: -(bound[n] if bound[n] is not None else 1 << 30)):
            if bound[length] is not None and bound[length] <= top[0]:
                break
            saved, starts = best(length)
            bound[length] = saved
            top = max(top, (saved, length, starts))
        saved, length, starts = top
        if saved < LEAST:
            break
        chosen.append((length, starts, _ports(starts, length)))
        cover = np.zeros(end + 1, int)
        for start in starts:
            cover[start + 1:start + length + 1] = 1
        taken = taken + np.cumsum(cover)
    if not chosen:
        return image, None
    # Write the image, then the runs, then the routines of the transfers.
    code, places_of, open_calls, at_run = [], {}, [], {start: n for n, (_, starts, _) in enumerate(chosen) for start in starts}

    def put(pc):
        if pc in calls:
            open_calls.append((len(code), calls[pc]))
        code.append(words[pc])

    pc, sites = 0, []
    while pc < end:
        places_of[pc] = len(code)
        if (n := at_run.get(pc)) is None:
            put(pc)
            pc += 1
            continue
        length, _, ports = chosen[n]
        for name, port in zip(names, ports):
            high, *low = (words[pc + at] for at in port)
            code.append(high & ~0xF80 | name << 7)
            code += [word & ~0xF8F80 | name << 7 | name << 15 for word in low]
        sites.append((len(code), n))
        code += [0, NOP]
        pc += length
    places_of[end] = len(code)
    begins = []
    for length, (start, *_), ports in chosen:
        begins.append(len(code))
        copy = {at: name for name, (at, *_) in zip(names, ports)}
        gone = {at for _, *low in ports for at in low}
        for at in range(length):
            if at in copy:
                code.append(NOP | words[start + at] & 0xF80 | copy[at] << 15)
            elif at in gone:
                code.append(NOP)
            else:
                put(start + at)
        code += [_JALR | link << 15 | 1 << 20, NOP]
    moved = len(code) - end
    code += words[end:]
    for at, to in open_calls:
        code[at] = aimed(code[at], to + moved - at)
    for at, n in sites:
        code[at] = call(link, begins[n] - at)
    for pc, to in jumps.items():
        if pc < end and pc in places_of and words[pc] & 0x7F in (0x6F, 0x63) and code[places_of[pc]] == words[pc]:
            code[places_of[pc]] = aimed(words[pc], places_of[to] - places_of[pc])
    written_out(code)
    return struct.pack(f"<{len(code)}I", *code), [
        dict(words=length, calls=len(starts), ports=len(ports)) for length, starts, ports in chosen]
