"""Keep one copy of runs of words that an image repeats, and call them.

A run can call a transfer routine. Each call of the run states its own addresses in unused registers.
The run copies each with an ADDI in place of its LUI, and its original ADDI adds zero. That keeps the issue
cycles within the run, including an ADDI that stands in the delay slot of a transfer call.
"""
from __future__ import annotations

import heapq
import struct

from check_delay_floors import _SCALAR_LOADS, _registers, check_floors, decode_image
import numpy as np
from transfer_calls import _BRANCH, _JAL, _JALR, NOP, _distance, _routines, aimed, call, completed

LEAST = 16  # The words that a run has to save.


def _chosen(key, shut, ports, limit):
    """Return the savings and (words, places) of runs of KEY, the one that saves the most first. None begins or ends at a place in SHUT."""
    found, taken, runs, length = [], np.zeros(len(key), bool), [], LEAST // 2

    # Negative keys occur only once. Skip long windows that contain one or need too many argument registers.
    count = np.cumsum([0, *(pc in ports for pc in range(len(key)))])
    barred = np.cumsum(np.r_[0, key < 0])
    saved = 0

    def row(length, places):
        at = places[0] if places else 0
        args = int(count[at + length] - count[at])
        cost = (1 - len(places)) * (length - 2) + 4 + 2 * args * len(places)
        return cost, length, places

    while 2 * length <= len(key):
        valid = (barred[length:] == barred[:-length]) & (count[length:] - count[:-length] <= limit)
        if not valid.any():
            break
        equal = {}
        for at in np.flatnonzero(valid & ~shut[:-length] & ~shut[length:]).tolist():
            places = equal.setdefault(key[at:at + length].tobytes(), [])
            if not places or at >= places[-1] + length:
                places.append(at)
        found += [row(length, places) for places in equal.values() if len(places) > 1]
        length += length // 10 + 1  # Every length would take much longer.
    heapq.heapify(found)
    while found and found[0][0] <= -LEAST:
        cost, length, places = heapq.heappop(found)
        if len(free := [at for at in places if not taken[at:at + length].any()]) < len(places):
            heapq.heappush(found, row(length, free))
            continue
        saved -= cost
        runs.append((length, places))
        for at in places:
            taken[at:at + length] = True
    return saved, runs


def _scalars(design, decoded):
    rows = {row["id"]: row for row in design.isa["instructions"]}
    return [{index for access in ("read", "write")
            for file, index in _registers(rows[name], row, access) if file == "scalar_register"}
            for name, row in decoded]


def call_runs(design, image, base):
    """Return IMAGE with its repeated runs called, where each run stands, and the new place of each word.

    A run takes a DRAM address only when the first use of the LUI completes it and no jump separates them.
    It holds a loop whole or not at all. An image in which a call would break a floor stays.
    """
    words, decoded = [word for word, in struct.iter_unpack("<I", image)], decode_image(design, image)
    used = _scalars(design, decoded)
    calls, inside = _routines(words)
    end = min(inside, default=len(words))
    free = sorted(set(range(1, 32)).difference(*used))
    if not free:
        return image, [], range(len(words))
    link = free.pop(0)
    ports = {}
    targets = {pc + _distance(word) for pc, word in enumerate(words[:end]) if word & 0x7F in (_JAL, _BRANCH)}
    dram = {row["rd"] for name, row in decoded if name == "LUI" and row["upper_immediate"] << 12 >= base}
    key, shut = np.array(words[:end]), np.zeros(end + 1, bool)
    for pc, (name, row) in enumerate(decoded[:end]):
        if pc not in calls and words[pc] & 0x7F in (_JAL, _BRANCH):
            first, last = sorted((pc, pc + _distance(words[pc])))
            shut[first + 1:last + 1] = shut[pc + 1] = True
        if name in _SCALAR_LOADS:
            shut[pc + 1:pc + 4] = True
    # Match calls by target, and both halves of an address by register. No boundary may split a pair.
    closed = shut.copy()
    for pc, (name, row) in enumerate(decoded[:end]):
        if pc in calls:
            key[pc] = 1 << 32 | calls[pc]
            shut[pc + 1] = True
        elif name == "LUI" and row["rd"] in dram:
            key[pc] = -pc - 1
            register = row["rd"]
            low = next((at for at in range(pc + 1, end)
                        if register in used[at] or words[at] & 0x7F in (_JAL, _BRANCH)), end)
            if low in calls:
                low += 1
            if (register and words[pc] >= base and low < end and words[low] & 0xFFFFF == completed(register)
                    and not any(at in targets for at in range(pc + 1, low + 1))
                    and not (pc and words[pc - 1] & 0x7F in (_JAL, _BRANCH))):
                ports[pc] = low
                key[pc], key[low] = 2 << 32 | register, 3 << 32 | register
                shut[pc + 1:low + 1] = True
        elif name == "ADDI" and row["rd"] in dram and key[pc] < 1 << 32:
            key[pc] = -pc - 1
    parameterized = _chosen(key, shut, ports, len(free))
    # A shorter equal run can start between the two words of an address. Keep the smaller image.
    plain = np.array(words[:end])
    for pc, (name, row) in enumerate(decoded[:end]):
        if name in ("LUI", "ADDI") and row["rd"] in dram or pc in calls or pc - 1 in calls:
            plain[pc] = -pc - 1
    _, runs = max(_chosen(plain, closed, {}, 0), parameterized, key=lambda plan: plan[0])
    code, places, sites, pc = [], {}, {start: length for length, starts in runs for start in starts}, 0
    while pc < end:
        places[pc] = len(code)
        if pc in sites:
            for reg, high in zip(free, (at for at in range(pc, pc + sites[pc]) if at in ports)):
                code += [words[high] & ~0xF80 | reg << 7, words[ports[high]] & ~0xFFFFF | completed(reg)]
            places[pc] = len(code)
            code += [0, NOP]
        else:
            code.append(words[pc])
        pc += sites.get(pc, 1)
    for number, (length, starts) in enumerate(runs):
        runs[number] = dict(word=len(code), words=length, calls=len(starts))
        for start in starts:
            code[places[start]] = call(link, len(code) - places[start])
            places.update((start + at, len(code) + at) for at in range(length))
        first = starts[0]
        body = words[first:first + length]
        for reg, high in zip(free, (at for at in range(first, first + length) if at in ports)):
            body[high - first] = NOP | words[high] & 0xF80 | reg << 15
            body[ports[high] - first] &= 0xFFFFF
        code += [*body, _JALR | link << 15 | 1 << 20, NOP]
    places.update((pc, pc + len(code) - end) for pc in range(end, len(words)))
    code += words[end:]
    for pc, first in calls.items():
        code[places[pc]] = aimed(words[pc], places[first] - places[pc])
    after = struct.pack(f"<{len(code)}I", *code)
    if not runs or check_floors(design, after):
        return image, [], range(len(words))
    return after, runs, [places[pc] for pc in range(len(words))]


def check_runs(design, before, after):
    """Refuse AFTER unless it is BEFORE word for word once each run stands in the places of its calls again."""
    old, new = ([word for word, in struct.iter_unpack("<I", image)] for image in (before, after))
    calls, inside = _routines(new)
    runs = {pc: first for pc, first in calls.items() if new[pc + 1] == NOP}
    firsts = set(runs.values())
    used = _scalars(design, decode_image(design, before))
    targets = {pc + _distance(word) for pc, word in enumerate(new) if word & 0x7F in (_JAL, _BRANCH)}
    free = set(range(1, 32)).difference(*used)
    code, places, jumps, args = [], {}, {}, {}
    wrong = "with its runs written out, the image has another word than the program had"
    for pc, word in enumerate(new):
        if inside.get(pc) in firsts or pc - 1 in runs:
            continue
        if not args:  # A branch cannot skip an argument and land on the call.
            places[pc] = len(code)
        rd = word >> 7 & 31
        if rd in free and word & 0x7F == 0x37:
            if rd in args or pc + 1 >= len(new) or new[pc + 1] & 0xFFFFF != completed(rd):
                raise ValueError(wrong)
            args[rd] = word & ~0xF80, new[pc + 1] & ~0xFFFFF
            continue
        if rd in args and word & 0xFFFFF == completed(rd) and new[pc - 1] & 0x7F == 0x37:
            continue
        if pc not in runs:
            if args:
                raise ValueError(wrong)
            if word & 0x7F in (_JAL, _BRANCH):
                jumps[len(code)] = pc
            code.append(word)
            continue
        if rd not in free or rd in args:
            raise ValueError("a call of a run links by a register that is in use")
        pending = {}
        at = runs[pc]
        while new[at] & 0x707F != _JALR:
            word = new[at]
            reg, src = word >> 7 & 31, word >> 15 & 31
            if pending and at in targets:
                raise ValueError(wrong)
            if word == completed(reg) and reg in pending:
                word |= pending.pop(reg)
            elif pending and (len(code) >= len(old) or pending.keys() & used[len(code)] or
                              word & 0x7F in (_JAL, _BRANCH) and at not in calls):
                raise ValueError(wrong)
            if word & 0xFFF0707F == NOP and src in args:
                high, pending[reg] = args.pop(src)
                word = high | reg << 7
            if at in calls:
                if pending and (len(pending) != 1 or new[at + 1] != completed(next(iter(pending)))):
                    raise ValueError(wrong)
                jumps[len(code)] = at
            code.append(word)
            at += 1
        if args or pending:
            raise ValueError(wrong)
    for at, pc in jumps.items():
        target = pc + _distance(new[pc])
        code[at] = aimed(new[pc], places[target] - at) if target in places else None
    if code != old or args:
        raise ValueError(wrong)
