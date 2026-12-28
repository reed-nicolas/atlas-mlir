"""Keep one copy of each run of words that an image repeats, and call it.

A run has the same words wherever it is called, so a call needs no register but its link. The words of a run issue in the
cycles that they had. A call takes four more, for the JAL, the JALR, and their slots.
"""
from __future__ import annotations

import heapq
import struct

from check_delay_floors import _SCALAR_LOADS, _registers, check_floors, decode_image
import numpy as np
from transfer_calls import _BRANCH, _JAL, _JALR, NOP, _distance, _routines, aimed, call, written_out

LEAST = 16  # The words that a run has to save.


def _chosen(key, shut):
    """Return the (words, places) of runs of KEY, the one that saves the most first. None begins or ends at a place in SHUT."""
    found, taken, runs, length = [], np.zeros(len(key), bool), [], LEAST // 2

    def row(length, places):
        return (1 - len(places)) * (length - 2) + 4, length, places

    while 2 * length <= len(key):
        equal = {}
        for at in np.flatnonzero(~shut[:-length] & ~shut[length:]).tolist():
            places = equal.setdefault(key[at:at + length].tobytes(), [])
            if not places or at >= places[-1] + length:
                places.append(at)
        found += [row(length, places) for places in equal.values() if len(places) > 1]
        length += length // 10 + 1  # Every length would save half a percent more.
    heapq.heapify(found)
    while found and found[0][0] <= -LEAST:
        _, length, places = heapq.heappop(found)
        if len(free := [at for at in places if not taken[at:at + length].any()]) < len(places):
            heapq.heappush(found, row(length, free))
            continue
        runs.append((length, places))
        for at in places:
            taken[at:at + length] = True
    return runs


def call_runs(design, image, base):
    """Return IMAGE with its repeated runs called, where each run stands, and the new place of each word.

    The linker may change an address in DRAM, which is a LUI of BASE or more and its ADDI, and a call of a transfer routine.
    So a run holds none of them. It also holds no part of a loop. An image in which a call would break a floor stays.
    """
    words, decoded = [word for word, in struct.iter_unpack("<I", image)], decode_image(design, image)
    rows = {row["id"]: row for row in design.isa["instructions"]}
    used = {index for name, row in decoded for access in ("read", "write")
            for file, index in _registers(rows[name], row, access) if file == "scalar_register"}
    calls, inside = _routines(words)
    end, link = min(inside, default=len(words)), min({*range(1, 32)} - used, default=0)
    dram = {row["rd"] for name, row in decoded if name == "LUI" and row["upper_immediate"] << 12 >= base}
    key, shut = np.array(words[:end]), np.zeros(end + 1, bool)
    for pc, (name, row) in enumerate(decoded[:end]):
        if name in ("LUI", "ADDI") and row["rd"] in dram or calls.keys() & {pc, pc - 1}:
            key[pc] = -pc
        elif words[pc] & 0x7F in (_JAL, _BRANCH):
            first, last = sorted((pc, pc + _distance(words[pc])))
            shut[first + 1:last + 1] = shut[pc + 1] = True
        if name in _SCALAR_LOADS:  # It writes its register in the third cycle, in which a JAL may not write its link.
            shut[pc + 1:pc + 4] = True
    runs = _chosen(key, shut) if link else []
    code, places, sites, pc = [], {}, {start: length for length, starts in runs for start in starts}, 0
    while pc < end:
        places[pc] = len(code)
        code += [0, NOP] if pc in sites else [words[pc]]
        pc += sites.get(pc, 1)
    for number, (length, starts) in enumerate(runs):
        runs[number] = dict(word=len(code), words=length, calls=len(starts))
        for start in starts:
            code[places[start]] = call(link, len(code) - places[start])
            places.update((start + at, len(code) + at) for at in range(length))
        code += [*words[starts[0]:starts[0] + length], _JALR | link << 15 | 1 << 20, NOP]
    places.update((pc, pc + len(code) - end) for pc in range(end, len(words)))
    code += words[end:]
    for pc, first in calls.items():
        code[places[pc]] = aimed(words[pc], places[first] - places[pc])
    after = struct.pack(f"<{len(code)}I", *code)
    if not runs or check_floors(design, after):
        return image, [], range(len(words))
    return after, runs, [places[pc] for pc in range(len(words))]


def check_runs(design, before, after):
    """Refuse AFTER unless it is BEFORE word for word with its runs written out, but for the four NOPs of each call."""
    old, new = ([word for word, in struct.iter_unpack("<I", image)] for image in (before, after))
    sites = [pc for pc in _routines(new)[0] if new[pc + 1] == NOP]
    links, added = {("scalar_register", new[pc] >> 7 & 31) for pc in sites}, {at for pc in sites for at in (pc, pc + 1)}
    rows = {row["id"]: row for row in design.isa["instructions"]}
    if any(links & _registers(rows[name], row, access) for name, row in decode_image(design, before)
           for access in ("read", "write")):
        raise ValueError("a call of a run links by a register that is in use")
    if [word for word, pc in zip(*written_out(new)) if pc not in added] != written_out(old)[0]:
        raise ValueError("with its runs written out, the image has another word than the program had")
