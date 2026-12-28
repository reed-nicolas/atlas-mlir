"""Keep one copy of each run of words that an image repeats, and call it.

A run has the same words wherever it is called, so a call needs no register but its link. The words of a run issue in the
cycles that they had. A call takes four more, for the JAL, the JALR, and their slots.
"""
from __future__ import annotations

from itertools import accumulate, pairwise
import struct

from check_delay_floors import _SCALAR_LOADS, _registers, check_floors, decode_image
import numpy as np
from transfer_calls import _BRANCH, _JAL, _JALR, NOP, _distance, _routines, aimed, call, written_out

LEAST = 16  # The words that a run has to save.


def _best(marks, shut, length, taken):
    """Return the words that the best run of LENGTH words saves beside those TAKEN, LENGTH, and where it is called."""
    starts = np.arange(len(shut) - length)
    starts = starts[~shut[starts] & ~shut[starts + length] & (taken[starts] == taken[starts + length])]
    mark = marks[0][starts + length] - marks[0][starts] * marks[1][length]
    order, best = np.argsort(mark, kind="stable"), (LEAST - 1, length, [])
    for a, b in pairwise([0, *np.flatnonzero(np.diff(mark[order])) + 1, len(order)]):
        if (b - a - 1) * length <= best[0]:
            continue
        places = []
        for start in starts[order[a:b]].tolist():
            if not places or start >= places[-1] + length:
                places.append(start)
        best = max(best, (len(places) * (length - 2) - length - 2, length, places))
    return best


def _chosen(key, shut):
    """Return the (words, places) of the runs that save words, the one that saves the most first."""
    factor, wrap = 0x9E3779B97F4A7C15, (1 << 64) - 1
    # The mark of a run follows from these sums and powers. `check_runs` compares the words themselves.
    marks = [np.array([*accumulate(row, step, initial=first)], np.uint64) for row, step, first in (
        (key, lambda total, word: total * factor + word & wrap, 0), (key, lambda power, _: power * factor & wrap, 1))]
    taken, runs = np.zeros(len(shut), int), []
    bound = dict.fromkeys(range(LEAST // 2, len(key) // 2 + 1), len(key))
    while True:
        best = LEAST - 1, 0, []
        for length in sorted(bound, key=bound.get, reverse=True):
            if bound[length] <= best[0]:
                break  # A length never saves more than it did before.
            found = _best(marks, shut, length, taken)
            bound[length], best = found[0], max(best, found)
        _, length, places = best
        if not places:
            return runs
        runs.append((length, places))
        for start in places:
            taken[start + 1:] += np.minimum(np.arange(1, len(taken) - start), length)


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
    jumps = {pc: pc + _distance(word) for pc, word in enumerate(words) if word & 0x7F in (_JAL, _BRANCH)}
    key, shut, high = words[:end], np.zeros(end + 1, bool), set()
    for pc, (name, row) in enumerate(decoded[:end]):
        low = name == "ADDI" and row["rd"] == row["rs1"] in high
        if low or name == "LUI":
            high.discard(row["rd"])
        if whole := name == "LUI" and row["upper_immediate"] << 12 >= base:
            high.add(row["rd"])
        if low or whole or calls.keys() & {pc, pc - 1}:
            key[pc] = -pc
        elif pc in jumps:
            shut[min(pc, jumps[pc]) + 1:max(pc + 1, jumps[pc]) + 1] = True
        if name in _SCALAR_LOADS:  # It writes its register in the third cycle, in which a JAL may not write its link.
            shut[pc + 1:pc + 4] = True
    kept = image, [], range(len(words))
    if not link or not (runs := _chosen(key, shut)):
        return kept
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
    for pc, to in jumps.items():
        code[places[pc]] = aimed(words[pc], places[to] - places[pc])
    after = struct.pack(f"<{len(code)}I", *code)
    return kept if check_floors(design, after) else (after, runs, [places[pc] for pc in range(len(words))])


def check_runs(design, before, after):
    """Refuse AFTER unless it is BEFORE word for word with its runs written out, but for the four NOPs of each call."""
    old, new = ([word for word, in struct.iter_unpack("<I", image)] for image in (before, after))
    calls, inside = _routines(new)
    runs = {pc: first for pc, first in calls.items() if new[pc + 1] == NOP}
    links = {("scalar_register", new[pc] >> 7 & 31) for pc in runs}
    rows = {row["id"]: row for row in design.isa["instructions"]}
    if any(links & _registers(rows[name], row, access) for name, row in decode_image(design, before)
           for access in ("read", "write")):
        raise ValueError("a call of a run links by a register that is in use")
    added = {*runs, *(pc for pc, first in inside.items() if new[pc] & 0x707F == _JALR and first in runs.values())}
    (old, _), (new, origin) = written_out(old), written_out(new)
    kept = [not {pc, pc - 1} & added for pc in origin]
    index = [0, *accumulate(kept)]

    def same(at, pc):
        if old[at] & 0x7F in (_JAL, _BRANCH):
            return aimed(new[pc], 0) == aimed(old[at], 0) and index[pc + _distance(new[pc])] == at + _distance(old[at])
        return new[pc] == old[at]

    if sum(kept) != len(old):
        raise ValueError("the program has more or fewer words with its runs written out")
    if wrong := [pc for pc, stays in enumerate(kept) if stays and not same(index[pc], pc)]:
        raise ValueError(f"word {origin[wrong[0]]}: another word than the program had")
