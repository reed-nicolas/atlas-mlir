"""The two forms of call that an image may hold, and the image with these calls written out in place.

A routine moves one block between DRAM and VMEM, line by line. The hub takes one access of a 64-byte DRAM line at a time and
works on four lines. The DMA engine sends the two halves of a line one after the other, so a command longer than half a
line waits for itself. The routine has commands of half a line on four lines under way, and moves the lower half of each
line first. It stands behind a word that does not run on into it. `JAL link` with SLOT in the delay slot enters it at its
first word, and it returns by `JALR x0, link, 1`, since the link names that slot.

A run is a part of the image that stands there once and is called where it belongs (call_runs.py). `JAL link` with a NOP in
the delay slot enters it, and it returns as a routine does. It can call routines, but no run. A tool that follows an image
writes the calls out first, and then needs no rule for a call or a return.
"""
from __future__ import annotations

from itertools import takewhile
import json
from pathlib import Path

NOP = 0x13
SLOT = 0x301067  # DELAY 3. A scalar load right before the call writes its register in that time, and nothing else may.
_HOST = json.loads((Path(__file__).resolve().parents[1] / "runtime/selected-host-map.json").read_text())
LINE, CHANNELS = _HOST["dram_line_bytes"], _HOST["dram_lines_in_flight"]  # The lines that the hub works on at once.
HALF = LINE // 2  # The loop of load-atlas-lines loads this much at a time too.
GROUP = LINE * CHANNELS  # The bytes whose half lines one pass of the loop of a routine moves.
TILE = 32 * LINE  # The rows of a tile, a line each.
REACH = 2048 - HALF  # The most half lines, in bytes, that one ADDI goes ahead, since it adds less than 2 KiB.
LOAD, STORE = 0x7B, 0x200007B  # The commands without their fields.
_JAL, _BRANCH, _BNE, _JALR, _WAIT = 0x6F, 0x63, 0x1063, 0x67, 0x200007F
_HALTS = 0x73, 0x100073
_WRITES = 0x03, 0x13, 0x17, 0x33, 0x37, _JAL, _JALR, 0x73  # The words that can write a scalar register.
_SCALE = 0x6003  # SELD and SELI, which write a scale register.


def distance(word):
    """The words from a JAL or a branch to its target."""
    if word & 0x7F == _JAL:
        value, bits = (word >> 21 & 0x3FF) | (word >> 20 & 1) << 10 | (word >> 12 & 0xFF) << 11 | (word >> 31) << 19, 20
    else:
        value, bits = (word >> 8 & 15) | (word >> 25 & 63) << 4 | (word >> 7 & 1) << 10 | (word >> 31) << 11, 12
    return value - (value >> bits - 1 << bits)


def aimed(word, distance):
    """A JAL or a branch with another distance."""
    bits = 20 if word & 0x7F == _JAL else 12
    if not -(1 << bits - 1) <= distance < 1 << bits - 1:
        raise ValueError(f"a branch over {distance} words, with the calls written out")
    if bits == 20:
        return word & 0xFFF | (distance & 0x3FF) << 21 | (distance >> 10 & 1) << 20 | (distance >> 11 & 0xFF) << 12 | (
            distance >> 19 & 1) << 31
    return word & 0x1FFF07F | (distance & 15) << 8 | (distance >> 4 & 63) << 25 | (distance >> 10 & 1) << 7 | (
        distance >> 11 & 1) << 31


def call(link, distance):
    return aimed(_JAL | link << 7, distance)


def routine(command, registers, step=LINE, halves=False):
    """The words that move a block of a multiple of GROUP bytes. They change the last six of the REGISTERS.

    A line in DRAM starts STEP bytes after the one before. With HALVES the block is one tile with a row in each line, and
    VMEM has the first halves of all rows before the second ones.
    """
    dram, vmem, size, link, half, host, local, left, again = registers
    ahead, second = (HALF // 4, TILE // 8) if halves else (LINE // 4, HALF // 4)
    fields = (host << 15 | local << 7 if command == LOAD else host << 7 | local << 15) | half << 20

    def add(rd, rs1, immediate):
        return NOP | rd << 7 | rs1 << 15 | (immediate & 0xFFF) << 20

    steps = [add(host, host, min(REACH, step - at)) for at in range(0, step, REACH)]
    waits = [_WAIT | channel << 12 for channel in range(CHANNELS)]
    lines = [word for channel, wait in enumerate(waits) for word in (
        *steps, wait, command | channel << 12 | fields, add(local, local, ahead))][len(steps):]
    inner = [*lines, *steps[1:], add(left, left, -GROUP), aimed(_BNE | left << 15, -len(lines) - len(steps)), steps[0]]
    # Once from the first byte, and once more for the upper half of each line. The word behind a branch is in its delay slot.
    return [add(half, 0, HALF), add(host, dram, 0), add(local, vmem, 0), add(again, 0, 1),
            add(left, size, 0), *inner, add(host, dram, HALF), add(local, vmem, second),
            aimed(_BNE | again << 15, -len(inner) - 3), add(again, 0, 0),
            *waits, _JALR | link << 15 | 1 << 20, NOP]


SIZE = len(routine(LOAD, range(1, 10)))


def routine_form(body, link):
    """The registers, the step, and the halves of the routine that BODY can only be, if a call with LINK goes there."""
    half, host, local, again, left = (word >> 7 & 31 for word in body[:5])
    dram, vmem, size = (body[at] >> 15 & 31 for at in (1, 2, 4))
    step = sum(word >> 20 for word in takewhile(lambda word: word & 0x7F == NOP, body[8:]))
    return (dram, vmem, size, link, half, host, local, left, again), step, body[7] >> 20 == HALF // 4


def _need(good, pc, why):
    if not good:
        raise ValueError(f"word {pc}: {why}")


def _jumps(words):
    return {pc: pc + distance(word) for pc, word in enumerate(words) if word & 0x7F in (_JAL, _BRANCH)}


def _bounded(words, jumps, first):
    """Whether the words before FIRST do not run on into it."""
    return first > 1 and (words[first - 1] in _HALTS and first - 2 not in jumps or words[first - 2] & 0x707F == _JALR
                          or words[first - 2] & 0xFFF == _JAL)


def _routine_end(words, first, link):
    """The word behind the routine at FIRST that returns by LINK, or None if none stands there."""
    if len(body := words[max(first, 0):]) < SIZE:
        return None
    registers, *form = routine_form(body, link)
    if len({0, *registers}) < 10 or not form[0]:
        return None
    good = routine(body[6] & STORE, registers, *form)
    return first + len(good) if body[:len(good)] == good else None


def run_sites(words):
    """Return {call: first word of its run} and {word in a run: first word}, and refuse a run that a check could not follow."""
    jumps = _jumps(words)
    calls = {pc: to for pc, to in jumps.items() if words[pc] >> 7 & 31 and words[pc] & 0x7F == _JAL and words[pc + 1:pc + 2] == [NOP]}
    inside, links = {}, {}
    for pc, first in calls.items():
        link = words[pc] >> 7 & 31
        if first not in links:
            last = next((at for at in range(max(first, 0), len(words)) if words[at] == _JALR | link << 15 | 1 << 20), -1)
            _need(first <= last and words[last + 1:last + 2] == [NOP], pc, "a JAL that links calls no run")
            _need(last - 1 not in jumps, last, "a run returns in the delay slot of a jump")
            _need(_routine_end(words, first, link) is None, pc, "a call of a routine has another word in its delay slot")
            _need(_bounded(words, jumps, first), first, "the word before a run runs on into it")
            for at in range(first, last + 2):
                _need(at not in inside and at not in calls, at, "a run holds another one or its call")
                _need(at == last or words[at] & 0x707F != _JALR, at, "a run holds another JALR")
                _need(words[at] & 0x7F not in _WRITES or words[at] & 0x607F == _SCALE or words[at] >> 7 & 31 != link, at,
                      "a run changes its link")
                inside[at] = first
        _need(links.setdefault(first, link) == link and pc - 1 not in jumps, pc, "a JAL that links calls no run")
    for pc, to in jumps.items():
        _need(pc in calls or words[pc] & 0x7F == _JAL and words[pc] >> 7 & 31 or inside.get(pc) == inside.get(to), pc,
              "a jump into or out of a run")
        _need(to - 1 not in calls, pc, "a jump to the delay slot of a call")
        _need(to not in inside or words[to - 1] & 0x707F != _JALR, pc, "a jump to the delay slot of a return")
    return calls, inside


def call_sites(words):
    """Return {call: first word of its routine}, and refuse every other use of a link or a JALR."""
    jumps, (runs, held) = _jumps(words), run_sites(words)
    calls = {pc: target for pc, target in jumps.items() if words[pc] & 0x7F == _JAL and words[pc] >> 7 & 31 and pc not in runs}
    returns = {pc for pc, word in enumerate(words) if word & 0x707F == _JALR}
    ends = {}
    for pc, first in calls.items():
        link = words[pc] >> 7 & 31
        ends[first] = end = _routine_end(words, first, link)
        _need(end, pc, "a JAL that links calls no routine")
        # In numbers of its own, since the comparison above would follow a fault in `routine`.
        _need(words[end - 2] == 0x100067 | link << 15, pc, "a routine returns to another word than the one behind the slot")
        _need(words[pc + 1:pc + 2] == [SLOT] and not {pc - 1} & {*jumps, *returns}, pc, "a call has another word in its delay slot, or is in one")
        _need(_bounded(words, jumps, first), first, "the word before a routine runs on into it")
    inside = {pc: first for first, end in ends.items() for pc in range(first, end)}
    for pc in returns:
        _need(pc in inside or pc in held, pc, "JALR target is unknown")
    for pc, target in jumps.items():
        _need(pc in calls or pc in runs or inside.get(pc) == inside.get(target), pc, "a jump into or out of a routine")
        _need(target - 1 not in calls, pc, "a jump to the delay slot of a call")
    return calls, inside


def _in_place(words, calls, inside, once):
    """Write out CALLS, whose words are INSIDE, and return the words and the word that each of them comes from."""
    bodies, flat, origin, starts = {}, [], [], {}
    for pc, first in inside.items():
        bodies.setdefault(first, []).append(pc)
    for pc, word in enumerate(words):
        if pc in inside:
            continue
        starts[pc] = len(flat)
        flat.append(NOP if pc in calls else word)
        origin.append(pc)
        if body := bodies.get(calls.get(pc - 1)):
            flat += [NOP if words[at] & 0x707F == _JALR or once and words[at] & 0x7F == _BRANCH else words[at] for at in body]
            origin += body
    starts[len(words)] = len(flat)
    for pc, at in starts.items():
        if pc < len(words) and pc not in calls and words[pc] & 0x7F in (_JAL, _BRANCH):
            target = pc + distance(words[pc])
            if target not in starts:
                raise ValueError(f"word {pc}: redirect leaves the program")
            try:
                flat[at] = aimed(words[pc], starts[target] - at)
            except ValueError as error:
                raise ValueError(f"word {pc}: {error}") from None
    return flat, origin


def written_out(words, once=False):
    """Return the words with each call replaced by what it calls, and the word that each of them comes from.

    The JAL and the JALR become NOPs, which take the same cycle. With ONCE the loops of a routine run once, so that the time
    through it is a lower bound and nothing splits the block around a call.
    """
    if not any(word & 0x707F == _JALR for word in words):
        return list(words), range(len(words))
    # The routines come first, so that a run holds only jumps of its own.
    flat, origin = _in_place(words, *call_sites(words), once)
    flat, places = _in_place(flat, *run_sites(flat), False)
    return flat, [origin[at] for at in places]
