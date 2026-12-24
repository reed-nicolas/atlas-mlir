"""The one form of call that an image may hold, and the image with these calls written out in place.

A routine moves one block between DRAM and VMEM. It stands behind a word that does not run on into it, holds no redirect but
BNE within itself, and leaves by `JALR x0, link, 1` with a NOP in the delay slot. Only `JAL link` enters it, at its first
word. The link of a JAL is the index of its own delay slot, so the return goes to the word behind that. A tool that follows
an image writes the calls out first, and then needs no rule for a call or a return.
"""
from __future__ import annotations

NOP = 0x13
_JAL, _BRANCH, _DMA, _WAIT, _LUI = 0x6F, 0x63, 0x7B, 0x7F, 0x37
_ADDI, _ADD, _JALR, _DELAY, _BNE = 0x13, 0x33, 0x67, 0x1067, 0x1063  # With the bits of funct3.
_HALTS = 0x73, 0x100073


class TooFar(ValueError):
    """A conditional branch that would leave its range. The image is legal, but no tool could follow it with its calls."""


def _rd(word):
    return word >> 7 & 31


def _returns(word):
    return word & 0x707F == _JALR


def _distance(word):
    """The words from a JAL or a branch to its target."""
    if word & 0x7F == _JAL:
        value, bits = (word >> 21 & 0x3FF) | (word >> 20 & 1) << 10 | (word >> 12 & 0xFF) << 11 | (word >> 31) << 19, 20
    else:
        value, bits = (word >> 8 & 15) | (word >> 25 & 63) << 4 | (word >> 7 & 1) << 10 | (word >> 31) << 11, 12
    return value - (value >> bits - 1 << bits)


def _aimed(word, distance):
    """A JAL or a branch with another distance."""
    if word & 0x7F == _JAL:
        fields, bits = (distance & 0x3FF) << 21 | (distance >> 10 & 1) << 20 | (distance >> 11 & 0xFF) << 12, 20
        fields, kept = fields | (distance >> 19 & 1) << 31, word & 0xFFF
    else:
        fields, bits = (distance & 15) << 8 | (distance >> 4 & 63) << 25 | (distance >> 10 & 1) << 7, 12
        fields, kept = fields | (distance >> 11 & 1) << 31, word & 0x1FFF07F
    if not -(1 << bits - 1) <= distance < 1 << bits - 1:
        raise TooFar(f"a branch over {distance} words, with the calls written out")
    return kept | fields


def _routines(words):
    """Return {first word: (JALR, link)} and {call: first word}, and refuse every other use of a link or a JALR."""
    jumps = {pc: pc + _distance(word) for pc, word in enumerate(words) if word & 0x7F in (_JAL, _BRANCH)}
    calls = {pc: target for pc, target in jumps.items() if words[pc] & 0x7F == _JAL and _rd(words[pc])}
    returns, routines = [pc for pc, word in enumerate(words) if _returns(word)], {}

    def need(good, pc, why):
        if not good:
            raise ValueError(f"word {pc}: {why}")

    def jumped(pc):
        return pc >= 1 and (pc - 1 in jumps or _returns(words[pc - 1]))

    for pc, first in calls.items():
        last = next((at for at in returns if at >= first), None)
        need(last is not None and first >= 2, pc, "a JAL that links calls no routine")
        link = _rd(words[pc])
        need(routines.setdefault(first, (last, link)) == (last, link), pc, "two calls of a routine have another link")
        need(not jumped(pc), pc, "a call in a delay slot")
        need(pc + 2 < len(words), pc, "a call without a word to return to")
        slot = words[pc + 1]
        reads = {slot >> 15 & 31} if slot & 0x707F == _ADDI else {slot >> 15 & 31, slot >> 20 & 31}
        need(slot & 0x707F == _DELAY or slot & 0x7F == _LUI and _rd(slot) != link
             or slot & 0x707F in (_ADDI, _ADD) and link not in reads | {_rd(slot)},
             pc + 1, "the delay slot of a call holds neither a DELAY nor a scalar word without the link")
    for pc in returns:
        need(pc in {last for last, _ in routines.values()}, pc, "JALR target is unknown")
    inside = {}
    for first, (last, link) in routines.items():
        need(words[last] == 1 << 20 | link << 15 | _JALR and last + 1 < len(words) and words[last + 1] == NOP,
             last, "a routine does not return behind the delay slot of its call")
        before = words[first - 1] in _HALTS and not jumped(first - 1)
        jump = words[first - 2]
        need(before or first - 2 in jumps and jump & 0x7F == _JAL and not _rd(jump) or _returns(jump),
             first, "the word before a routine runs on into it")
        for pc in range(first, last):
            word = words[pc]
            need(word & 0x7F in (_DMA, _WAIT) or word & 0x707F == _BNE and first <= jumps[pc] < last and pc + 1 < last
                 and words[pc + 1] & 0x707F == _ADDI or word & 0x707F == _ADDI and _rd(word) != link,
                 pc, "a routine holds a word that it may not hold")
        need(not inside.keys() & range(first, last + 2), first, "two routines overlap")
        inside.update(dict.fromkeys(range(first, last + 2), first))
    for pc, target in jumps.items():
        need(pc not in calls or pc not in inside, pc, "a call in a routine")
        need(pc in calls or inside.get(pc) == inside.get(target), pc, "a jump into or out of a routine")
        need(target - 1 not in calls, pc, "a jump to the delay slot of a call")
    return routines, calls, inside


def written_out(words, once=False):
    """Return the words with each call replaced by its routine, and the word that each of them comes from.

    The JAL and the JALR become NOPs, which take the same cycle. With ONCE the loops of a routine run once, so that the time
    through it is a lower bound and nothing splits the block around a call.
    """
    if not any(map(_returns, words)):
        return list(words), range(len(words))
    routines, calls, inside = _routines(words)
    flat, origin, starts = [], [], {}
    for pc, word in enumerate(words):
        if pc in inside:
            continue
        starts[pc] = len(flat)
        flat.append(NOP if pc in calls else word)
        origin.append(pc)
        if pc - 1 in calls:
            first = calls[pc - 1]
            body = range(first, routines[first][0])
            flat += [NOP if once and words[at] & 0x7F == _BRANCH else words[at] for at in body] + [NOP, NOP]
            origin += [*body, body.stop, body.stop + 1]
    starts[len(words)] = len(flat)
    for pc, at in starts.items():
        if pc < len(words) and pc not in calls and words[pc] & 0x7F in (_JAL, _BRANCH):
            target = pc + _distance(words[pc])
            if target not in starts:
                raise ValueError(f"word {pc}: redirect leaves the program")
            flat[at] = _aimed(words[pc], starts[target] - at)
    return flat, origin
