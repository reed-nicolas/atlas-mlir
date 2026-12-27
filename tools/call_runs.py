"""Keep one copy of each run of words that an image repeats, and call it.

Two runs are equal when only DRAM addresses differ. A call states the addresses that differ in registers that the image does
not use, and the run copies each with an ADDI in place of its LUI. So the words of a run issue in the cycles that they had,
and `written_out` shows every check the program from before with the calls between its words. A call takes a cycle for each
word that states an address, two for the JAL and its slot, and two for the return. The choice of runs counts the words that
they save, not these cycles, so a run that is called often and saves few words can cost more cycles than loading them.
"""
from __future__ import annotations

import struct

import numpy as np
from check_delay_floors import _SCALAR_LOADS, _registers, decode_image
from transfer_calls import NOP, _BRANCH, _JAL, _JALR, _jumps, _need, aimed, call, call_sites, distance, run_sites

# The words that a run has to save. Half of it makes 72 real images 3 % smaller, with 75 % more calls.
LEAST = 16
_FACTOR = 0x9E3779B97F4A7C15


def _scalars(design, image):
    """Decode IMAGE, and return its words, the scalar registers that each uses, and those that none uses."""
    rows = {row["id"]: row for row in design.isa["instructions"]}
    decoded = decode_image(design, image)
    used = [{index for access in ("read", "write") for file, index in _registers(rows[name], row, access)
             if file == "scalar_register"} for name, row in decoded]
    return decoded, used, sorted(set(range(1, 32)).difference(*used))


class _Runs:
    """The words of an image, which of them state a DRAM address, and where a run may start or end."""

    def __init__(self, design, image, base):
        self.words = [word for word, in struct.iter_unpack("<I", image)]
        decoded, used, self.free = _scalars(design, image)
        self.transfers, inside = call_sites(self.words)
        self.end = min(inside, default=len(self.words))  # Behind it stand the routines of the transfers.
        self.targets = _jumps(self.words[:self.end])
        jumps = {pc: to for pc, to in self.targets.items() if pc not in self.transfers}
        self.high = {pc for pc, (name, row) in enumerate(decoded) if name == "LUI" and row["upper_immediate"] << 12 >= base}
        self.low = {}  # The ADDI that completes the address of a LUI, if each path has both and nothing reads between.
        stops = {*jumps, *self.transfers, *jumps.values()}
        shut = np.zeros(self.end + 1, bool)
        for pc, (name, row) in enumerate(decoded[:self.end]):
            if pc in self.high and pc - 1 not in jumps:
                user = next((at for at in range(pc + 1, self.end) if row["rd"] in used[at] or at in stops), self.end)
                if (user < self.end and user not in stops and decoded[user][0] == "ADDI"
                        and row["rd"] == decoded[user][1]["rs1"] == decoded[user][1]["rd"]):
                    self.low[pc] = user
                    shut[pc + 1:user + 1] = True
            if pc in jumps:
                to = jumps[pc]
                shut[min(pc, to) + 1:max(pc + 1, to) + 1] = True
            if pc in self.transfers:
                shut[pc + 1] = True
            if name in _SCALAR_LOADS:  # It writes its register in the third cycle, and a call writes others before its run.
                shut[pc + 1:pc + 5] = True
        self.shut = shut
        self.highs = np.cumsum([0, *(pc in self.high for pc in range(self.end))])  # The addresses before each word.
        completes = set(self.low.values())
        key = [1 << 40 | word & 0xFFF if pc in self.high else 1 << 41 | word & 0xFFFFF if pc in completes
               else 1 << 42 | self.transfers[pc] if pc in self.transfers else word for pc, word in enumerate(self.words[:self.end])]
        # An unpaired LUI and ADDI can still form one address across a jump or a transfer call. Give each such word
        # its own key, since the linker may have to change either half independently at each call.
        upper = {pc: decoded[pc][1]["rd"] for pc in self.high - self.low.keys()}
        lower = {pc: row["rd"] for pc, (name, row) in enumerate(decoded[:self.end])
                 if name == "ADDI" and row["rd"] == row["rs1"] and pc not in completes}
        split = set(upper.values()) & set(lower.values())
        for pc, rd in (upper | lower).items():
            if rd in split:
                key[pc] = 1 << 43 | pc
        # The mark of a run follows from these sums. Runs with one mark are compared word for word.
        sums, powers = [0], [1]
        for word in key:
            sums.append((sums[-1] * _FACTOR + word) % (1 << 64))
            powers.append(powers[-1] * _FACTOR % (1 << 64))
        self.key, self.marks = np.array(key), (np.array(sums, np.uint64), np.array(powers, np.uint64))

    def addresses(self, starts, length):
        """The offsets of the LUI and the ADDI of each address that differs between the runs."""
        first = starts[0]
        ports = [(pc - first, *([self.low[pc] - first] if pc in self.low else [])) for pc in range(first, first + length)
                 if pc in self.high]
        return [port for port in ports if len({tuple(self.words[start + at] for at in port) for start in starts}) > 1]

    def best(self, length, taken):
        """The words that the best run of LENGTH words saves beside those TAKEN, and where it stands."""
        starts = np.arange(self.end - length + 1)
        ends = starts + length
        starts = starts[~self.shut[starts] & ~self.shut[ends] & (taken[starts] == taken[ends])
                        & (self.highs[ends] - self.highs[starts] < len(self.free))]
        sums, powers = self.marks
        mark = sums[starts + length] - sums[starts] * powers[length]
        order = np.argsort(mark, kind="stable")
        starts, mark, found = starts[order], mark[order], (0, length, ())
        edges = np.flatnonzero(np.concatenate(([True], mark[1:] != mark[:-1], [True])))
        for n in np.flatnonzero(np.diff(edges) > 1):  # Most marks come once.
            group = starts[edges[n]:edges[n + 1]]
            if (len(group) - 1) * length <= found[0]:
                continue
            kept, model = [], self.key[group[0]:group[0] + length]
            for start in map(int, group):
                if (not kept or start >= kept[-1] + length) and (self.key[start:start + length] == model).all():
                    kept.append(start)
            each = length - sum(map(len, self.addresses(kept, length))) - 2
            found = max(found, (len(kept) * each - length - 2, length, tuple(kept)))
        return found

    def chosen(self):
        """The runs that save words, as (words, places, addresses). The one that saves the most comes first."""
        taken, runs, bound = np.zeros(self.end + 1, int), [], dict.fromkeys(range(LEAST // 2, self.end // 2 + 1), self.end)
        while True:
            top = (LEAST - 1, 0, ())
            # A length is tried again only if it saved more than the best one so far. It can save more later, when fewer
            # addresses differ between the places that are left, but in three large programs that is at most 0.1 % of the words.
            for length in sorted(bound, key=bound.get, reverse=True):
                if bound[length] <= top[0]:
                    break
                bound[length], *_ = one = self.best(length, taken)
                top = max(top, one)
            _, length, starts = top
            if not starts:
                return runs
            runs.append((length, starts, self.addresses(starts, length)))
            for start in starts:
                taken[start + 1:] += np.minimum(np.arange(1, self.end - start + 1), length)


def call_runs(design, image, base):
    """Return IMAGE with its repeated runs called, a record of the runs, and the new place of each word. The place of a word in
    a run is the one in its copy. A LUI of BASE or more states a DRAM address."""
    program = _Runs(design, image, base)
    runs = program.chosen() if len(program.free) > 1 else []
    if not runs:
        return image, [], range(len(program.words))
    words, end, (link, *names) = program.words, program.end, program.free
    at_run = {start: (length, ports) for length, starts, ports in runs for start in starts}
    code, places, sites, pc = [], {}, {}, 0
    while pc < end:
        if pc not in at_run:
            places[pc] = len(code)
            code.append(words[pc])
            pc += 1
            continue
        length, ports = at_run[pc]
        for name, (high, *low) in zip(names, ports):
            code.append(words[pc + high] & ~0xF80 | name << 7)
            code += [words[pc + at] & ~0xF8F80 | name << 7 | name << 15 for at in low]
        sites[pc] = len(code)
        code += [0, NOP]
        pc += length
    record = []
    for length, starts, ports in runs:
        copies = {high: NOP | words[starts[0] + high] & 0xF80 | name << 15 for name, (high, *_) in zip(names, ports)}
        copies |= {at: NOP for _, *low in ports for at in low}
        record.append(dict(word=len(code), words=length, calls=len(starts), addresses=len(ports)))
        for start in starts:
            code[sites[start]] = call(link, len(code) - sites[start])
            places.update((start + k, len(code) + k) for k in range(length))
        code.extend(copies.get(k, words[starts[0] + k]) for k in range(length))
        code += [_JALR | link << 15 | 1 << 20, NOP]
    places.update((pc, pc + len(code) - end) for pc in range(end, len(words)))
    code += words[end:]
    # A jump inside a run keeps its distance. Calls at the same offset all go to the same routine.
    for pc, to in program.targets.items():
        code[places[pc]] = aimed(words[pc], places[to] - places[pc])
    return struct.pack(f"<{len(code)}I", *code), record, [places[pc] for pc in range(len(words))]


def check_runs(design, before, after):
    """Refuse AFTER unless it is BEFORE word for word once each call of a run is taken back.

    A call may write only registers that BEFORE does not use. So a LUI or an ADDI of such a register belongs to the next call,
    an ADDI in a run that copies one stands for the LUI of an address, and a later NOP for its ADDI.
    """
    old, new = ([word for word, in struct.iter_unpack("<I", image)] for image in (before, after))
    (_, used, free), (calls, held) = _scalars(design, before), run_sites(new)
    places, jumps, closed = {}, [], set()  # No jump may go to a word that is CLOSED.
    stated, waits = {}, {}  # {register: the LUI and the ADDI of the next call}, {register: the ADDI that a run still owes}

    def same(pc, word, site=None):
        at = places[site, pc] = len(places)
        if jump := word & 0x7F in (_JAL, _BRANCH):
            jumps.append((pc, site, at))
        _need(at < len(old) and (aimed(word, 0) == aimed(old[at], 0) if jump else word == old[at]), pc, "another word than the program had")

    for pc, word in enumerate(new):
        rd = word >> 7 & 31
        if pc in held or pc - 1 in calls:
            continue
        if pc in calls:
            _need(rd in free and rd not in stated, pc, "a call links by a register that is in use")
            for pc_in in [at for at, first in held.items() if first == calls[pc]][:-2]:
                word, at = new[pc_in], len(places)
                rd, name = word >> 7 & 31, word >> 15 & 31
                if waits:
                    closed.add(at)
                    if word == NOP and at < len(old) and old[at] == waits.get(old[at] >> 7 & 31):
                        word = waits.pop(old[at] >> 7 & 31)
                    else:
                        _need(at < len(old) and not waits.keys() & used[at] and word & 0x7F not in (_JAL, _BRANCH), pc_in,
                              "a run may use an address before its ADDI")
                if word & 0xFFF0707F == NOP and name in free:
                    _need(name in stated, pc_in, "a run copies an address that its call does not state")
                    high, low = stated[name]
                    word = high & ~0xF80 | rd << 7
                    if low:
                        _need(new[pc_in - 1] & 0x7F not in (_JAL, _BRANCH), pc_in, "a path may skip the ADDI of an address")
                        waits[rd] = low & ~0xF8F80 | rd << 7 | rd << 15
                same(pc_in, word, pc)
            _need(not waits, pc, "a run leaves out the ADDI of an address")
            stated.clear()
        elif rd in free and word & 0x7F == 0x37 and not (pc and new[pc - 1] & 0x7F in (_JAL, _BRANCH)):
            stated[rd] = word, None
        elif rd in stated and word & 0xFF07F == NOP | rd << 15 and not stated[rd][1]:
            stated[rd] = stated[rd][0], word
        else:
            _need(not stated, pc, "an address that no call takes")
            same(pc, word)
    _need(len(places) == len(old) and not stated, len(new), "the program had more words")
    for pc, site, at in jumps:
        target = pc + distance(new[pc])
        to = places.get((site, target), places.get((None, target)))
        _need(to == at + distance(old[at]) and to not in closed, pc, "a jump to another word than the program had")
