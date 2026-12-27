"""Keep one copy of each run of words that an image repeats, and call it.

Two runs are equal when only DRAM addresses differ. A call states the addresses that differ in registers that the image does
not use, and the run copies each with an ADDI in place of its LUI. So the words of a run issue in the cycles that they had,
and `written_out` shows every check the program from before with the calls between its words. A call takes a cycle for each
address, two for the JAL and its slot, and two for the return. That is less than loading the words that it saves, since the
host writes a word of the program in some twelve cycles.
"""
from __future__ import annotations

import struct

import numpy as np
from check_delay_floors import _SCALAR_LOADS, _registers, decode_image
from transfer_calls import NOP, _JALR, aimed, call, call_sites, distance

LEAST = 16  # The words that a run has to save.
_FACTOR = 0x9E3779B97F4A7C15


class _Runs:
    """The words of an image, which of them state a DRAM address, and where a run may start or end."""

    def __init__(self, design, image, base):
        rows = {row["id"]: row for row in design.isa["instructions"]}
        self.words = [word for word, in struct.iter_unpack("<I", image)]
        decoded = decode_image(design, image)
        used = [{index for access in ("read", "write") for file, index in _registers(rows[name], row, access)
                 if file == "scalar_register"} for name, row in decoded]
        self.free = [r for r in range(1, 32) if r not in set().union(*used)]
        self.transfers, inside = call_sites(self.words)
        self.end = min(inside, default=len(self.words))  # Behind it stand the routines of the transfers.
        self.jumps = {pc: pc + distance(word) for pc, word in enumerate(self.words[:self.end])
                      if word & 0x7F in (0x6F, 0x63) and pc not in self.transfers}
        self.high = {pc for pc, (name, row) in enumerate(decoded) if name == "LUI" and row["upper_immediate"] << 12 >= base}
        self.low = {}  # The ADDI that completes the address of a LUI.
        shut = np.zeros(self.end + 1, bool)
        for pc, (name, row) in enumerate(decoded[:self.end]):
            if pc in self.high:
                user = next((at for at in range(pc + 1, self.end) if row["rd"] in used[at] or at in self.jumps), self.end)
                if user < self.end and decoded[user][0] == "ADDI" and row["rd"] == decoded[user][1]["rs1"] == decoded[user][1]["rd"]:
                    self.low[pc] = user
                    shut[pc + 1:user + 1] = True
            if pc in self.jumps:
                to = self.jumps[pc]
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
        for group in np.split(starts, np.flatnonzero(mark[1:] != mark[:-1]) + 1):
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
            # What a length saves only falls when a run takes words, so its old number is a bound.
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
    at_run = {start: n for n, (_, starts, _) in enumerate(runs) for start in starts}
    code, places, sites, transfers, pc = [], {}, [], [], 0

    def put(pc):
        places[pc] = len(code)
        if pc in program.transfers:
            transfers.append(pc)
        code.append(words[pc])

    while pc < end:
        if pc not in at_run:
            put(pc)
            pc += 1
            continue
        length, _, ports = runs[at_run[pc]]
        entry = len(code)
        for name, (high, *low) in zip(names, ports):
            code.append(words[pc + high] & ~0xF80 | name << 7)
            code += [words[pc + at] & ~0xF8F80 | name << 7 | name << 15 for at in low]
        sites.append((len(code), at_run[pc], pc, entry))
        code += [0, NOP]
        pc += length
    record = []
    for length, starts, ports in runs:
        copies = {high: NOP | words[starts[0] + high] & 0xF80 | name << 15 for name, (high, *_) in zip(names, ports)}
        copies |= {at: NOP for _, *low in ports for at in low}
        record.append(dict(word=len(code), words=length, calls=len(starts), addresses=len(ports)))
        for at in range(length):
            put(starts[0] + at)
            code[-1] = copies.get(at, code[-1])
        code += [_JALR | link << 15 | 1 << 20, NOP]
    places.update((pc, pc + len(code) - end) for pc in range(end, len(words)))
    code += words[end:]
    for pc in transfers:
        code[places[pc]] = aimed(words[pc], places[program.transfers[pc]] - places[pc])
    entries = {}
    for at, n, start, entry in sites:
        length, starts, _ = runs[n]
        code[at] = call(link, record[n]["word"] - at)
        places.update((start + k, record[n]["word"] + k) for k in range(length))
        entries[start] = entry
    for pc, to in program.jumps.items():
        if places[pc] < record[0]["word"]:
            code[places[pc]] = aimed(words[pc], entries.get(to, places[to]) - places[pc])
    return struct.pack(f"<{len(code)}I", *code), record, [places[pc] for pc in range(len(words))]
