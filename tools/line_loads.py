"""Load a run of tiles line by line, and check the words that do it.

The hub takes one access of a 64-byte DRAM line at a time and works on four lines. The DMA engine sends the two halves of
a line one after the other, so a command longer than half a line waits for itself. A loop of commands of half a line, each
on another line, keeps four lines under way. The compiler writes one command for each tile and all of its checks know that
form. This step replaces such a run in the final words, and `check` compares the two forms. It shares the decoder with the
code that writes the loop, and neither its choice of registers nor its liveness. The model moves the data when a load issues,
so a run on it does not show a missing wait. Only `check` and check_dma_ring.py do.
"""
from __future__ import annotations

import struct

from check_delay_floors import _HALTS, _SCALAR_LOADS, _registers, _signed12, branch_targets, decode_image

# The design has no field for the line of the DRAM or for the lines that the hub works on at once.
TILE, LINE, HALF, CHANNELS = 1024, 64, 32, 4
QUIET = 35  # Cycles after which a scalar load has written its register and a vector access has left its bank of VMEM.
STEPS = 1 << 20  # A run has at most a few thousand commands.
_LOAD, _WAIT = "DMA_LOAD_ANY", "DMA_WAIT_ANY"


class _Program:
    """The decoded words of an image, and what holds before and after each of them."""

    def __init__(self, design, image):
        self.modes = design.isa["instructions"]
        self.rows = {row["id"]: row for row in self.modes}
        self.code = [word for word, in struct.iter_unpack("<I", image)]
        self.words = decode_image(design, image)
        self.targets = branch_targets(self.words, image)

    def scalars(self, pc, access):
        name, operands = self.words[pc]
        return {index for file, index in _registers(self.rows[name], operands, access) if file == "scalar_register"}

    def after(self, pc):
        """The words that can follow a word. A redirect goes on from its delay slot."""
        if self.words[pc][0] in _HALTS:
            return []
        if pc - 1 in self.targets:
            return [self.targets[pc - 1]] + [pc + 1] * (self.words[pc - 1][0] != "JAL")
        return [pc + 1]

    def fixed(self):
        """The words whose result depends on their own place, so that they may not move."""
        return [pc for pc, (name, row) in enumerate(self.words) if name in ("AUIPC", "JALR") or name == "JAL" and row["rd"]]

    def live(self):
        """The scalar registers that some path from a word reads before it writes them."""
        live, changed = [set() for _ in range(len(self.words) + 1)], True
        while changed:
            changed = False
            for pc in reversed(range(len(self.words))):
                out = set().union(*(live[to] for to in self.after(pc)))
                before = out - self.scalars(pc, "write") | self.scalars(pc, "read")
                changed |= before != live[pc]
                live[pc] = before
        return live

    def pending(self):
        """The channels on which a transfer may be in flight before each word."""
        pending, work = [None] * (len(self.words) + 1), [(0, frozenset())]
        while work:
            pc, now = work.pop()
            if pending[pc] is not None and now <= pending[pc]:
                continue
            pending[pc] = now = now | (pending[pc] or frozenset())
            if pc == len(self.words):
                continue
            name, operands = self.words[pc]
            if name == _WAIT:
                now -= {operands["channel"]}
            elif name.startswith(("DMA_LOAD", "DMA_STORE")):
                now |= {operands["channel"]}
            work += [(to, now) for to in self.after(pc)]
        return pending

    def entered(self, start):
        """Refuse a run at START that begins in a delay slot, or soon after a load or store of the core, which may still
        write its register or use a bank of VMEM that a load of the run takes."""
        if start - 1 in self.targets:
            raise ValueError(f"word {start}: a run begins in a delay slot")
        before = {}
        for pc in range(len(self.words)):
            for to in self.after(pc):
                before.setdefault(to, set()).add(pc)
        near, work = {(start, 0)}, [(start, 0)]
        while work:
            pc, passed = work.pop()
            for word in before.get(pc, ()):
                name, operands = self.words[word]
                cycles = passed + (operands["cycles"] + 1 if name == "DELAY" else 1)
                if cycles < QUIET and name in {"VLOAD", "VSTORE", *_SCALAR_LOADS}:
                    raise ValueError(f"word {start}: a {name} shortly before a run")
                if cycles < QUIET and (word, cycles) not in near:
                    near.add((word, cycles))
                    work.append((word, cycles))

    def reads(self, start, register):
        """Whether some path from START reads a register before it writes it."""
        seen, work = set(), [start]
        while work:
            pc = work.pop()
            if pc in seen or pc >= len(self.words):
                continue
            seen.add(pc)
            if register in self.scalars(pc, "read"):
                return True
            if register not in self.scalars(pc, "write"):
                work += self.after(pc)
        return False

    def run(self, start, end):
        """Run the words from START to END, and return their loads, the registers, and the most loads in flight.

        A value is a base and an offset. The base is None for a number, and names what is not known here otherwise. A load
        is its DRAM base, DRAM byte, VMEM byte, and size.
        """
        registers, loaded, flying, most, pc, later = {0: (None, 0)}, [], set(), 0, start, None

        def value(register):
            return registers.get(register, (("x", register), 0))

        def number(register):
            base, offset = value(register)
            if base is not None:
                raise ValueError(f"word {pc}: x{register} is not known")
            return offset

        for _ in range(STEPS):
            if pc == end:
                if later is not None:
                    raise ValueError(f"word {pc}: a jump whose delay slot is outside the run")
                if flying:
                    raise ValueError(f"word {pc}: a load on channel {min(flying)} is still in flight")
                return loaded, value, most
            if not start <= pc < end:
                raise ValueError(f"word {pc} is outside the run")
            (name, row), target, result = self.words[pc], None, None
            if name == "LUI":
                result = None, row["upper_immediate"] << 12
            elif name == "ADDI":
                base, offset = value(row["rs1"])
                result = base, offset + _signed12(row["immediate"]) & 0xFFFFFFFF
            elif name == "ADD":
                (a, first), (b, second) = value(row["rs1"]), value(row["rs2"])
                base = a if b is None else b if a is None else ("+", *sorted((a, b), key=repr))
                result = base, first + second & 0xFFFFFFFF
            elif name == "BNE":
                target = self.targets[pc] if number(row["rs1"]) != number(row["rs2"]) else pc + 2
            elif name == _WAIT:
                flying.discard(row["channel"])
            elif name == _LOAD:
                if row["channel"] in flying:
                    raise ValueError(f"word {pc}: channel {row['channel']} is used again before its wait")
                flying.add(row["channel"])
                most = max(most, len(flying))
                base, dram = value(row["host_address_register"])
                vmem, size = 4 * number(row["local_address_register"]), number(row["size_register"])
                loaded.append((base, dram, vmem, size))
            else:
                raise ValueError(f"word {pc}: {name} in a run of loads")
            if result and row["rd"]:
                registers[row["rd"]] = result
            pc, later = (pc + 1, target) if later is None else (later, target)
        raise ValueError(f"word {start}: a run of more than {STEPS} words")


def _pieces(loaded, size):
    """Return (DRAM base, DRAM byte, VMEM byte) of each 32 bytes, if every load has SIZE bytes and is aligned to them."""
    for base, dram, vmem, count in loaded:
        if count != size or dram % size or vmem % size or dram + size > 1 << 32:
            raise ValueError(f"a load of {count} bytes at DRAM byte {dram:#x} to VMEM byte {vmem:#x}, and not of {size}")
    return [(base, dram + at, vmem + at) for base, dram, vmem, _ in loaded for at in range(0, size, HALF)]


def _slice(program, start, end, wanted):
    """Return the scalar words from START to END that set the WANTED registers."""
    kept, wanted = [], set(wanted)
    for pc in reversed(range(start, end)):
        if program.words[pc][0] not in (_LOAD, _WAIT) and (written := program.scalars(pc, "write")) & wanted:
            wanted = wanted - written | program.scalars(pc, "read")
            kept.insert(0, pc)
    return kept, wanted


def _loop(program, start, end, live):
    """Return the words that load a run of tiles line by line, or None if the run has another form."""
    try:
        program.entered(start)
        loaded = _pieces(program.run(start, end)[0], TILE)
    except ValueError:
        return None
    (base, dram, vmem), size = loaded[0], len(loaded) * HALF
    if loaded != [(base, dram + at, vmem + at) for at in range(0, size, HALF)]:
        return None
    first = next(pc for pc in range(start, end) if program.words[pc][0] == _LOAD)
    source = program.words[first][1]["host_address_register"]
    setup, _ = _slice(program, start, first, {source})
    kept, inputs = _slice(program, start, end, live)
    # The loop needs six registers that nothing behind the run reads.
    used = {0, source} | live | inputs | {r for pc in (*setup, *kept) for access in ("read", "write")
                                          for r in program.scalars(pc, access)}
    free = [r for r in range(1, 32) if r not in used]
    if len(free) < 6:
        return None
    length, words = free[0], [program.code[pc] for pc in setup]
    drams, vmems, stop = free[1:3], free[3:5], free[5]

    def emit(name, **operands):
        words.append(_encode(program.modes, name, operands))

    def add(rd, rs1, immediate):
        emit("ADDI", rd=rd, rs1=rs1, immediate=immediate & 0xFFF)

    def number(rd, value):
        if upper := value + 0x800 >> 12:
            emit("LUI", rd=rd, upper_immediate=upper)
        if value & 0xFFF or not upper:
            add(rd, rd if upper else 0, value)

    add(length, 0, HALF)
    for half, register in enumerate(drams):
        add(register, source, half * HALF)
    number(vmems[0], vmem // 4)
    add(vmems[1], vmems[0], HALF // 4)
    number(stop, (vmem + size) // 4)
    for half, (host, local) in enumerate(zip(drams, vmems)):
        if half:
            add(stop, stop, HALF // 4)
        top = len(words)
        for channel in range(CHANNELS):
            if channel:
                add(host, host, LINE)
            emit(_WAIT, channel=channel)
            emit(_LOAD, channel=channel, local_address_register=local, host_address_register=host, size_register=length)
            add(local, local, LINE // 4)
        emit("BNE", rs1=local, rs2=stop, **_distance("BNE", top - len(words)))
        add(host, host, LINE)  # in the delay slot
    for channel in range(CHANNELS):
        emit(_WAIT, channel=channel)
    return words + [program.code[pc] for pc in kept]


def _encode(modes, name, operands):
    from merlin.contracts import isa

    return isa.encode(modes, name, operands)


def _distance(name, words):
    """The fields of a redirect over a distance in words, which counts two units a word."""
    if name == "JAL":
        return {"immediate_10_1": words & 0x3FF, "immediate_11": words >> 10 & 1, "immediate_19_12": words >> 11 & 0xFF,
                "immediate_20": words >> 19 & 1}
    if not -(1 << 11) <= words < 1 << 11:
        raise ValueError(f"a branch over {words} words")
    return {"immediate_4_1": words & 0xF, "immediate_10_5": words >> 4 & 0x3F, "immediate_11": words >> 10 & 1,
            "immediate_12": words >> 11 & 1}


def split(design, image, tagged):
    """Load the run of tiles whose words are TAGGED line by line. Return the new image and [(start, end, new words)].

    The image stays as it is, with an empty list, if the run has another form or the loop takes no fewer words.
    """
    program = _Program(design, image)
    if not tagged or program.fixed():
        return image, []
    start, end = min(tagged), max(tagged) + 1
    live, pending = program.live(), program.pending()
    entered = any(start < target < end for pc, target in program.targets.items() if not start <= pc < end)
    words = None if entered or pending[start] or pending[end] else _loop(program, start, end, live[end])
    if not words or len(words) >= end - start:
        return image, []
    runs = [(start, end, len(words))]
    moved = _moved(runs)
    code = program.code[:start] + words + program.code[end:]
    for pc, target in program.targets.items():
        if not start <= pc < end:
            name, operands = program.words[pc]
            code[moved(pc)] = _encode(program.modes, name, operands | _distance(name, moved(target) - moved(pc)))
    result = struct.pack(f"<{len(code)}I", *code)
    check(design, image, result, runs)
    return result, runs


def _moved(replaced):
    """Return the function that maps a word outside the runs to its new place."""
    shifts = [(end, end - start - words) for start, end, words in replaced]
    return lambda pc: pc - sum(shift for end, shift in shifts if pc >= end)


def check(design, before, after, runs):
    """Refuse AFTER unless it does what BEFORE does. RUNS holds (start, end, new words) for each run of BEFORE.

    Each run moves the same 32-byte pieces to the same places, each once, by whole tiles before and by half lines after.
    No transfer is in flight at its ends and at most four are in between. A register with another value behind the run is
    written on every path before it is read. All other words are the same.
    """
    old, new, moved = _Program(design, before), _Program(design, after), _moved(runs)
    if fixed := old.fixed() or new.fixed():
        raise ValueError(f"word {fixed[0]} depends on its own place")
    pending, outside, last = new.pending(), [], 0
    for start, end, size in runs:
        if start < last:
            raise ValueError(f"word {start}: two runs overlap")
        outside += range(last, start)
        last, at = end, moved(start)
        if any(start < target < end for pc, target in old.targets.items() if not start <= pc < end):
            raise ValueError(f"word {start}: a jump into a run")
        if any(at < target < at + size for pc, target in new.targets.items() if not at <= pc < at + size):
            raise ValueError(f"word {at}: a jump into the loop of a run")
        old.entered(start)
        new.entered(at)
        if pending[at]:
            raise ValueError(f"word {at}: a transfer is in flight before the loop of a run")
        (wanted, was, _), (loaded, now, most) = old.run(start, end), new.run(at, at + size)
        wanted, loaded = _pieces(wanted, TILE), _pieces(loaded, HALF)
        if set(loaded) != set(wanted) or any(len({vmem for _, _, vmem in run}) != len(run) for run in (loaded, wanted)):
            raise ValueError(f"word {at}: the loop does not load each piece of its run once")
        if most > CHANNELS:
            raise ValueError(f"word {at}: {most} loads in flight")
        if wrong := [r for r in range(1, 32) if was(r) != now(r) and new.reads(at + size, r)]:
            raise ValueError(f"word {at}: x{wrong[0]} is read behind the loop and has another value")
    outside += range(last, len(old.code))
    if len(new.code) != moved(len(old.code)):
        raise ValueError("the image has words that are in no run")
    for pc in outside:
        at = moved(pc)
        if pc in old.targets:
            same = new.targets.get(at) == moved(old.targets[pc]) and old.words[pc][0] == new.words[at][0] and all(
                value == new.words[at][1][field] for field, value in old.words[pc][1].items() if "immediate" not in field)
        else:
            same = old.code[pc] == new.code[at]
        if not same:
            raise ValueError(f"word {at} differs outside the runs")
