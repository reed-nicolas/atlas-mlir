"""Move blocks between DRAM and VMEM line by line, and check the words that do it.

The hub takes one access of a 64-byte DRAM line at a time and works on four lines. The DMA engine sends the two halves of
a line one after the other, so a command longer than half a line waits for itself. A loop of commands of half a line, each
on another line, keeps four lines under way. The compiler writes one command for each tile and all of its checks know that
form. This step replaces such a run in the final words, and `check` compares the two forms. It shares the decoder with the
code that writes the loop, and neither its choice of registers nor `live`. The model moves the data when a load issues,
so a run on it does not show a missing wait. Only `check` and check_dma_ring.py do.

In straight code nothing is a run. There `call_blocks` replaces a command of 1 KiB or more by a call of a routine that moves
the block in the same order. The word right before the command, a scalar word or its DELAY, moves into the delay slot of the
call, and the wait of the command goes, since the routine waits for its own. `check_calls` compares both forms. Its
liveness is its own (`reads`), and it finds the moves of a call by running the words. The order of the words (`after`), the
transfers in flight (`flying`), the scalar loads (`_near_loads`), and the size of a block (`_number`) come from functions
that the step uses too. A fault in one of those is found by its tests, and not by this check.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import struct

from check_delay_floors import _HALTS, _SCALAR_LOADS, _registers, _signed12, branch_targets, check_floors, decode_image
from transfer_calls import NOP, TooFar, written_out

# The design has no field for the line of the DRAM or for the lines that the hub works on at once.
TILE, LINE, HALF, CHANNELS = 1024, 64, 32, 4
QUIET = 16  # Words after which the result of a scalar load has arrived.
STEPS = 1 << 20  # A run has at most a few thousand commands.
_LOAD, _STORE, _WAIT = "DMA_LOAD_ANY", "DMA_STORE_ANY", "DMA_WAIT_ANY"
_PLAIN = "LUI", "ADDI", "ADD"
_LOOSE = *_PLAIN, _WAIT, "DELAY"  # These occupy no unit, so only their cycles count for the words around them.
_LONGEST = 4095  # The most cycles of a DELAY.
GROUP = LINE * CHANNELS  # The bytes whose half lines one pass of a routine's loop moves.
_MOVES = _LOAD, _STORE


class _Program:
    """The decoded words of an image, and what holds before and after each of them."""

    def __init__(self, design, image):
        self.modes = design.isa["instructions"]
        self.rows = {row["id"]: row for row in self.modes}
        self.code = [word for word, in struct.iter_unpack("<I", image)]
        self.words = decode_image(design, image)
        self.targets = branch_targets(self.words, image)
        self.seen, self.numbers = {}, {}
        self.before = defaultdict(set)  # The words that may come right before each word.
        for pc in range(len(self.words)):
            for to in self.after(pc):
                self.before[to].add(pc)

    def scalars(self, pc, access):
        if (pc, access) not in self.seen:
            name, operands = self.words[pc]
            self.seen[pc, access] = {index for file, index in _registers(self.rows[name], operands, access)
                                     if file == "scalar_register"}
        return self.seen[pc, access]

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

    def flying(self, done=(), single=True):
        """The transfers that may be in flight before each word, as (channel, word of the command).

        Nothing is in flight behind the commands in DONE. A wait ends the transfer on its channel. SINGLE lets it end only
        one: behind a second one that began before the wait of the first, the channel stays in flight, as (channel, None).
        """
        flying, work = [None] * (len(self.words) + 1), [(0, frozenset())]
        while work:
            pc, now = work.pop()
            if flying[pc] is not None and now <= flying[pc]:
                continue
            flying[pc] = now = now | (flying[pc] or frozenset())
            if pc == len(self.words):
                continue
            name, operands = self.words[pc]
            if name == _WAIT:
                now = frozenset(row for row in now if row[0] != operands["channel"] or row[1] is None)
            elif pc in done:
                now = frozenset()
            elif name.startswith(("DMA_LOAD", "DMA_STORE")):
                channel = operands["channel"]
                now |= {(channel, None if single and any(row[0] == channel for row in now) else pc)}
            work += [(to, now) for to in self.after(pc)]
        return flying

    def pending(self, done=()):
        """The channels on which a transfer may be in flight before each word. Nothing is in flight behind those in DONE."""
        return [now if now is None else {channel for channel, _ in now} for now in self.flying(done, single=False)]

    def entered(self, start):
        """Refuse a run at START that begins in a delay slot, or soon after a scalar load, which may still write."""
        if start - 1 in self.targets:
            raise ValueError(f"word {start}: a run begins in a delay slot")
        if start in _near_loads(self):
            raise ValueError(f"word {start}: a scalar load shortly before a run")

    def reads(self, starts, register):
        """Whether some path from one of the words STARTS reads a register before it writes it."""
        seen, work = set(), list(starts)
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

    def run(self, start, end, known=(), waited=True):
        """Run the words from START to END, and return their transfers, the registers, and the most of them in flight.

        A value is a base and an offset. The base is None for a number, and names what is not known here otherwise. KNOWN
        has the numbers that some registers hold at START. A transfer is its command, DRAM base, DRAM byte, VMEM base, VMEM
        byte, and size. WAITED refuses one that is still in flight at END.
        """
        registers, moves, flying, most, pc, later = {0: (None, 0)}, [], set(), 0, start, None
        registers.update((register, (None, value)) for register, value in dict(known).items())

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
                if flying and waited:
                    raise ValueError(f"word {pc}: a transfer on channel {min(flying)} is still in flight")
                return moves, value, most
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
            elif name in _MOVES:
                if row["channel"] in flying:
                    raise ValueError(f"word {pc}: channel {row['channel']} is used again before its wait")
                flying.add(row["channel"])
                most = max(most, len(flying))
                (base, dram), (place, vmem) = value(row["host_address_register"]), value(row["local_address_register"])
                moves.append((name, base, dram, place, 4 * vmem, number(row["size_register"])))
            elif name != "DELAY":
                raise ValueError(f"word {pc}: {name} in a run of transfers")
            if result and row["rd"]:
                registers[row["rd"]] = result
            pc, later = (pc + 1, target) if later is None else (later, target)
        raise ValueError(f"word {start}: a run of more than {STEPS} words")


def _pieces(moves, size):
    """Return (DRAM base, DRAM byte, VMEM byte) of each 32 bytes, if every load has SIZE bytes and is aligned to them."""
    for name, base, dram, place, vmem, count in moves:
        if name != _LOAD or place is not None:
            raise ValueError(f"{name} in a run of loads, or one to a VMEM byte that is not known")
        if count != size or dram % size or vmem % size or dram + size > 1 << 32:
            raise ValueError(f"a load of {count} bytes at DRAM byte {dram:#x} to VMEM byte {vmem:#x}, and not of {size}")
    return [(base, dram + at, vmem + at) for _, base, dram, _, vmem, _ in moves for at in range(0, size, HALF)]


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
    length, code = free[0], _Words(program.modes, [program.code[pc] for pc in setup])
    drams, vmems, stop, add = free[1:3], free[3:5], free[5], code.add

    def number(rd, value):
        if upper := value + 0x800 >> 12:
            code.emit("LUI", rd=rd, upper_immediate=upper)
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
        top = len(code.words)
        code.lines(_LOAD, host, local, length)
        code.again(local, stop, top)
        add(host, host, LINE)  # in the delay slot
    code.drain()
    return code.words + [program.code[pc] for pc in kept]


class _Words:
    """Words that are written one after the other."""

    def __init__(self, modes, words=()):
        self.modes, self.words = modes, list(words)

    def emit(self, name, **operands):
        self.words.append(_encode(self.modes, name, operands))

    def add(self, rd, rs1, immediate):
        self.emit("ADDI", rd=rd, rs1=rs1, immediate=immediate & 0xFFF)

    def lines(self, name, host, local, size):
        """Commands of half a line on CHANNELS lines, each behind the wait for the one before on its channel."""
        for channel in range(CHANNELS):
            if channel:
                self.add(host, host, LINE)
            self.emit(_WAIT, channel=channel)
            self.emit(name, channel=channel, local_address_register=local, host_address_register=host, size_register=size)
            self.add(local, local, LINE // 4)

    def again(self, rs1, rs2, top):
        """A branch back to the word TOP while two registers differ."""
        self.emit("BNE", rs1=rs1, rs2=rs2, **_distance("BNE", top - len(self.words)))

    def drain(self):
        for channel in range(CHANNELS):
            self.emit(_WAIT, channel=channel)


def _encode(modes, name, operands):
    from merlin.contracts import isa

    return isa.encode(modes, name, operands)


def _distance(name, words):
    """The fields of a redirect over a distance in words, which counts two units a word."""
    if name == "JAL":
        return {"immediate_10_1": words & 0x3FF, "immediate_11": words >> 10 & 1, "immediate_19_12": words >> 11 & 0xFF,
                "immediate_20": words >> 19 & 1}
    if not -(1 << 11) <= words < 1 << 11:
        raise TooFar(f"a branch over {words} words")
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
        if wrong := [r for r in range(1, 32) if was(r) != now(r) and new.reads([at + size], r)]:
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


def _cycles(words):
    """The cycles that the words take if nothing holds them up."""
    return sum(operands["cycles"] + 1 if name == "DELAY" else 1 for name, operands in words)


def _near_loads(program, passed=()):
    """The words that a scalar load may still write a register at. The words named in PASSED may go, and count as none."""
    near = set()
    for start, (name, _) in enumerate(program.words):
        if name in _SCALAR_LOADS:
            most, work = {}, [(start, QUIET)]
            while work:
                pc, left = work.pop()
                for to in program.after(pc):
                    if to < len(program.words) and most.get(to, -1) < left:
                        most[to] = left
                        work.append((to, left - (program.words[to][0] not in passed)))
            near |= {pc for pc, left in most.items() if left > 0}
    return near


def _number(program, pc, register, seen=()):
    """The number that a register holds before a word on every path, or None if that is not known."""
    if not register:
        return 0
    if (pc, register) in program.numbers:
        return program.numbers[pc, register]
    if (pc, register) in seen or len(seen) > 100:  # An address or a size takes a few words.
        return None
    found, work, passed = set(), [pc], {pc}
    while work and None not in found:
        at = work.pop()
        if not at or not program.before[at]:
            found.add(None)
        for last in program.before[at]:
            name, row = program.words[last]
            if register in program.scalars(last, "write"):
                if name == "LUI":
                    found.add(row["upper_immediate"] << 12)
                else:
                    value = _number(program, last, row["rs1"], (*seen, (pc, register))) if name == "ADDI" else None
                    found.add(None if value is None else value + _signed12(row["immediate"]) & 0xFFFFFFFF)
            elif (last, register) in program.numbers:  # From an earlier site, so that no word is passed for each of them.
                found.add(program.numbers[last, register])
            elif last not in passed:
                passed.add(last)
                work.append(last)
    value = found.pop() if len(found) == 1 else None
    if not seen:
        program.numbers[pc, register] = value
    return value


def _routine(modes, name, registers):
    """The words that move a block of a multiple of GROUP bytes in the order by lines. They change only the REGISTERS."""
    (dram, vmem, size), (link, half, host, local, left, again) = registers
    code = _Words(modes)
    add = code.add
    add(half, 0, HALF)
    add(host, dram, 0)
    add(local, vmem, 0)
    add(again, 0, 1)
    block = len(code.words)
    add(left, size, 0)
    top = len(code.words)
    code.lines(name, host, local, half)
    add(left, left, -GROUP)
    code.again(left, 0, top)
    add(host, host, LINE)  # in the delay slot
    add(host, dram, HALF)  # Then the upper half of each line.
    add(local, vmem, HALF // 4)
    code.again(again, 0, block)
    add(again, 0, 0)  # in the delay slot
    code.drain()
    code.emit("JALR", rd=0, rs1=link, immediate=1)  # The link names the delay slot of the call, which has run.
    return [*code.words, NOP]


def call_blocks(design, image, barred=frozenset()):
    """Replace commands in straight code by calls. Return the new image, its record, and the new place of each word.

    An image that keeps its form comes back with the reason in place of the record. One that `check_calls` refuses is a
    fault of this step, and raises. The commands BARRED stay.
    """
    program = _Program(design, image)
    words, live = program.words, program.live()
    none = "no command that a call can replace" + ", since a branch would not reach over its calls" * bool(barred)
    slots, targets = {pc + 1 for pc in program.targets}, set(program.targets.values())
    if program.fixed():
        return image, "a word depends on its own place", None
    if len(words) in program.after(len(words) - 1):
        return image, "the last word runs on", None
    near, sites = _near_loads(program, (_WAIT,)), {}
    for pc, (name, row) in enumerate(words):
        # The word before a command may move behind the call, which then begins at its place.
        if name in _MOVES and pc not in slots | barred and not near & {pc - 1, pc}:
            count, dram = (_number(program, pc, row[f"{field}_register"]) for field in ("size", "host_address"))
            if count and count >= TILE and count % GROUP == 0 and (dram or 0) + count <= 1 << 32:
                sites[pc] = count
    triples = Counter()
    for pc, count in sites.items():
        row = words[pc][1]
        triples[tuple(row[f"{field}_register"] for field in ("host_address", "local_address", "size"))] += count
    if not triples:
        return image, none, None
    triple = triples.most_common(1)[0][0]
    sites = {pc: count for pc, count in sites.items() if triple == tuple(
        words[pc][1][f"{field}_register"] for field in ("host_address", "local_address", "size"))}

    def moved(pc):
        """Whether the word right before a command can take the delay slot of its call."""
        name, _ = words[pc - 1]
        return (pc and (name in _PLAIN or name == "DELAY") and pc not in targets and pc - 1 not in slots)

    def size(some):
        return sum(sites[pc] for pc in some)

    # Six registers that no word behind a site reads.
    busy = {register: {pc for pc in sites if register in live[pc + 1]} for register in range(1, 32) if register not in triple}
    least = sorted(busy, key=lambda register: (size(busy[register]), register))[:9]
    chosen = min(combinations(least, 6), key=lambda some: (size(set().union(*(busy[r] for r in some))), some))
    sites = {pc: count for pc, count in sites.items() if not any(pc in busy[r] for r in chosen)}
    if not sites:
        return image, none, None
    # A transfer that stays a command may be in flight at a site. Its wait comes before the call then.
    if any(last is None for now in program.flying() for _, last in now or ()):
        return image, "a channel is used again before its wait", None
    was, flying = program.pending(), program.pending(sites)
    early = {pc: sorted(flying[pc]) for pc in sites if flying[pc]}
    # A wait right before the target of a branch stays, since another path may reach that target with its channel in flight.
    gone = {pc for pc, (name, row) in enumerate(words) if name == _WAIT and pc not in slots and pc + 1 not in targets
            and flying[pc] is not None and row["channel"] in was[pc] - flying[pc]}
    lead = {pc - 1 for pc in sites if moved(pc)}
    # The word in the slot runs behind the JAL, so it may not touch the link, even if nothing reads what it writes.
    touched = {pc: program.scalars(pc, "read") | program.scalars(pc, "write") for pc in lead}
    chosen = sorted(chosen, key=lambda register: any(register in some for some in touched.values()))
    lead = {pc for pc in lead if chosen[0] not in touched[pc]}
    # The scheduler has checked each distance between two instructions that occupy a unit, and a longer one only where a wait
    # may cause it. So the cycle of a wait that goes passes to a DELAY between the same two, or the wait stays. A call between
    # them takes longer than any instruction is at work, so there the cycle may be lost. Near a scalar load the wait stays,
    # since the load writes the registers of the scalar words at a fixed time too.
    gone -= near
    longer, rows = Counter(), []
    for pc, (name, _) in enumerate(words):
        if name in _LOOSE and pc not in slots:
            if not rows or rows[-1][-1] != pc - 1 or pc in targets:
                rows.append([])
            rows[-1].append(pc)
    for row in rows:
        if row[-1] + 1 in sites or row[0] - 1 in sites and row[0] not in targets:
            continue
        waits = gone.intersection(row)
        delay = next((pc for pc in row if words[pc][0] == "DELAY" and words[pc][1]["cycles"] + len(waits) <= _LONGEST), None)
        if delay is None:
            gone -= waits
        else:
            longer[delay] = len(waits)
    code = [_encode(program.modes, "DELAY", {"cycles": words[pc][1]["cycles"] + longer[pc]}) if longer[pc]
            else word for pc, word in enumerate(program.code)]
    try:
        result, record, places = _with_calls(program, code, sites, early, gone, lead, (triple, chosen))
        written_out([word for word, in struct.iter_unpack("<I", result)])
    except TooFar:
        # The commands stay that the longest branch goes around, with its calls written out.
        spans, routine = {}, len(_routine(program.modes, _LOAD, (triple, chosen)))
        for pc, target in program.targets.items():
            within = {at for at in sites if min(pc, target) <= at <= max(pc, target)}
            if words[pc][0] != "JAL" and within:
                spans[pc] = abs(target - pc) + routine * len(within), within
        if not spans:
            raise
        return call_blocks(design, image, barred | max(spans.values(), key=lambda span: span[0])[1])
    check_calls(design, image, result, record)
    return result, record, places


def _with_calls(program, old, sites, early, gone, lead, registers):
    """Return the image with a call for each site and without the waits that are GONE, its record, and the new place of
    each word. The words of the image are OLD, and those of LEAD move into the delay slots. EARLY has the channels that a
    call waits for first."""
    code, starts, calls, routines = [], {}, {}, {}
    for pc, word in enumerate(old):
        starts[pc] = len(code)
        if pc in sites:
            code += [_encode(program.modes, _WAIT, {"channel": channel}) for channel in early.get(pc, ())]
            calls[pc] = len(code)
            code += [None, old[pc - 1] if pc - 1 in lead else NOP]
        elif pc not in gone and pc not in lead:
            code.append(word)
    starts[len(program.code)] = len(code)
    for name in sorted({program.words[pc][0] for pc in sites}):
        routines[name] = len(code)
        code += _routine(program.modes, name, registers)
    for pc, target in program.targets.items():
        name, operands = program.words[pc]
        code[starts[pc]] = _encode(program.modes, name, operands | _distance(name, starts[target] - starts[pc]))
    link = registers[1][0]
    for pc, at in calls.items():
        code[at] = _encode(program.modes, "JAL", {"rd": link} | _distance("JAL", routines[program.words[pc][0]] - at))
    return struct.pack(f"<{len(code)}I", *code), {
        "calls": sorted(calls.items()), "early": sorted(early.items()), "waits": sorted(gone),
        "registers": [*registers[0], *registers[1]], "routines": sorted(routines.values())}, {**starts, **calls}


def check_calls(design, before, after, record):
    """Refuse AFTER unless it does what BEFORE does. RECORD has the word of each command and of its call, the channels
    that a call waits for first, and the waits that are gone.

    Both images hold the same words in the same order, but for the calls, the waits right before them, the routines
    behind the last word, waits for a channel that has nothing in flight, and a DELAY that takes longer. A call moves the
    same 32-byte pieces as its command, each once, in the same direction, with nothing else in flight before and behind it
    and at most four of its own in between. A register with another value behind a call is written on every path before it
    is read. No scalar load may still write one.
    That no word between a command and its wait touches the memory of the transfer is checked on the machine IR, by
    verify-atlas-generated-schedule. A call moves the block within that time.
    """
    old = _Program(design, before)
    raw = [word for word, in struct.iter_unpack("<I", after)]
    flat, origin = written_out(raw)
    new = _Program(design, struct.pack(f"<{len(flat)}I", *flat))
    sites, early, gone = dict(record["calls"]), dict(record["early"]), set(record["waits"])
    first = {}  # The place of each word of AFTER with the calls written out. A routine has one for each call.
    for at, pc in enumerate(origin):
        first.setdefault(pc, at)
    if len(sites) != len(record["calls"]) or not sites:
        raise ValueError("a command with two calls, or no call")
    slots, starts, at, lead = {pc + 1 for pc in old.targets}, {}, 0, set()

    def need(good, pc, why):
        if not good:
            raise ValueError(f"word {pc}: {why}")

    def word(at):
        return raw[at] if at < len(raw) else None

    def same(pc, at):
        """Whether a word is still there. A DELAY may take longer."""
        delay = word(at) is not None and old.words[pc][0] == "DELAY" and word(at) & 0xFFFFF == old.code[pc] & 0xFFFFF
        return word(at) == old.code[pc] or delay and word(at) > old.code[pc]

    for pc, code in enumerate(old.code):
        starts[pc] = at
        if pc in sites:
            for channel in early.get(pc, ()):
                need(word(at) == _encode(old.modes, _WAIT, {"channel": channel}), at, "no wait where one comes early")
                at += 1
            need(old.words[pc][0] in _MOVES and sites[pc] == at and pc not in slots, pc, "no command, or a call elsewhere")
            need(word(at) is not None and word(at) & 0x7F == 0x6F and word(at) >> 7 & 31, at, "a call that does not link")
            need(same(pc - 1, at + 1) if pc - 1 in lead else word(at + 1) == NOP, at + 1,
                 "another word in the delay slot of a call")
            at += 2
        elif pc in gone:
            need(old.words[pc][0] == _WAIT and pc not in slots, pc, "a word is gone that is no wait")
        elif pc + 1 in sites and word(at) != code and not same(pc, at):
            need(old.words[pc][0] in (*_PLAIN, "DELAY") and pc not in slots and pc + 1 not in old.targets.values(),
                 pc, "this word may not move into a delay slot")
            lead.add(pc)
        else:
            need(pc in old.targets or same(pc, at), at, "another word outside the calls")
            at += 1
    starts[len(old.code)] = at
    need(min(record["routines"]) == at, at, "more words before the routines")
    need(origin[-1] == at - 1, at, "more words between or behind the routines")
    for pc, target in old.targets.items():
        name, operands = old.words[pc]
        need(word(starts[pc]) == _encode(old.modes, name, operands | _distance(name, starts[target] - starts[pc])),
             starts[pc], "a jump to another word")
    now_flying, was_flying, near = new.flying(), old.flying(), _near_loads(new)
    stands = {at: pc for pc, at in starts.items() if pc not in sites}
    for pc in gone:
        flying = now_flying[first[starts[pc]]] if starts[pc] in first else ()
        need(old.words[pc][1]["channel"] not in {channel for channel, _ in flying or ()}, pc,
             "a wait is gone whose channel is in flight")
    # The words written out do not show that a call sets the link.
    for link in {raw[call] >> 7 & 31 for call in sites.values()}:
        calls = [first[call] for call in sites.values() if raw[call] >> 7 & 31 == link]
        need(not new.reads(calls, link), min(sites.values()), f"x{link}, the link of a call, is read behind it")
    for pc, call in sites.items():
        name, row = old.words[pc]
        start, held = first[call], pc - (pc - 1 in lead)
        # Each wait before a call is for a transfer that is in flight at the command and stays a command itself. An earlier
        # call may have waited for some of them.
        for at, channel in enumerate(early.get(pc, ()), call - len(early.get(pc, ()))):
            ends = {stands.get(origin[last]) for other, last in now_flying[first[at]]
                    if other == channel and last is not None}
            stay = {last for other, last in was_flying[pc] if other == channel and last not in sites}
            need(ends and ends <= stay, at,
                 f"a wait for channel {channel}, not for the transfer in flight at the command")
        end = first.get(call + 2)
        need(end is not None and not now_flying[start] and start not in near, call,
             "a transfer in flight or a scalar load shortly before a call")
        # The word in the delay slot may set the size, so this is its register before that word.
        value, dram = _number(new, start, row["size_register"]), _number(old, pc, row["host_address_register"])
        need(value == _number(old, held, row["size_register"]), pc, "another size")
        known = {} if value is None else {row["size_register"]: value}
        (move,), was, _ = old.run(held, pc + 1, known, waited=False)
        moves, now, most = new.run(start, end, known)
        need((dram or 0) + move[-1] <= 1 << 32, pc, "a block that passes the end of the addresses")
        _, base, dram, place, vmem, count = move
        pieces = Counter(moves)
        need(count and count % HALF == 0 and pieces == Counter(
            (name, base, dram + at, place, vmem + at, HALF) for at in range(0, count, HALF)),
            call, f"a call moves other pieces than {name}")
        need(most <= CHANNELS, call, f"{most} transfers in flight")
        wrong = [r for r in range(1, 32) if was(r) != now(r) and new.reads([end], r)]
        need(not wrong, call, f"x{wrong and wrong[0]} is read behind a call and has another value")
    # An instruction occupies a unit for a fixed time, so two of them keep their distance. So do the places of the jumps and
    # the scalar words near a scalar load. A call lasts longer than any of these times, and its first command comes no
    # sooner than the one that it replaces.
    last, held = None, slots | set(old.targets.values()) | _near_loads(old)
    for pc, (name, _) in enumerate(old.words):
        if name in _LOOSE and pc not in held:
            continue
        if last is not None and last not in sites:
            at, to = first[starts[last]], first[starts[pc]]
            if pc in sites:
                to = next(at for at in range(first[sites[pc]], len(new.words)) if new.words[at][0] in _MOVES)
            was, now = _cycles(old.words[last:pc]), _cycles(new.words[at:to])
            need(now >= was if pc in sites else now == was, pc, f"{now} cycles behind word {last}, and not {was}")
        last = pc
