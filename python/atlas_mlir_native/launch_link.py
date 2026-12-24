"""Link adjacent compiled images into one launch, so the host starts Atlas once for all of them.

Each image is compiled and checked alone at its own port addresses. A launch gives every tensor one place, so an image
reads what an earlier one stored, and moves the port addresses to these places. A place is in DRAM, or in banks 3 to 5 of
VMEM for a tensor that only this launch makes and reads. A counted loop steps through its ports from one constant, so the
ports of a range that `loop` names in the ABI move as one piece.
"""
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib import import_module
from itertools import accumulate
import operator
import struct
import sys

from atlas_mlir.exactness.penguin_model import IMAGE_MAX_CYCLES, bus_target
from atlas_mlir.toolchain import data_root
from xdsl.dialects.func import CallOp

from .soc import SOC

SLOT_BYTES = 4096  # One LUI states any multiple of this, so a move never adds a word.
WALK_WORDS = 1 << 24  # The most words that an image may execute, 34 seconds of walking.
WINDOW = SOC.memory_region("atlas_data")  # Banks 3 to 5 of VMEM, as a DMA reaches them over the bus.
COMPLETION_CSR = 0xC10  # The design lists this register as writable and gives it no name.
_DMA = "DMA_LOAD", "DMA_STORE"
# The branches and other scalar words of a counted loop, on values that are not DRAM addresses.
_BRANCHES = {"JAL": lambda a, b: True, "BEQ": operator.eq, "BNE": operator.ne, "BLT": lambda a, b: _signed(a) < _signed(b)}
_SCALAR = {"SLTIU": lambda a, b: int(a < _signed(b, 12) % (1 << 32)), "XORI": lambda a, b: a ^ _signed(b, 12) % (1 << 32),
           "SLLI": lambda a, b: a << b & 0xFFFFFFFF}  # The index of a slot becomes its address.


@dataclass(frozen=True)
class Launch:
    symbols: tuple  # The images in order.
    code: bytes
    ports: tuple  # The ABI of each image at its launch addresses.
    inputs: tuple  # The (value, port) pairs that the host writes.
    outputs: tuple  # The (value, port) pairs that the host reads.
    constants: tuple = ()  # The (value, port) pairs that the loader writes.
    relayed: tuple = ()  # The (value, port) pairs that an earlier launch stored in place.
    kept: tuple = ()  # The ports of the tiles that stay in VMEM until the launch ends.

    @property
    def stored(self):
        return [port for abi in self.ports for port in abi["outputs"] if port not in self.kept]

    @property
    def record(self):
        """What a verifier needs to join the images again and compare the bytes."""
        return dict(images=list(self.symbols), addresses=list(map(port_addresses, self.ports)),
                    in_place=[[[i, port["step"]] for i, port in enumerate(abi["inputs"]) if "step" in port] for abi in self.ports],
                    sha256=sha256(self.code).hexdigest())


def _signed(value, bits=32):
    return value - (value >> bits - 1 << bits)


def port_addresses(abi):
    return [port["address"] for role in ("inputs", "outputs") for port in abi[role]]


def symbol(call):
    return call.callee.root_reference.data


def only_launched(value, images):
    """Whether only calls of IMAGES use VALUE, so that no host step and no output needs a tile of its own."""
    return all(isinstance(use.operation, CallOp) and symbol(use.operation) in images for use in value.uses)


def _forms(call, image):
    return [(value, (port["dtype"], port["layout"], port["bytes"])) for role, values in (
        ("inputs", call.arguments), ("outputs", call.results)) for value, port in zip(values, image.abi[role], strict=True)]


def _form(port):
    return port["dtype"], port["layout"], port["bytes"], port.get("logical_bytes", port["bytes"])


class _Places:
    """The place of each tensor in one launch. A piece is one port, or all ports of one range at their offsets."""

    def __init__(self, end=0):
        self.end, self.pieces, self.places = end, {}, {}

    def add(self, call, image, bare=(), fixed=()):
        """Return the addresses of the image's ports, or None if a tensor already has its place in another piece.

        A port that is no part of a range can use a place inside an earlier one. A piece in BARE has no ADDI, so it
        needs a multiple of a slot. FIXED has the place of each piece that already has one, by its address in the image.
        """
        values, addresses = [*call.arguments, *call.results], {}
        ports = [port for role in ("inputs", "outputs") for port in image.abi[role]]
        for start, size, members in _pieces(image.abi):
            piece = tuple((values[i], ports[i]["address"] - start) for i in members)
            if start in fixed:
                place = fixed[start]
            elif len(piece) == 1 and piece[0][0] in self.places:
                place = self.places[piece[0][0]] - piece[0][1]
                if start in bare and place % SLOT_BYTES:
                    return None
            elif piece in self.pieces:
                place = self.pieces[piece]
            elif any(value in self.places for value, _ in piece):
                return None
            else:
                place = self.pieces[piece] = self.end
                self.end += -(-size // SLOT_BYTES) * SLOT_BYTES
                self.places.update((value, place + offset) for value, offset in piece)
            addresses.update((i, place + offset) for i, (_, offset) in zip(members, piece, strict=True))
        return [addresses[i] for i in range(len(ports))]


def _pieces(abi):
    """Return (address, bytes, port numbers) for each range of a loop and each other port, in the order of the ports."""
    loop, pieces = abi.get("loop", {}), {}
    ranges = [(loop[key], loop[key[:-4] + "bytes"]) for key in loop if key.endswith("_base")]
    for index, port in enumerate(port for role in ("inputs", "outputs") for port in abi[role]):
        address, size = port["address"], port["bytes"]
        piece = next((r for r in ranges if r[0] <= address and address + size <= sum(r)), (address, size))
        pieces.setdefault(piece, []).append(index)
    return [(*piece, members) for piece, members in pieces.items()]


class ConstantSlots:
    """One read-only place for each piece of constants that a movable image reads, so that the host does not copy it.

    CONSTANTS holds the entry's constant arguments. A constant that two images read in other layouts, or as a tile and in
    the range of a loop, has a slot for each. The slots end at END, and a slot has its address once every launch is added.
    MOVES has what `_can_move` returns for each image, and one that cannot move has no slots.
    """

    def __init__(self, constants, end, moves):
        self.constants, self.end, self.bytes, self.slots, self.moves = frozenset(constants), end, 0, {}, moves

    @property
    def base(self):
        return self.end - self.bytes

    def pieces(self, call, image):
        """Return (address in the image, bytes, port numbers) for each piece that holds only constants."""
        if self.moves[symbol(call)] is None:
            return []
        values = call.arguments
        return [(start, size, members) for start, size, members in _pieces(image.abi)
                if all(i < len(values) and values[i] in self.constants for i in members)]

    def _rows(self, calls, images):
        """Yield (image number, address in the image, bytes, key) for each of these pieces."""
        for number, call in enumerate(calls):
            image, values = images[symbol(call)][0], call.arguments
            for start, size, members in self.pieces(call, image):
                ports = [image.abi["inputs"][i] for i in members]
                yield number, start, size, tuple(
                    (values[i], port["address"] - start, port["dtype"], port["layout"], port["bytes"])
                    for i, port in zip(members, ports, strict=True))

    def add(self, calls, images):
        for _, _, size, key in self._rows(calls, images):
            if key not in self.slots:
                self.slots[key] = self.bytes
                self.bytes += -(-size // SLOT_BYTES) * SLOT_BYTES

    def places(self, calls, images):
        """Return {address in the image: place} of the constant pieces, for each image of a launch."""
        found = [{} for _ in calls]
        for number, start, _, key in self._rows(calls, images):
            found[number][start] = self.base + self.slots[key]
        return found


def _relayed(groups, images, moves):
    """Return the (value, call) pairs that can read a tensor where an earlier launch stored it, and the last such launch
    of each value.

    That needs one form on both sides and a port of its own in the reader. The launch then reads the tensor there in all
    its images, and one LUI without an ADDI reaches only a multiple of a slot. A launch that cannot move may lie on any
    place, so no relay goes past it.
    """
    stored, reads, last, stuck = {}, set(), {}, -1
    for number, calls in enumerate(groups):
        if symbol(calls[0]) not in images:
            continue
        rows, fits = [(call, images[symbol(call)][0].abi, moves[symbol(call)]) for call in calls], {}
        stays = any(bare is None for *_, bare in rows)
        for call, abi, bare in rows:
            values = call.arguments
            for start, _, members in _pieces(abi):
                for i in members:
                    if i < len(values) and (value := values[i]) in stored:
                        launch, form, offset = stored[value]
                        port = abi["inputs"][i]
                        fits[value] = (fits.get(value, True) and not stays and launch >= stuck and len(members) == 1
                                       and port["address"] == start and _form(port) == form
                                       and not (start in bare and offset % SLOT_BYTES))
        if stays:
            stuck = number
        for call, abi, _ in rows:
            values = [*call.arguments, *call.results]
            relayed = {value for value in call.arguments if fits.get(value)}
            reads.update((value, call) for value in relayed)
            last.update(dict.fromkeys(relayed, number))
            ports = [*abi["inputs"], *abi["outputs"]]
            # A launch that moves has its pieces at whole slots.
            stored.update((values[i], (number, _form(ports[i]), ports[i]["address"] - (0 if stays else start)))
                          for start, _, members in _pieces(abi) for i in members if i >= len(abi["inputs"]))
    return reads, last


def place_launches(groups, images, design, moves, slots=None):
    """Return {launch number: the port addresses of each image}, the (value, call) pairs that read a tensor where an
    earlier launch stored it, so that the host does not copy it, and the tensors that stay in VMEM.

    A stored tensor keeps its place until its last reader is through. Until then no launch puts another tensor there.
    Places only move up, so a program can need more memory than with copies.
    """
    reads, last = _relayed(groups, images, moves)
    live, placed, kept = {}, {}, set()
    for number, calls in enumerate(groups):
        if symbol(calls[0]) not in images:
            continue
        members = [images[symbol(call)][0] for call in calls]
        live = {value: span for value, span in live.items() if last[value] >= number}
        fixed = slots.places(calls, images) if slots else [{} for _ in calls]
        for call, image, still in zip(calls, members, fixed, strict=True):
            still.update((port["address"], live[value][0]) for value, port in
                         zip(call.arguments, image.abi["inputs"], strict=True) if (value, call) in reads)
        base = members[0].abi["geometry"]["input_base"]
        # Only pieces at whole slots serve every reader, so one image alone does not keep its addresses for a relay.
        whole = moves[symbol(calls[0])] is not None and any(value in last for call in calls for value in call.results)
        kept |= _keep(calls, members, _addresses(calls, members, fixed, base, whole), fixed, moves)
        free = []  # The (image, port, bytes) that have no place yet.
        for k, (image, still) in enumerate(zip(members, fixed, strict=True)):
            ports = [*image.abi["inputs"], *image.abi["outputs"]]
            free += [(k, i, ports[i]["bytes"]) for start, _, piece in _pieces(image.abi) if start not in still for i in piece]
        while True:
            placed[number] = _addresses(calls, members, fixed, base, whole)
            spans = sorted((at, at + size) for k, i, size in free for at in [placed[number][k][i]])
            starts, stops = [start for start, _ in spans], [*accumulate((stop for _, stop in spans), max)]
            # A tensor meets a span if one that starts before the tensor's end stops after its begin.
            taken = [end for begin, end in live.values() if (n := bisect_left(starts, end)) and stops[n - 1] > begin]
            if not taken:
                break
            base = -(-max(taken) // SLOT_BYTES) * SLOT_BYTES
        if slots and any(end > slots.base for _, end in spans):
            raise ValueError(f"{slots.bytes} bytes of constants leave too little device memory for a launch")
        for call, image, at in zip(calls, members, placed[number], strict=True):
            live.update((value, (address, address + port["bytes"])) for value, port, address in zip(
                call.results, image.abi["outputs"], at[len(call.arguments):], strict=True) if value in last)
    return placed, reads, kept


def _keep(calls, members, addresses, fixed, moves):
    """Give tensors that only this launch makes and reads a place in WINDOW, add it to FIXED, and return these tensors.

    ADDRESSES has the ports side by side, so pieces that overlap there move together as one span. Each tensor has its
    place until the launch ends, so a check finds every byte there afterwards. The span whose ports have the most bytes in
    the ABI for each of its own bytes, before it is rounded up to whole slots, comes first. A span without room stays in
    DRAM.
    """
    rows, blocks, kept, end = [], [], set(), WINDOW.base
    if len(calls) == 1 or any(WINDOW in moves[symbol(call)] for call in calls):
        return kept
    for number, (call, image, at) in enumerate(zip(calls, members, addresses, strict=True)):
        values, ports = [*call.arguments, *call.results], [*image.abi["inputs"], *image.abi["outputs"]]
        rows += [(at[piece[0]] - ports[piece[0]]["address"] + start, size, number, start, [values[i] for i in piece],
                  sum(ports[i]["bytes"] for i in piece))
                 for start, size, piece in _pieces(image.abi) if start not in fixed[number]]
    for row in sorted(rows, key=lambda row: row[:4]):
        if not blocks or row[0] >= blocks[-1][1]:
            blocks.append([row[0], 0, []])
        blocks[-1][1] = max(blocks[-1][1], row[0] + row[1])
        blocks[-1][2].append(row)
    room = lambda block: -(-(block[1] - block[0]) // SLOT_BYTES) * SLOT_BYTES
    for first, last, pieces in sorted(blocks, key=lambda b: -sum(row[-1] for row in b[2]) / room(b)):
        values, taken = {value for row in pieces for value in row[4]}, room((first, last))
        if end + taken <= WINDOW.end and all(
                value.owner in calls and all(use.operation in calls for use in value.uses) for value in values):
            for place, _, number, start, *_ in pieces:
                fixed[number][start] = end + place - first
            kept |= values
            end += taken
    return kept


def launch_groups(calls, images, capacity, design, moves=None, slots=None):
    """Keep each host call alone and fill launches with adjacent images up to CAPACITY bytes of program.

    An image that needs a tensor of the launch in another layout or in another range starts the next one, since the host
    carries it there. One that reads the same tensor in two layouts or places runs alone, where each port has a place
    of its own. One whose addresses cannot be followed runs alone and keeps them. The loops of a launch, which alone run
    long, stay below the cycles that a launch may take. MOVES takes what `_can_move` returns for each image. A constant in
    SLOTS ends no launch, since each of its layouts has a place of its own.
    """
    groups, room, cycles, forms, places = [], 0, 0, {}, _Places()
    moves, walked = {} if moves is None else moves, {}
    for call in calls:
        if symbol(call) not in images:
            groups.append([call])
            room = 0
            continue
        image = images[symbol(call)][0]
        name = symbol(call)
        if name not in moves:
            same = image.code, tuple((start, size) for start, size, _ in _pieces(image.abi))
            if same not in walked:
                walked[same] = _can_move(name, image, design)
            moves[name] = walked[same]
        bare = moves[name]
        own = slots.pieces(call, image) if slots else []
        fixed, held = {start: 0 for start, *_ in own}, {i for *_, members in own for i in members}
        rows = [row for i, row in enumerate(_forms(call, image)) if i not in held]
        alone = len(set(rows)) != len(dict(rows)) or bare is None
        cycles += (own_cycles := image.abi.get("loop", {}).get("cycles", 0))
        if (not alone and len(image.code) <= room and cycles < IMAGE_MAX_CYCLES
                and all(forms.get(value, form) == form for value, form in rows) and places.add(call, image, bare, fixed)):
            groups[-1].append(call)
        else:
            groups.append([call])
            forms, places, cycles = {}, _Places(), own_cycles
            room = 0 if alone or not places.add(call, image, bare, fixed) else capacity
        forms.update(rows)
        room -= len(image.code)
    return groups


def _can_move(name, image, design):
    """Return the ports and ranges that a LUI without an ADDI reaches, or None if the image cannot move. WINDOW is among
    them if the image may use banks 3 to 5 itself, as a loop does that holds many tiles."""
    pieces, constants, bare, spans = [(start, start + size) for start, size, _ in _pieces(image.abi)], {}, set(), set()
    homes = _homes(image.abi)
    try:
        for constant, address in _walk(image.code, image.abi, design, spans):
            (word, *low), value = constant
            address = constant[1] if constant[1] in homes else address
            start = next((start for start, end in pieces if start <= address < end), None)
            if start is None or constants.setdefault(constant, start) != start:
                raise ValueError(f"word {word}: a constant reaches {address:#x}, outside one port or range")
            if not low and (value - start) % SLOT_BYTES:
                raise ValueError(f"word {word}: one LUI does not state every place of its port or range")
            if not low:
                bare.add(start)
    except ValueError as error:
        print(f"image {name} runs alone, {error}", flush=True)
        return None
    if None in spans or any(end > bus_target(WINDOW.base, 1)[1] for _, end in spans):
        bare.add(WINDOW)
    return bare


def odd_inputs(calls, images):
    """Return what `in_place` takes for the tiles that one LUI cannot state, {input: 0} for each image that reads one alone.

    A loop has such a tile in one of its ranges, at an offset that is no multiple of SLOT_BYTES."""
    odd, alone, wanted = set(), [], {}
    for call in calls:
        if symbol(call) in images:
            abi, values = images[symbol(call)][0].abi, [*call.arguments, *call.results]
            ports = [*abi["inputs"], *abi["outputs"]]
            for start, _, members in _pieces(abi):
                odd.update(values[i] for i in members if (ports[i]["address"] - start) % SLOT_BYTES)
                alone += [(symbol(call), i, values[i]) for i in members if len(members) == 1 and i < len(call.arguments)]
    for name, i, value in alone:
        if value in odd:
            wanted.setdefault(name, {})[i] = 0
    return wanted


def in_place(image, wanted, design):
    """Return IMAGE with words that can load the inputs in WANTED where the host has their rows, if it can.

    WANTED has the bytes from row to row for each number of an input. A port has whole rows, or the first halves of all rows
    before the second ones, so a call that loads other rows goes to a routine for them. Each address gets an ADDI and can then
    state any place. An input stays in its port if one of its words also serves another one, if an ADDI has no place there, or
    if it needs a routine and comes by anything but one call for the tile. The port of each other one gets its STEP. An input
    with 0 bytes in WANTED only gets the ADDIs that it lacks, for a tile that a loop leaves where one LUI does not reach it.
    """
    transfer, sites, users, taken, turned = _tool("transfer_calls"), {}, {}, set(), {}
    words, ports = [w for w, in struct.iter_unpack("<I", image.code)], [*image.abi["inputs"], *image.abi["outputs"]]
    port = _ports([(p["address"], p["bytes"], i) for i, p in enumerate(ports)])
    try:
        for constant, address in _walk(image.code, image.abi, design, sites=sites):
            if (found := port(address, 1)) is None:
                return image
            users.setdefault(found[2], set()).add(constant)
        calls, inside = transfer.call_sites(words)
    except ValueError:
        return image
    checker, end = _tool("check_delay_floors"), len(words) - len(inside)
    # A scalar load takes the only port that writes a register in the third cycle behind it, so no ADDI may come there.
    barred = {pc + n for pc, (name, _) in enumerate(checker.decode_image(design, image.code)) for n in (1, 2)
              if name in checker._SCALAR_LOADS or n == 1 and name in _BRANCHES}
    for i, step in wanted.items() if inside.keys() == set(range(end, len(words))) else ():
        form, loads = (step, _halves(ports[i])), sum((sites[c] for c in users.get(i, ())), Counter())
        others = {pc for n, used in users.items() if n != i for c in used for pc in (*c[0], *sites[c])}
        own = {pc for c in users.get(i, ()) if step or len(c[0]) == 1 for pc in c[0]}
        routine = step and form != (transfer.LINE, False)
        if own and not (own | (loads.keys() if routine else set())) & others and not own & barred and (
                not routine or ports[i]["bytes"] == transfer.TILE and {c[1] for c in users[i]} == {ports[i]["address"]}
                and all(pc in calls and n == 64 for pc, n in loads.items())):
            taken.add(i)
            turned.update(dict.fromkeys(loads if routine else (), form))
    code, placed = words[:end], {}
    for pc, first in calls.items():
        registers, *form = transfer.routine_form(words[first:], link := words[pc] >> 7 & 31)
        if (key := (first, turned.get(pc))) not in placed:
            placed[key] = len(code)
            code += transfer.routine(words[first + 6] & transfer.STORE, registers, *(turned.get(pc) or form))
        code[pc] = transfer.call(link, placed[key] - pc)
    bare, words = sorted({c[0][0] for i in taken for c in users[i] if len(c[0]) == 1}), code if turned else words
    code = []
    for pc, word in enumerate(words):
        if word & 0x7F in (0x63, 0x6F):
            to = pc + transfer.distance(word)
            word = transfer.aimed(word, to + bisect_left(bare, to) - pc - bisect_left(bare, pc))
        code += [word, transfer.NOP | (word & 0xF80) | (word & 0xF80) << 8] if pc in bare else [word]
    inputs = [dict(p, step=wanted[i]) if i in taken else p for i, p in enumerate(image.abi["inputs"])]
    return replace(image, code=struct.pack(f"<{len(code)}I", *code), abi=dict(image.abi, inputs=inputs))


def _walk(code, abi, design, spans=None, sites=None):
    """Run the scalar words of an image, and return (constant, address) for each DMA that it executes, in order. SPANS
    takes the VMEM bytes of each access, and None for one that the walk does not know. SITES takes how often each constant
    serves each word with a DMA, or each call that has one.

    CONSTANT is the LUI and ADDI words that the address starts from, and their value. A register holds its value, this
    constant if it is a DRAM address, and whether nothing has read it since its LUI, so that an ADDI still completes it.
    A branch on data runs both ways up to the word where they meet, without a DMA, and only what both agree on is known.
    """
    checker = _tool("check_delay_floors")
    # A call of a transfer routine runs the routine in its place.
    words = [word for word, in struct.iter_unpack("<I", code)]
    flat, origin = _tool("transfer_calls").written_out(words)
    calls, inside = _tool("transfer_calls").call_sites(words) if sites is not None else ({}, {})
    code = struct.pack(f"<{len(flat)}I", *flat)
    decoded = checker.decode_image(design, code)
    targets = checker.branch_targets(decoded, code)
    if (halts := [name for name, _ in decoded].count("ECALL")) != 1:
        raise ValueError(f"the image has {halts} ECALL words and not one")
    base, nothing = abi["geometry"]["input_base"], (None, (), False)
    registers, found, pc, later, before = {0: (0, (), False)}, [], 0, None, 0
    seen, other, call = None, None, None  # The registers at each word of the first way, and the state in which the second one starts.
    for _ in range(WALK_WORDS):
        if pc == len(decoded):
            raise ValueError(f"word {origin[before]}: the image has no word after it")
        if seen is not None and later is None:
            if other:
                seen[pc] = dict(registers)
            elif pc in seen:
                first, seen = seen[pc], None
                pairs = {n: (first.get(n, nothing), registers.get(n, nothing)) for n in {*first, *registers}}
                registers = {n: (*a[:2], a[2] and b[2]) if a[:2] == b[:2] else (None, a[1] or b[1], False)
                             for n, (a, b) in pairs.items()}
        name, row = decoded[pc]
        call = origin[pc] if origin[pc] in calls else call
        (a, first, fresh), (b, second, _) = (registers.get(row.get(field), nothing) for field in ("rs1", "rs2"))
        unknown = pc in targets and name != "JAL" and None in (a, b)
        if seen is not None and (unknown or name == "ECALL" or name.startswith(_DMA)):
            if not other:
                raise ValueError(f"word {origin[pc]}: {name} comes before the two ways of a branch meet")
            (pc, registers, later, before), other = other, None
            continue
        if name == "ECALL" and decoded[before][0] == "CSRRW":
            return found
        if name in ("ECALL", "EBREAK") or name == "CSRRW" and later is not None:
            raise ValueError(f"word {origin[pc]}: {name} halts without its completion")
        result, target = nothing, None
        if name == "LUI":
            value = row["upper_immediate"] << 12
            # An ADDI can lead back from the end of WINDOW.
            address = value >= base or WINDOW.base <= value <= WINDOW.end
            result = value, ((origin[pc],), value) if address else (), True
        elif name == "ADDI" and a is not None:
            whole = first and fresh and row["rd"] == row["rs1"]
            value = a + _signed(row["immediate"], 12) & 0xFFFFFFFF
            result = value, ((*first[0], origin[pc]), value) if whole else first, False
        elif name == "ADD" and None not in (a, b) and not (first and second):
            result = a + b & 0xFFFFFFFF, first or second, False
        elif first or second or any(registers.get(row.get(field), nothing)[1] for field in (
                "local_address_register", "size_register", "host_base_register")):
            raise ValueError(f"word {origin[pc]}: {name} reads a DRAM address")
        elif name.startswith("DMA_CONFIG") and row["host_base_register"]:
            raise ValueError(f"word {origin[pc]}: a DMA base other than zero")
        elif name.startswith(_DMA):
            address, constant, _ = registers.get(row["host_address_register"], nothing)
            if address is None or not constant:
                raise ValueError(f"word {origin[pc]}: a DMA address does not start from a constant")
            if registers.get(row["size_register"], nothing)[0] is None:
                raise ValueError(f"word {origin[pc]}: a DMA size is not known")
            found.append((constant, address))
            if sites is not None:
                sites.setdefault(constant, Counter())[call if origin[pc] in inside else origin[pc]] += 1
        elif unknown:
            seen, other = {}, (pc + 1, dict(registers), targets[pc], pc)
        elif pc in targets:
            if name not in _BRANCHES:
                raise ValueError(f"word {origin[pc]}: {name} is a branch that the walk does not take")
            target = targets[pc] if _BRANCHES[name](a, b) else None
        elif name in _SCALAR and a is not None:
            result = _SCALAR[name](a, row["shift" if name == "SLLI" else "immediate"]), (), False
        if spans is not None and (span := checker.vmem_span(
                design.software["configuration"], name, row, lambda n: registers.get(n, nothing)[0])) != ():
            spans.add(span)
        for field in ("rs1", "rs2", "host_address_register"):
            if row.get(field) in registers:
                registers[row[field]] = (*registers[row[field]][:2], False)
        if row.get("rd"):
            registers[row["rd"]] = result
        pc, later, before = pc + 1 if later is None else later, target, pc
    raise ValueError(f"the image does not end within {WALK_WORDS} words")


def _homes(abi):
    """Return the addresses of the ports with a step. A call that loads other rows of such a tile goes past the end of its
    port, so the constant tells the port."""
    return {port["address"] for port in abi["inputs"] if port.get("step")}


def _ports(moves):
    """Return the function that finds the move of the port that holds a range. The ports of an image share no byte."""
    ordered = sorted(moves)
    starts = [address for address, _, _ in ordered]
    if any(size < 1 or address + size > end for (address, size, _), end in zip(ordered, [*starts[1:], 1 << 64])):
        raise ValueError("the image has an empty port, or two ports that share a byte")

    def port(address, size):
        at = bisect_right(starts, address) - 1
        return ordered[at] if at >= 0 and address + size <= starts[at] + ordered[at][1] else None

    return port


def move_ports(code, abi, moves, design):
    """Rewrite the words that set each DMA's DRAM address, and return the words with the new addresses.

    MOVES holds (address, bytes, new) for each port. A constant moves as far as the addresses that start from it.
    """
    from merlin.contracts import isa

    modes, words, addresses, distances = design.isa["instructions"], [w for w, in struct.iter_unpack("<I", code)], [], {}
    port, homes = _ports(moves), _homes(abi)
    for constant, value in _walk(code, abi, design):
        word = constant[0][0]
        if (found := port(constant[1] if constant[1] in homes else value, 1)) is None:
            raise ValueError(f"word {word}: a DMA at {value:#x} leaves the image's ports")
        distance = found[2] - found[0]
        if distances.setdefault(constant, distance) != distance:
            raise ValueError(f"word {word}: the ports of one range move apart")
        addresses.append(value + distance)
    for ((word, *low), value), distance in distances.items():
        new, register = value + distance, isa.decode(modes, words[word])[1]["rd"]
        words[word] = isa.encode(modes, "LUI", {"rd": register, "upper_immediate": (new + 0x800 >> 12) & 0xFFFFF})
        for word in low:
            words[word] = isa.encode(modes, "ADDI", {"rd": register, "rs1": register, "immediate": new & 0xFFF})
    return words, addresses


def _halves(port):
    return port["layout"] == "bf16_column_halves"


def row_spans(port, data=None):
    """Return (address, bytes) of a port, or of each row of a tile that is read in place. With DATA, the bytes of the port
    come instead of their number."""
    if "reserved" not in port:
        return [(port["address"], port["bytes"] if data is None else data)]
    rows = range(0, port["bytes"], 64)
    if data is not None:
        data = [data[at // 2:at // 2 + 32] + data[(at + len(data)) // 2:][:32] if _halves(port) else data[at:at + 64] for at in rows]
    return [(port["address"] + at // 64 * port["step"], 64 if data is None else data[at // 64]) for at in rows]


def by_call(transfers, ports):
    """Return TRANSFERS with the 64 of each call that loads a tile of PORTS sorted, since a routine for other rows has them
    in another order. Two tiles can have rows in common, and a call begins at the first byte of its own."""
    starts, ordered, at = {port["address"] for port in ports if "reserved" in port}, [], 0
    while at < len(transfers):
        count = 64 if transfers[at][1] in starts and transfers[at][3] == 32 else 1
        ordered += sorted(transfers[at:at + count])
        at += count
    return ordered


def moved_transfers(transfers, moves, ports=()):
    """Return the DMAs that an image ran as (operation, address, VMEM address, bytes) at its launch addresses. PORTS has the
    launch's ports, of which some are read in place."""
    port, moved = _ports(moves), []
    placed = {old: new for (old, *_), new in zip(moves, ports) if "reserved" in new}
    for row in transfers:
        address, size = row["addr"], row["bytes"]
        if (found := port(address, size)) is None:
            raise ValueError(f"a DMA of {size} bytes at {address:#x} leaves its port")
        offset = address - found[0]
        if new := placed.get(found[0]):
            half = found[1] // 2
            line, byte = (offset % half // 32, offset // half * 32 + offset % 32) if _halves(new) else divmod(offset, 64)
            offset = line * new["step"] + byte
        moved.append((row["op"], found[2] + offset, row["vmem"], size))
    return moved


def port_moves(abi, addresses):
    """Return (address, bytes, new address) for each port of an image that moves to ADDRESSES."""
    ports = [port for role in ("inputs", "outputs") for port in abi[role]]
    return [(port["address"], port["bytes"], address) for port, address in zip(ports, addresses, strict=True)]


def join_images(images, addresses, design):
    """Join IMAGES, (name, code, ABI) in order, with their ports at ADDRESSES. One image that stays keeps its words."""
    from merlin.contracts import isa

    if len(images) == 1 and list(addresses[0]) == port_addresses(images[0][2]):
        return images[0][1]
    modes, joined = design.isa["instructions"], []
    for index, ((name, code, abi), new) in enumerate(zip(images, addresses, strict=True)):
        try:
            words, placed = move_ports(code, abi, port_moves(abi, new), design)
            moved = struct.pack(f"<{len(words)}I", *words)
            if [address for _, address in _walk(moved, abi, design)] != placed:
                raise ValueError("a DMA of the moved words does not use its slot")
        except ValueError as error:
            raise ValueError(f"image {name}, {error}") from None
        # An image may publish its completion before the body of its loop.
        decoded = _tool("check_delay_floors").decode_image(design, moved)
        end = [mode for mode, _ in decoded].index("ECALL") - 1
        if decoded[end][1]["csr"] != COMPLETION_CSR:
            raise ValueError(f"image {name} does not end by publishing its completion")
        # Each image waits for its own DMAs, so the next one may load what it stored.
        if (order := _tool("check_dma_ring").check_binary(moved))["status"] != "PASS":
            raise ValueError(f"image {name}, DMA order check failed at word {order['word']}: {order['reason']}")
        if index < len(images) - 1:
            rest = len(words) - end
            # The completion becomes a jump to the next image and its delay slot, or nothing when that image follows.
            words[end:end + 2] = [] if rest == 2 else [
                isa.encode(modes, "JAL", {"rd": 0, "immediate_10_1": rest & 0x3FF, "immediate_11": rest >> 10 & 1,
                                          "immediate_19_12": rest >> 11 & 0xFF, "immediate_20": rest >> 19}),
                isa.encode(modes, "ADDI", {"rd": 0, "rs1": 0, "immediate": 0})]
        joined += words
    code = struct.pack(f"<{len(joined)}I", *joined)
    _tool("check_delay_floors").require_floors(design, code, "the launch of " + ", ".join(name for name, *_ in images))
    return code


def link_launch(calls, images, design, slots=None, addresses=None, reads=frozenset(), kept=frozenset(),
                buffers=None):
    """Join the images of adjacent calls, and give each of their tensors one place.

    A constant with a place in SLOTS stays there, and the loader writes it. ADDRESSES, READS, and KEPT are what `place_launches`
    returns for this launch. One image alone moves only for these. BUFFERS has the address of each tensor that an image which
    `in_place` returned can read there. Its port keeps its place, and nothing uses it.
    """
    names, members = tuple(map(symbol, calls)), [images[symbol(call)][0] for call in calls]
    fixed = slots.places(calls, images) if slots else [{}] * len(calls)
    if addresses is None:
        addresses = _addresses(calls, members, fixed, members[0].abi["geometry"]["input_base"])
    taken, ports, inputs, constants, relayed, outputs, stay = {}, [], {}, {}, {}, [], []
    for call, image, still, places in zip(calls, members, fixed, addresses, strict=True):
        abi, new = {}, iter(places)
        held = {i for start, _, piece in _pieces(image.abi) if start in still for i in piece}
        for role, values in (("inputs", call.arguments), ("outputs", call.results)):
            rows = [(value, dict(port, address=address))
                    for (value, port), address in zip(zip(values, image.abi[role], strict=True), new)]
            if role == "inputs" and buffers:
                rows = [(value, dict(port, address=buffers[value], reserved=port["address"]) if port.get("step") else port)
                        for value, port in rows]
            if len(calls) > 1 or buffers or places != port_addresses(image.abi):
                taken.update(((at, value), (size, "reserved" in port)) for value, port in rows for at, size in row_spans(port))
            abi[role] = [port for _, port in rows]
            if role == "inputs":
                for i, (value, port) in enumerate(rows):
                    if value.owner not in calls:
                        source = relayed if (value, call) in reads else constants if i in held else inputs
                        source.setdefault((port["address"], port.get("step", 0)), (value, port))
            else:
                stay += [port for value, port in rows if value in kept]
                if any(value in kept and use.operation not in calls for value, _ in rows for use in value.uses):
                    raise ValueError(f"image {symbol(call)}: the host or a later launch reads a tile that stays in VMEM")
                outputs += [(value, port) for value, port in rows if any(
                    use.operation not in calls and (value, use.operation) not in reads for use in value.uses)]
        ports.append(abi)
    # Tiles in place are only read, so two of them may share rows.
    held = sorted((at, *row) for (at, _), row in taken.items())
    if any(start + size > after and not (read and also) for (start, size, read), (after, _, also) in zip(held, held[1:])):
        raise ValueError("two tensors of a launch overlap")
    code = join_images([(name, image.code, image.abi) for name, image in zip(names, members, strict=True)],
                       list(map(port_addresses, ports)), design)
    return Launch(names, code, tuple(ports), tuple(inputs.values()), tuple(outputs), tuple(constants.values()),
                  tuple(relayed.values()), tuple(stay))


def _addresses(calls, members, fixed, base, whole=False):
    """Return the address of each port of each image of a launch, with the pieces side by side from BASE but for the FIXED
    ones. An image alone at its own base keeps its addresses, gaps too, if it has no such piece and is not to be WHOLE."""
    if len(calls) == 1:
        abi, still = members[0].abi, fixed[0]
        if not still and not whole and base == abi["geometry"]["input_base"]:
            return [port_addresses(abi)]
        # It may read a tensor in two layouts, so each piece has its own place.
        ports, addresses = [*abi["inputs"], *abi["outputs"]], {}
        for start, size, piece in _pieces(abi):
            place = still.get(start, base)
            addresses.update((i, place + ports[i]["address"] - start) for i in piece)
            base += 0 if start in still else -(-size // SLOT_BYTES) * SLOT_BYTES
        return [[addresses[i] for i in range(len(ports))]]
    places, found = _Places(base), []
    for call, image, still in zip(calls, members, fixed, strict=True):
        found.append(places.add(call, image, fixed=still))
        if found[-1] is None:
            raise ValueError(f"image {symbol(call)} needs a tensor of the launch in another place")
    return found


def _tool(name):
    if (tools := str(data_root() / "tools")) not in sys.path:
        sys.path.insert(0, tools)
    return import_module(name)
