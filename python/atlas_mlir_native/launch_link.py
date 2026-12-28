"""Link adjacent compiled images into one launch, so the host starts Atlas once for all of them.

Each image is compiled and checked alone at its own port addresses. A launch gives every tensor one place, so an image
reads what an earlier one stored, and moves the port addresses to these places. `place_launches` gives every place, in
DRAM or, for a tensor that only images make and read, on bytes of VMEM that no image uses itself meanwhile. A counted
loop steps through its ports from one constant, so the ports of a range that `loop` names in the ABI move as one piece.
"""
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib import import_module
from itertools import accumulate, combinations
import operator
import struct
import sys

from atlas_mlir.exactness.penguin_model import IMAGE_MAX_CYCLES, VMEM_BUS_BASE, VMEM_BYTES
from atlas_mlir.toolchain import data_root
from xdsl.dialects.func import CallOp

from .soc import MemoryRegion

SLOT_BYTES = 4096  # One LUI states any multiple of this, so a move never adds a word.
WALK_STATES = 4096
WALK_WORDS = 1 << 24  # The most words that an image may execute, 34 seconds of walking.
WINDOW = MemoryRegion("vmem", VMEM_BUS_BASE, VMEM_BYTES, "atlas", "penguin_model.py")  # As a DMA reaches it over the bus.
# Where the place of a port comes from, see `place_launches`. None is a place in DRAM beside the launch's other tensors.
LOADED, RELAYED, KEPT, WAITING = "loaded", "relayed", "kept", "waiting"
COMPLETION_CSR = 0xC10  # The design lists this register as writable and gives it no name.
_DMA = "DMA_LOAD", "DMA_STORE"
_WALKS = {}
# The branches and other scalar words of a counted loop, on values that are not DRAM addresses.
_BRANCHES = {"JAL": lambda a, b: True, "BEQ": operator.eq, "BNE": operator.ne, "BLT": lambda a, b: _signed(a) < _signed(b)}
_SCALAR = {"SUB": operator.sub, "XOR": operator.xor, "OR": operator.or_, "AND": operator.and_,
           "SLT": _BRANCHES["BLT"], "SLTU": operator.lt, "SLTIU": operator.lt,
           "SLL": lambda a, b: a << (b & 31), "SRL": lambda a, b: a >> (b & 31), "SRA": lambda a, b: _signed(a) >> (b & 31)}
_SCALAR.update({name + "I": _SCALAR[name] for name in ("XOR", "OR", "AND", "SLT", "SLL", "SRL", "SRA")})


class WindowFull(ValueError):
    """The device window cannot hold the ports or the whole application."""


@dataclass(frozen=True)
class Launch:
    symbols: tuple  # The images in order.
    code: bytes
    ports: tuple  # The ABI of each image at its launch addresses.
    inputs: tuple  # The (value, port) pairs that the host writes.
    outputs: tuple  # The (value, port) pairs that the host reads.
    constants: tuple = ()  # The (value, port) pairs that the loader writes.
    relayed: tuple = ()  # The (value, port) pairs that an earlier launch stored in place, or that the host wrote for one.
    kept: tuple = ()  # The ports of the tiles that stay in VMEM, one for each place.
    whole: tuple = ()  # The tiles that the exactness check compares at its end, see `check_kept`.
    values: tuple = ()  # The values that the call of each image reads and then those that it makes, in port order.

    @property
    def stored(self):
        kept = {(port["address"], port["bytes"]) for port in self.kept}
        return [port for abi in self.ports for port in abi["outputs"] if (port["address"], port["bytes"]) not in kept]

    @property
    def record(self):
        """What a verifier needs to join the images again and compare the bytes."""
        return dict(images=list(self.symbols), addresses=list(map(port_addresses, self.ports)),
                    reached=[[[i, port["step"]] for i, port in enumerate([*abi["inputs"], *abi["outputs"]]) if "step" in port]
                             for abi in self.ports],
                    **({"lowered": low} if any(low := ["lowered" in abi for abi in self.ports]) else {}),
                    sha256=sha256(self.code).hexdigest())


def _signed(value, bits=32):
    return value - (value >> bits - 1 << bits)


def _whole(size):
    return -(-size // SLOT_BYTES) * SLOT_BYTES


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

    def __init__(self, end=0, ranges=None):
        self.end, self.pieces, self.places = end, {}, {}
        for piece, size in (ranges or {}).items():
            self.reserve(piece, size)

    def reserve(self, piece, size):
        """Give PIECE, the (value, offset) pairs in SIZE bytes, the next whole slots, and return their address."""
        place = self.pieces[piece] = self.end
        self.end += _whole(size)
        self.places.update((value, place + offset) for value, offset in piece)
        return place

    def add(self, call, image, bare=(), fixed=()):
        """Return the addresses of the image's ports, or None if a tensor already has its place in another piece.

        A port that is no part of a range can use a place inside an earlier one. A piece in BARE has no ADDI, so it
        needs a multiple of a slot. FIXED has (place, source) of each piece that already has one, by its address in the image.
        """
        values, addresses = [*call.arguments, *call.results], {}
        ports = [port for role in ("inputs", "outputs") for port in image.abi[role]]
        for start, size, members in _pieces(image.abi):
            piece = tuple((values[i], ports[i]["address"] - start) for i in members)
            if start in fixed:
                place, _ = fixed[start]
            elif len(piece) == 1 and piece[0][0] in self.places:
                place = self.places[piece[0][0]] - piece[0][1]
                if start in bare and place % SLOT_BYTES:
                    return None
            elif piece in self.pieces:
                place = self.pieces[piece]
            elif any(value in self.places for value, _ in piece):
                return None
            else:
                place = self.reserve(piece, size)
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



def _piece_ports(abi):
    """Return (address, bytes, piece address) for each port."""
    ports = [*abi["inputs"], *abi["outputs"]]
    return [(ports[i]["address"], ports[i]["bytes"], start) for start, _, members in _pieces(abi) for i in members]


def _own_ranges(rows):
    """Return {piece: bytes} for the ranges that a launch has to place first. An image before the loop has one of their tiles in
    another piece, which can then lie inside the range. If two such ranges hold a tile, the first one has it.

    ROWS has the arguments of `_Places.add` for each image.
    """
    ranges, pieces, tiles, taken = {}, set(), set(), set()
    for call, image, _, fixed in rows:
        values, ports = [*call.arguments, *call.results], [*image.abi["inputs"], *image.abi["outputs"]]
        own = {tuple((values[i], ports[i]["address"] - start) for i in members): size
               for start, size, members in _pieces(image.abi) if start not in fixed}
        for piece, size in own.items():
            held = {value for value, _ in piece}
            if 1 < len(piece) == len(held) and piece not in pieces and held & tiles and not held & taken:
                ranges[piece] = size
                taken |= held
        pieces |= own.keys()
        tiles |= {value for piece in own for value, _ in piece}
    return ranges


def _constants(call, image, constants, moves):
    """Return (address in the image, bytes, port numbers, key) for each piece that holds only CONSTANTS. Pieces with one
    key share a place. An image that cannot move has none."""
    values, ports = call.arguments, image.abi["inputs"]
    return [] if moves[symbol(call)][0] is None else [
        (start, size, piece, tuple((values[i], ports[i]["address"] - start, *_form(ports[i])) for i in piece))
        for start, size, piece in _pieces(image.abi) if all(i < len(values) and values[i] in constants for i in piece)]


def _read_in_place(call, image, reads):
    """Return (address in the image, a tensor, its offset) for each input piece whose ports are all in READS."""
    values, ports = call.arguments, image.abi["inputs"]
    return [(start, values[piece[0]], ports[piece[0]]["address"] - start) for start, _, piece in _pieces(image.abi)
            if all((call, i) in reads for i in piece)]


def _relayed(groups, images, moves, constants=frozenset(), join=None, kept=None):
    """Return the (call, port number) pairs that can read a tensor where an earlier launch stored it, or where the host
    wrote it for one, {value: (that launch, the last one that reads it there)}, the ranges that each launch stores for the
    loops of later ones, {launch: {piece: bytes}}, and the tensors that wait in their ports for JOIN, the host step after
    the last launch, which alone reads them.

    That needs one form on both sides. A port of its own is read at its place, and one LUI without an ADDI reaches only a
    multiple of a slot. A loop's range is read where its tiles lie in one stored piece at its distances. Else one
    launch must be able to store them side by side, and no launch before may read one of them elsewhere. A launch that
    cannot move may lie on any place, so no relay goes past it.
    """
    kept = {} if kept is None else kept
    stored, reads, last, ranges, stuck, final = {}, set(), {}, {}, -1, -1

    def reserve(piece, size, whole):
        """Whether the tiles of PIECE lie as this range, or the launch that stores them all can store them so."""
        (number, *others), values = {stored[value][0] for value, _ in piece}, {value for value, _ in piece}
        held = ranges[number]
        (_, begin), *more = {(stored[value][3], stored[value][2] - offset) for value, offset in piece}
        if piece in held or not more and not (whole and begin % SLOT_BYTES):
            return True
        if (others or len(values) < len(piece) or values & last.keys()
                or any(value in values for other in held for value, _ in other)):
            return False
        places = _Places(ranges=held | {piece: size})
        for call in groups[number]:
            image, bare = images[symbol(call)][0], moves[symbol(call)][0]
            own = {start: (0, None) for start, *_ in (
                *_constants(call, image, constants, moves), *_read_in_place(call, image, reads))}
            # An image that reads a tensor in two layouts needs two places for it.
            if (bare is None or len({*_forms(call, image)}) > len({*call.arguments, *call.results})
                    or places.add(call, image, bare, own) is None):
                return False
        held[piece] = size
        stored.update((value, (number, stored[value][1], offset, piece)) for value, offset in piece)
        return True

    for number, calls in enumerate(groups):
        if symbol(calls[0]) not in images:
            continue
        final, rows = number, [(call, images[symbol(call)][0].abi, moves[symbol(call)][0]) for call in calls]
        stays = any(bare is None for *_, bare in rows)
        ranges[number] = {} if stays else _own_ranges([
            (call, images[symbol(call)][0], bare, kept.get(call, {}).keys() | {
                start for start, *_ in _constants(call, images[symbol(call)][0], constants, moves)})
            for call, _, bare in rows])
        pieces, copied = [], set(stored) if stays else set()
        for call, abi, bare in rows if not stays else ():
            for start, size, members in _pieces(abi):
                ports = [(call.arguments[i], abi["inputs"][i]) for i in members if i < len(call.arguments)]
                if ports:
                    pieces.append((tuple((value, port["address"] - start) for value, port in ports), size, start in bare,
                                   [_form(port) for _, port in ports]))
        # Reserving a range moves its tiles, so the ranges come first.
        for piece, size, whole, forms in sorted(pieces, key=lambda row: len(row[0]) == 1 and not row[0][0][1]):
            fits = all(value in stored and stored[value][0] >= stuck and stored[value][1] == form
                       for (value, _), form in zip(piece, forms, strict=True))
            if len(piece) > 1 or piece[0][1]:
                fits = fits and reserve(piece, size, whole)
            elif fits:
                fits = not (whole and stored[piece[0][0]][2] % SLOT_BYTES)
            if not fits:
                copied.update(value for value, _ in piece)
        if stays:
            stuck = number
        twice = set()
        for call, abi, _ in rows:
            relayed = {i: value for i, value in enumerate(call.arguments)
                       if value in stored and value not in copied and not abi["inputs"][i].get("step")}
            reads.update((call, i) for i in relayed)
            last.update((value, (stored[value][0], number)) for value in relayed.values())
            values, ports = [*call.arguments, *call.results], [*abi["inputs"], *abi["outputs"]]
            twice |= {value for value in values if values.count(value) > 1}
            # A launch that moves has its pieces at whole slots. The host writes what no launch has stored, and an image that
            # reads such a tensor twice can have it in two places.
            stored.update((values[i], (number, _form(ports[i]), ports[i]["address"] - (0 if stays else start), (call, start)))
                          for start, _, members in _pieces(abi) for i in members if i >= len(abi["inputs"])
                          or not ports[i].get("step") and values[i] not in stored and values[i] not in constants
                          and values[i] not in twice)
        stored.update((value, (*stored[value][:2], offset, piece)) for piece in ranges[number] for value, offset in piece
                      if value in stored and stored[value][0] == number)
    # Those of the last launch wait without a place of their own, since no launch follows it.
    waiting = {value for value in (join.arguments if join else ()) if value in stored
               and stuck <= stored[value][0] < final and all(use.operation is join for use in value.uses)}
    last.update((value, (stored[value][0], final)) for value in waiting)
    return reads, last, ranges, waiting


def place_launches(groups, images, moves, constants=frozenset(), end=0, join=None, relay=True):
    """Return {(call, port number): (address, source)} for each port of the launches, and the first byte of the constants.

    This table alone says where a tile lies. The first rule that fits a piece of an image gives its place:

    LOADED   It holds only CONSTANTS and the image can move. The loader writes it once below END, and every launch that
             reads the same tiles in the same layouts reads them there.
    KEPT     Only images make and read its tensors, and VMEM has room. They stay there until their last reader is through,
             also over the end of a launch.
    RELAYED  An earlier launch stored it, or the host wrote it for one, and this one can read it there. It keeps its place
             until its last reader is through, and until then no launch puts another tensor there.
    WAITING  As None, for a result that only JOIN reads, the host step after the last launch. No later launch touches it.
    None     It lies beside the launch's other tensors in DRAM. The host or an image of the launch writes it.

    Places only move up, so a program can need more memory than with copies. Without RELAY the host copies the
    tiles that would be RELAYED or WAITING.
    """
    launches, slots, size = _launches(groups, images), {}, 0
    for call, image in [row for _, calls, members in launches for row in zip(calls, members, strict=True)]:
        for _, room, _, key in _constants(call, image, constants, moves):
            if key not in slots:
                slots[key] = size
                size += _whole(room)
    first, held = end - size, kept_tiles(groups, images, moves, constants)
    reads, last, ranges, waiting = _relayed(groups, images, moves, constants, join, held) if relay else (set(), {}, {}, set())
    live, table = {}, {}
    for number, calls, members in launches:
        live = {value: span for value, span in live.items() if last[value][1] >= number}
        homes = {value for value, (home, _) in last.items() if home == number}
        fixed = [{start: (first + slots[key], LOADED) for start, *_, key in _constants(call, image, constants, moves)}
                 | {start: (live[value][0] - offset, RELAYED) for start, value, offset in _read_in_place(call, image, reads)
                    if value in live}
                 | {start: (place, KEPT) for start, place in held.get(call, {}).items()}
                 for call, image in zip(calls, members, strict=True)]
        base = members[0].abi["geometry"]["input_base"]
        # Only pieces at whole slots serve every reader, so one image alone does not keep its addresses for a relay.
        whole = moves[symbol(calls[0])][0] is not None and bool(homes)
        sources = [{i: still.get(start, (0, None))[1] for start, _, piece in _pieces(image.abi) for i in piece}
                   for image, still in zip(members, fixed, strict=True)]
        while True:
            placed = _addresses(calls, members, fixed, base, whole, ranges.get(number))
            spans = sorted((at, at + port["bytes"]) for image, places, source in zip(members, placed, sources, strict=True)
                           for i, (at, port) in enumerate(zip(
                               places, [*image.abi["inputs"], *image.abi["outputs"]], strict=True)) if source[i] is None)
            starts, stops = [start for start, _ in spans], [*accumulate((stop for _, stop in spans), max)]
            # A tensor meets a span if one that starts before the tensor's end stops after its begin.
            taken = [end for begin, end in live.values() if (n := bisect_left(starts, end)) and stops[n - 1] > begin]
            if not taken:
                break
            base = _whole(max(taken))
        if end and any(stop > first for _, stop in spans):
            raise WindowFull(f"a launch needs more than the device memory beside {size} bytes of constants")
        for call, image, places, source in zip(calls, members, placed, sources, strict=True):
            table.update(((call, i), (at, WAITING if value in waiting else source[i]))
                         for i, (value, at) in enumerate(zip([*call.arguments, *call.results], places, strict=True)))
            live.update((value, (at, at + port["bytes"])) for i, (value, port, at) in enumerate(zip(
                [*call.arguments, *call.results], [*image.abi["inputs"], *image.abi["outputs"]], places, strict=True))
                if value in homes and source[i] != KEPT)
    return table, first


def _launches(groups, images):
    """Return (number, calls, images) for each launch."""
    return [(number, calls, [images[symbol(call)][0] for call in calls])
            for number, calls in enumerate(groups) if symbol(calls[0]) in images]


def kept_tiles(groups, images, moves, constants=frozenset(), odd=None, final=True):
    """Return {call: {address in the image: place in WINDOW}} of the pieces whose tensors stay in VMEM.

    Pieces that share a tensor move together, over all launches. A tensor has its place from the image that stores it to the
    last one that reads it, and no other tensor lies there meanwhile. Pieces that move the most bytes for their room and for
    the root of their time come first, and those without room stay in DRAM. No tile is on a byte while an image runs that may
    use this byte itself. Each launch still stores a piece in DRAM, since its record has to name an output, unless the
    launches are not FINAL, since an image that stores one can still join them.

    One LUI without an ADDI states only whole slots. With ODD, a piece that finds none can also start in the middle of a slot,
    and ODD takes the ports that need an ADDI for that, by image.
    """
    # TAKEN has the places that are in use at each image, and LEFT the number of pieces that each launch stores in DRAM.
    launches, pieces, users, taken, left = _launches(groups, images), [], {}, [], Counter()
    launched = {call for _, calls, _ in launches for call in calls}
    for number, calls, members in launches:
        for call, image in zip(calls, members, strict=True):
            values, ports = [*call.arguments, *call.results], [*image.abi["inputs"], *image.abi["outputs"]]
            loaded = {start for start, *_ in _constants(call, image, constants, moves)}
            for start, _, piece in _pieces(image.abi):
                if start not in loaded:
                    rows = [(values[i], ports[i]["address"] - start, ports[i]) for i in piece]
                    for value, offset, _ in rows:
                        users.setdefault(value, []).append((len(pieces), offset))
                    stores = [number] if any(i >= len(call.arguments) for i in piece) else []
                    left.update(stores)
                    pieces.append((call, start, stores, len(taken), rows, piece))
            taken.append([(WINDOW.base + start, end - start) for start, end in moves[symbol(call)][1]])
    pools, seen = [], set()
    for first in range(len(pieces)):
        if first in seen:
            continue
        at, todo, tiles, bare, good, moved = {first: 0}, [first], {}, [], True, 0
        while todo:
            call, start, _, now, rows, piece = pieces[n := todo.pop()]
            if start in (moves[symbol(call)][0] or ()):
                bare.append((at[n], symbol(call), piece))
            for value, offset, port in rows:
                place, moved = at[n] + offset, moved + port["bytes"]
                *tile, begin, end = tiles.get(value, (place, port["bytes"], _form(port), now, now))
                tiles[value] = *tile, min(begin, now), max(end, now)
                good &= (tile == [place, port["bytes"], _form(port)]
                         and {value.owner, *(use.operation for use in value.uses)} <= launched)
                for other, inner in users[value]:
                    if other not in at:
                        at[other] = place - inner
                        todo.append(other)
        seen |= at.keys()
        low = min(at.values())
        rows = [(place - low, size, begin, end) for place, size, _, begin, end in tiles.values()]
        if good and moved and not any(
                one < two + size and two < one + room and begin <= until and since <= end
                for (one, room, begin, end), (two, size, since, until) in combinations(rows, 2)):
            top = max(place + size for place, size, *_ in rows)
            time = max(end for *_, end in rows) - min(begin for *_, begin, _ in rows) + 1
            # Counted on three large programs, neither the whole time nor no time keeps more traffic in VMEM than its root.
            pools.append((moved / _whole(top) / time ** .5, top, [(place - low, *port) for place, *port in bare], rows,
                          [(*pieces[n][:3], place - low) for n, place in at.items()]))
    held = {}
    for _, top, bare, rows, places in sorted(pools, key=lambda pool: -pool[0]):
        spans = sorted({(start - place - size, start + room - place) for place, size, begin, end in rows
                        for used in taken[begin:end + 1] for start, room in used})
        for step in (SLOT_BYTES, SLOT_BYTES // 2) if bare else (SLOT_BYTES // 2,):
            base = WINDOW.base
            for low, high in spans:
                if low < base < high:
                    base = -(-high // step) * step
            far = [port for place, *port in bare if (base + place) % SLOT_BYTES]
            if fits := base + top <= WINDOW.end and (not far or odd is not None):
                break
        stored = Counter(number for _, _, stores, _ in places for number in stores)
        if fits and (not final or all(left[number] > count for number, count in stored.items())):
            left -= stored
            for name, piece in far:
                odd.setdefault(name, set()).update(piece)
            for place, size, begin, end in rows:
                for used in taken[begin:end + 1]:
                    used.append((base + place, size))
            for call, start, _, place in places:
                held.setdefault(call, {})[start] = base + place
    return held


def check_kept(groups, images, table, moves):
    """Refuse the TABLE of `place_launches` if an image reads a tile in VMEM that no image has stored there, or if, from
    the image that stores a tile to the last one that reads it, an image may use one of its bytes itself or another tile
    takes one. Return {launch: ((address in VMEM, bytes, whether a later launch reads it), ...)}, the tiles to compare
    when the launch ends. A tile behind its last reader is among them only if no other tile and no image's own code, which
    counts even if it only reads, has come to its bytes since."""
    launches, lives, left, whole = _launches(groups, images), {}, {}, []
    calls = [call for _, group, _ in launches for call in group]
    for now, call in enumerate(calls):
        abi = images[symbol(call)][0].abi
        for i, (value, port) in enumerate(zip([*call.arguments, *call.results], [*abi["inputs"], *abi["outputs"]], strict=True)):
            place, source = table[call, i]
            if source == KEPT:
                tile = (value, _form(port)), place - WINDOW.base, port["bytes"]
                if i < len(call.arguments) and tile not in lives:
                    raise ValueError(f"image {symbol(call)} reads a tile in VMEM that no image has stored there")
                lives.setdefault(tile, [now, now])[1] = now
    meets = lambda rows, at, size: any(start < at + size and at < end for start, end in rows)
    now = 0
    for number, group, _ in launches:
        for call in group:
            tiles = sorted((at, at + size) for (_, at, size), (first, last) in lives.items() if first <= now <= last)
            _, own = moves[symbol(call)]
            if any(end > start for (_, end), (start, _) in zip(tiles, tiles[1:])) or any(
                    meets(own, start, end - start) for start, end in tiles):
                raise ValueError(f"image {symbol(call)} runs over a tile that waits in VMEM")
            new = [tile for tile, (first, _) in lives.items() if first == now]
            taken = [*own, *((at, at + size) for _, at, size in new)]
            whole = [tile for tile in whole if lives[tile][1] >= now or not meets(taken, *tile[1:])] + new
            now += 1
        left[number] = tuple((at, size, lives[value, at, size][1] >= now) for value, at, size in whole)
        whole = [tile for tile in whole if lives[tile][1] >= now]
    return left


def check_stored(groups, images, table):
    """Refuse the TABLE of `place_launches` if a tile in DRAM that is RELAYED or WAITING, or that an image of the launch makes,
    does not lie at its place when a launch or the join reads it, since something else was written over one of its bytes or
    nothing ever stored it there."""
    lies, waits = set(), set()  # Each tile is (address, bytes, value).
    for number, group, _ in _launches(groups, images):
        written, read = set(), set()
        for call in group:
            abi = images[symbol(call)][0].abi
            for i, (value, port) in enumerate(zip(
                    [*call.arguments, *call.results], [*abi["inputs"], *abi["outputs"]], strict=True)):
                place, source = table[call, i]
                tile = place, port["bytes"], (value, _form(port))
                if source == RELAYED or source is None and i < len(call.arguments) and value.owner in group:
                    read.add(tile)
                elif source in (None, WAITING) and not port.get("step"):  # With a step the rows come straight from an input.
                    written.add(tile)
                if source == WAITING:
                    waits.add(tile)
        spans = sorted((at, at + size) for at, size, _ in written)
        starts, stops = [start for start, _ in spans], [*accumulate((stop for _, stop in spans), max)]
        lies = {(at, size, value) for at, size, value in lies
                if not ((n := bisect_left(starts, at + size)) and stops[n - 1] > at)} | written
        if not read <= lies:
            raise ValueError(f"launch {number} reads a tile in DRAM where it does not lie")
    if not waits <= lies:
        raise ValueError("the join reads a tile in DRAM where it does not lie")


def launch_groups(calls, images, capacity, design, moves=None, constants=frozenset(), stay=None, ranges=False):
    """Keep each host call alone and fill launches with adjacent images up to CAPACITY bytes of program.

    An image that needs a tensor of the launch in another layout or in another range starts the next one, since the host
    carries it there. If RANGES, the launch first gets its places again with its `_own_ranges` first. One that reads the same
    tensor in two layouts or places runs alone, where each port has a place of its own. One whose addresses cannot be
    followed runs alone and keeps them. The loops of a launch, which alone run long, stay below the cycles that a launch may
    take. MOVES takes what `_can_move` returns for each image. One of CONSTANTS ends no launch, since each of its layouts has
    a place of its own, and neither does a tile that STAY of `kept_tiles` has.
    """
    groups, room, cycles, forms, places, added = [], 0, 0, {}, _Places(), []

    def add(*row):
        nonlocal places
        added.append(row)
        if not (fits := places.add(*row) is not None) and ranges:
            places = _Places(ranges=_own_ranges(added))
            fits = all(places.add(*row) is not None for row in added)
        return fits

    moves = {} if moves is None else moves
    for call in calls:
        if (name := symbol(call)) not in images:
            groups.append([call])
            room = 0
            continue
        image = images[name][0]
        if name not in moves:
            moves[name] = _can_move(name, image, design)
        bare, _ = moves[name]
        own = _constants(call, image, constants, moves)
        fixed = {start: (0, LOADED) for start, *_ in own} | {start: (0, KEPT) for start in (stay or {}).get(call, ())}
        held = {i for start, _, piece in _pieces(image.abi) if start in fixed for i in piece}
        rows = [row for i, row in enumerate(_forms(call, image)) if i not in held]
        alone = len(set(rows)) != len(dict(rows)) or bare is None
        cycles += (own_cycles := image.abi.get("loop", {}).get("cycles", 0))
        if (not alone and len(image.code) <= room and cycles < IMAGE_MAX_CYCLES
                and all(forms.get(value, form) == form for value, form in rows) and add(call, image, bare, fixed)):
            groups[-1].append(call)
        else:
            groups.append([call])
            forms, places, added, cycles = {}, _Places(), [], own_cycles
            room = 0 if alone or not add(call, image, bare, fixed) else capacity
        forms.update(rows)
        room -= len(image.code)
    return groups


def fill_launches(calls, images, capacity, design, moves, constants=frozenset(), fits=lambda groups: True,
                  final=True, ranges=False):
    """Return the launches of `launch_groups`, filled once more, since a tile that stays in VMEM ends none.

    Other launches can keep other tiles, so the new ones count only if their own tiles lead to them again, if they are not more,
    and if they FIT. On chip, where CAPACITY is 0, no tile stays in VMEM. FINAL is for the tiles that lead to the new launches,
    see `kept_tiles`. RANGES is for `launch_groups`.
    """
    filled = lambda stay=None: launch_groups(calls, images, capacity, design, moves, constants, stay, ranges)
    groups = filled()
    if not capacity:
        return groups
    again = filled(kept_tiles(groups, images, moves, constants, None, final))
    if (groups != again and len(again) <= len(groups) and again == filled(kept_tiles(again, images, moves, constants))
            and fits(again)):
        return again
    return groups


def plan_launches(calls, images, capacity, design, moves, constants=frozenset(), stands={}, end=0, join=None):
    """Return the launches of `fill_launches`, and IMAGES with the words of `in_place` for ports that lie at other places.

    The words come in rounds, first for STANDS, the inputs that the host has with their rows, then for `odd_ports`, and then
    for the tiles that could stay in VMEM in the middle of a slot. Each round is judged by the number of launches and then by
    the bytes that go over DRAM. The first two may cost no more, and the last one has to cost less. Then the loops that can
    leave bank 3 do so together. Last, a loop may have its range first in a launch, with the words for all of `odd_ports`.
    These two have to cost less. No round may need memory behind END, where the constants end, see `place_launches`.
    MOVES takes what `_can_move` returns for each image.
    """
    traffic = {}  # No round changes it.

    def cost(groups, images, moves):
        held, moved = kept_tiles(groups, images, moves, constants), 0
        # An image that cannot move is the same in all plans.
        for call in [call for group in groups for call in group if moves.get(symbol(call), [None])[0] is not None]:
            if (name := symbol(call)) not in traffic:  # The bytes by piece. A loop can read a tile more than once.
                image, traffic[name] = images[name][0], Counter()
                port = _dma_ports(image.abi, _piece_ports(image.abi))
                for constant, address, size in _walk(image.code, image.abi, design):
                    traffic[name][port(constant, address, size)[2]] += size
            moved += sum(size for start, size in traffic[name].items() if start not in held.get(call, {}))
        return len(groups), moved

    def fits(groups, images, moves):
        try:
            place_launches(groups, images, moves, constants, end, join)
        except ValueError as error:
            print(f"a plan that costs less stays out, {error}", flush=True)
            return False
        return True

    def planned(images, moves, final=True, ranges=False):
        groups = fill_launches(calls, images, capacity, design, moves, constants, lambda groups: fits(groups, images, moves),
                               final, ranges)
        return cost(groups, images, moves), groups, images, moves

    def reached(images, moves, wanted):
        """Return IMAGES and MOVES with the words for WANTED, {image: {port: bytes from row to row, or 0}}."""
        images, moves = dict(images), dict(moves)
        for name, steps in wanted.items():
            image = in_place(images[name][0], steps, design)
            if (image != images[name][0] and len(image.code) <= capacity
                    and (row := _can_move(name, image, design))[0] is not None):
                images[name], moves[name] = (image, images[name][1]), row
        return images, moves

    def halves(groups, images, moves, final=True):
        kept_tiles(groups, images, moves, constants, odd := {}, final)
        return {name: dict.fromkeys(ports, 0) for name, ports in odd.items()}

    def lower(plan):
        """Return the plan with all loops `lowered` that can be, if more tiles then stay in VMEM and it costs less than this one."""
        _, groups, images, moves = plan
        hope = {name: (bare, below) for name, (bare, own) in moves.items() if (below := _below(own, design))}
        # A tile that stays now only with a new ADDI may find that the ADDI has no place.
        more, now = (kept_tiles(groups, images, rows, constants, odd, False) for rows, odd in ((moves | hope, {}), (moves, None)))
        if not hope or all(held.keys() <= now.get(call, {}).keys() for call, held in more.items()):
            return plan
        ready, moved = dict(images), dict(moves)
        for name in hope:
            try:
                ready[name], moved[name] = (lowered(images[name][0], design), images[name][1]), hope[name]
            except ValueError as error:
                print(f"image {name} stays in bank 3, {error}", flush=True)
        again = planned(*reached(ready, moved, halves(groups, ready, moved, False)), final=False)
        return again if again[0] < plan[0] and fits(*again[1:]) else plan

    if not capacity:  # On chip each image runs alone.
        return fill_launches(calls, images, capacity, design, moves, constants), images
    plan = planned(images, moves)
    for wanted, tie in ((lambda *_: stands, True), (lambda _, images, __: odd_ports(calls, images), True), (halves, False)):
        images, moved = reached(*plan[2:], wanted(*plan[1:]))
        if images != plan[2]:
            again = planned(images, moved)
            if (again[0] < plan[0] or tie and again[0] == plan[0]) and fits(*again[1:]):
                plan = again
    plan = lower(plan)
    again = planned(*reached(*plan[2:], odd_ports(calls, plan[2], results=True)), ranges=True)
    _, groups, images, moved = again if again[0] < plan[0] and fits(*again[1:]) else plan
    moves.update(moved)
    return groups, images


def _below(own, design):
    """Return the bytes that an image with its OWN ones uses once it is `lowered`, or None if it already uses bank 1 or its
    bytes do not end in bank 3."""
    bank = design.software["configuration"]["vmem_bank_bytes"]
    if own and 3 * bank < own[-1][1] < 4 * bank and not any(start < 2 * bank and bank < end for start, end in own):
        return sorted([*((start, min(end, 3 * bank)) for start, end in own if start < 3 * bank),
                       *((max(start - 2 * bank, bank), end - 2 * bank) for start, end in own if end > 3 * bank)])


def lowered(image, design):
    """Return IMAGE with its bytes of bank 3 in bank 1, or raise if anything but an address in VMEM reads one of the constants
    that change, or if one of them leads to another bank. The LUIs of bank 3 change, in words. One can also state bytes, or be
    data or an offset in DRAM."""
    bank, base, spans = design.software["configuration"]["vmem_bank_bytes"], image.abi["geometry"]["input_base"], []
    words = [word - bank // 2 if word & 0x7F == 0x37 and bank * 3 // 4 <= word & ~0xFFF < bank else word
             for word, in struct.iter_unpack("<I", image.code)]
    low = replace(image, code=struct.pack(f"<{len(words)}I", *words), abi=dict(image.abi, lowered=True))
    _follow(image.code, base, design, spans.append, {})
    wanted = iter([(start - 2 * bank * (start >= 3 * bank), end - 2 * bank * (end > 3 * bank)) for start, end in spans])

    def follow(span):
        if span != next(wanted, ()):
            raise ValueError(f"an access would come to {span}")

    _follow(low.code, base, design, follow, {}, True)
    return low


def _can_move(name, image, design):
    """Return the ports and ranges that a LUI without an ADDI reaches, or None if the image cannot move, and the (start, end)
    of the bytes of VMEM that the image may use itself."""
    memory = design.software["configuration"]
    size = memory["vmem_banks"] * memory["vmem_bank_bytes"]
    if size != WINDOW.capacity_bytes:
        raise RuntimeError(f"the design has {size} bytes of VMEM, and the exactness model {WINDOW.capacity_bytes}")
    constants, bare, spans, own = {}, set(), set(), []
    try:
        port = _dma_ports(image.abi, _piece_ports(image.abi))
        for constant, address, count in _walk(image.code, image.abi, design, spans):
            (word, *low), value = constant
            _, _, start = port(constant, address, count)
            if constants.setdefault(constant, start) != start:
                raise ValueError(f"word {word}: a constant reaches {address:#x}, outside one port or range")
            if not low and (value - start) % SLOT_BYTES:
                raise ValueError(f"word {word}: one LUI does not state every place of its port or range")
            if not low:
                bare.add(start)
    except ValueError as error:
        print(f"image {name} runs alone, {error}", flush=True)
        return None, [(0, size)]
    for start, end in sorted((0, size) if span is None or span[1] > size else span for span in spans):
        if own and start <= own[-1][1]:
            own[-1] = own[-1][0], max(own[-1][1], end)
        else:
            own.append((start, end))
    return bare, own


def odd_ports(calls, images, results=False):
    """Return {image: {port: 0}} for the inputs, and the RESULTS if wanted, that it has alone, though some loop has them where
    one LUI does not reach."""
    odd, alone, found = set(), [], {}
    for call in calls:
        if symbol(call) in images:
            abi, values = images[symbol(call)][0].abi, [*call.arguments, *call.results]
            ports = [*abi["inputs"], *abi["outputs"]]
            for start, _, members in _pieces(abi):
                odd.update(values[i] for i in members if (ports[i]["address"] - start) % SLOT_BYTES)
                alone += [(symbol(call), i, values[i]) for i in members
                          if len(members) == 1 and (results or i < len(call.arguments)) and "step" not in ports[i]]
    for name, i, value in alone:
        if value in odd:
            found.setdefault(name, {})[i] = 0
    return found


def in_place(image, wanted, design):
    """Return IMAGE with words that can load the inputs in WANTED where the host has their rows, if it can.

    WANTED has the bytes from row to row for each number of an input, or 0 for one that stays whole and may lie at any place.
    A port has whole rows, or the first halves of all rows before the second ones, so a call that loads other rows goes to a
    routine for them. If it stands in a run, that run gets a second copy for the tiles that need this. Each address gets an
    ADDI and can then state any place. An input stays in its port if one of its words also serves another one, if an ADDI has
    no place there, or if it needs a routine and comes by anything but one call for the tile, and all of them do if a branch
    would not reach its target past the new words, also with the calls written out, or if the DMA order check could not
    follow all of them. The port of each other one gets its STEP, so that a verifier can add the same words. The numbers go
    on with the outputs, which can only stay whole.
    """
    transfer, sites, users, taken, turned = _tool("transfer_calls"), {}, {}, set(), {}
    words, ports = [w for w, in struct.iter_unpack("<I", image.code)], [*image.abi["inputs"], *image.abi["outputs"]]
    try:
        port = _dma_ports(image.abi, [(p["address"], p["bytes"], i) for i, p in enumerate(ports)])
        for constant, address, size in _walk(image.code, image.abi, design, sites=sites):
            users.setdefault(port(constant, address, size)[2], set()).add(constant)
        (calls, inside), (runs, held) = transfer.call_sites(words), transfer.run_sites(words)
    except ValueError:
        return image
    checker, end = _tool("check_delay_floors"), len(words) - len(inside) - len(held)
    # A scalar load takes the only port that writes a register in the third cycle behind it, so no ADDI may come there.
    barred = {pc + n for pc, (name, _) in enumerate(checker.decode_image(design, image.code)) for n in (1, 2)
              if name in checker._SCALAR_LOADS or n == 1 and name in _BRANCHES}
    for i, step in wanted.items() if inside.keys() | held.keys() == set(range(end, len(words))) else ():
        form, loads = (step, _halves(ports[i])), sum((sites[c] for c in users.get(i, ())), Counter())
        others = {pc for n, used in users.items() if n != i for c in used for pc in (*c[0], *sites[c])}
        own, routine = {pc for c in users.get(i, ()) for pc in c[0]}, step and form != (transfer.LINE, False)
        if own and not (own | (loads.keys() if routine else set())) & others and not own & barred and (
                not routine or ports[i]["bytes"] == transfer.TILE and {c[1] for c in users[i]} == {ports[i]["address"]}
                and all(pc in calls and n == 64 for (_, pc), n in loads.items())):
            taken.add(i)
            turned.update(dict.fromkeys(loads if routine else (), form))
    new, placed, code = words[:end] if turned else words, {}, []
    lone = {c[0][0] for i in taken for c in users[i] if len(c[0]) == 1}
    bare = {pc for pc in lone if pc < len(new)}

    def put(key, body):
        """Return where BODY stands in the new words, once for each KEY."""
        if key not in placed:
            placed[key] = len(new)
            new.extend(body)
        return placed[key]

    try:
        todo = {pc: (first, turned.get((None, pc))) for pc, first in calls.items() if turned and pc not in held}
        for pc, first in runs.items() if turned else ():
            body = [at for at, start in held.items() if start == first]
            forms = {at: turned.get((pc, at)) for at in body if at in calls}
            to = put((first, *forms.values()), [words[at] for at in body])
            bare |= {at + to - first for at in body if at in lone}
            todo |= {at + to - first: (calls[at], form) for at, form in forms.items()}
            new[pc] = transfer.call(words[pc] >> 7 & 31, to - pc)
        for pc, (first, turn) in todo.items():
            registers, *form = transfer.routine_form(words[first:], link := new[pc] >> 7 & 31)
            to = put((first, turn), transfer.routine(words[first + 6] & transfer.STORE, registers, *(turn or form)))
            new[pc] = transfer.call(link, to - pc)
        bare = sorted(bare)
        for pc, word in enumerate(new):
            if word & 0x7F in (0x63, 0x6F):  # A branch goes past the new words between it and its target.
                to = pc + transfer.distance(word)
                word = transfer.aimed(word, to + bisect_left(bare, to) - pc - bisect_left(bare, pc))
            code += [word, transfer.NOP | (word & 0xF80) | (word & 0xF80) << 8] if pc in bare else [word]
    except ValueError:
        return image
    if _tool("check_dma_ring").check_binary(code := struct.pack(f"<{len(code)}I", *code))["status"] != "PASS":
        return image
    marked, count = [dict(p, step=wanted[i]) if i in taken else p for i, p in enumerate(ports)], len(image.abi["inputs"])
    abi = dict(image.abi, inputs=marked[:count], outputs=marked[count:])
    return replace(image, code=code, abi=abi)


def _walk(code, abi, design, spans=None, sites=None):
    base = abi["geometry"]["input_base"]
    key = code, base, id(design)
    if key not in _WALKS:
        own, served = set(), {}
        _WALKS[key] = _follow(code, base, design, own.add, served), own, served, design
    found, own, served, _ = _WALKS[key]
    if spans is not None:
        spans.update(own)
    if sites is not None:
        sites.update(served)
    return found


def _shared_dma(at, row, states, nothing):
    """All ways must give a shared transfer the same operands and agree on which words to move."""
    for field in ("host_address_register", "local_address_register", "size_register"):
        n = row[field]
        operands = {state.get(n, nothing)[:2] for state in states}
        if len(operands) == 1:
            continue
        # If one way read the LUI before the ADDI, only the common LUI may move.
        bare = next((c for _, c in operands if c and len(c[0]) == 1), None)
        if not bare or len({v for v, _ in operands}) > 1 or any(not c or c[0][:1] != bare[0] for _, c in operands):
            raise ValueError(f"word {at}: the ways of a branch disagree on the {field.replace('_', ' ')}")
        for state in states:
            state[n] = state[n][0], bare, False


def _follow(code, base, design, access, sites, low=False):
    """Walk each path between DMA commands and count a shared transfer once.

    Registers retain their value, address origin and whether the next ADDI may complete a LUI.
    ACCESS records the VMEM spans. SITES counts transfers by address origin and call site.
    """
    checker = _tool("check_delay_floors")
    # What a JAL and an AUIPC write depends on where the image stands in the launch. Only the return of a call may read it.
    places = {pc: {word >> 7 & 31: (None, ((pc,), None), False)} for pc, (word,) in enumerate(struct.iter_unpack("<I", code))
              if word & 0x7F in (0x17, 0x6F) and word & 0xF80}
    # A call of a transfer routine runs the routine in its place.
    words = [word for word, in struct.iter_unpack("<I", code)]
    flat, origin = _tool("transfer_calls").written_out(words)
    transfer = _tool("transfer_calls")
    calls, inside, runs, held = {}, {}, {}, {}
    if any(word & 0x707F == 0x67 for word in words):
        calls, inside = transfer.call_sites(words)
        runs, held = transfer.run_sites(words)
    code = struct.pack(f"<{len(flat)}I", *flat)
    decoded = checker.decode_image(design, code)
    targets = checker.branch_targets(decoded, code)
    if (halts := [name for name, _ in decoded].count("ECALL")) != 1:
        raise ValueError(f"the image has {halts} ECALL words and not one")
    nothing = None, (), False
    registers, found, pc, later, before = {0: (0, (), False)}, [], 0, None, 0
    call = run = doubt = None
    arithmetic = set()
    bank = design.software["configuration"]["vmem_bank_bytes"]
    mark, users = ((), 0), {"VLOAD", "VSTORE", *checker._SCALAR_ACCESSES}
    flying, meet = {}, lambda one, two: one[0] < two[1] and two[0] < one[1]  # {channel: (bytes read, bytes written)}
    ways, reached, stop = [], {}, None  # Paths still to take, and the registers of those already at STOP.
    for _ in range(WALK_WORDS):
        if pc == len(decoded):
            raise ValueError(f"word {origin[before]}: the image has no word after it")
        name, row = decoded[pc]
        at = origin[pc]
        call = at if at in calls else call
        run = at if at in runs else run if at in held or at in inside or at - 1 == run else None
        (a, first, fresh), (b, second, _) = (registers.get(row.get(field), nothing) for field in ("rs1", "rs2"))
        following = pc + 1 if later is None else later
        unknown = pc in targets and name != "JAL" and not (first or second) and None in (a, b)
        for field in ("rs1", "rs2", "host_address_register"):
            if row.get(field) in registers:
                registers[row[field]] = (*registers[row[field]][:2], False)
        if (name == "ECALL" and (decoded[before][0] != "CSRRW" or doubt)
                or name == "EBREAK" or name == "CSRRW" and later is not None):
            raise ValueError(doubt or f"word {at}: {name} halts without its completion")
        if (ways or reached) and (unknown or name == "ECALL" or name.startswith((*_DMA, "DMA_WAIT"))):
            # In a jump's delay slot, the paths must also agree where to resume.
            if stop is not None and stop != (pc, later):
                raise ValueError(f"word {at}: {name} comes before the two ways of a branch meet")
            stop = pc, later
            reached[frozenset(registers.items())] = registers
            if len(reached) > WALK_STATES:
                raise ValueError(f"word {at}: more than {WALK_STATES} sets of registers")
            if ways:
                pc, registers, later, before = ways.pop()
                continue
            if name.startswith(_DMA):
                _shared_dma(at, row, reached.values(), nothing)
            # This path advances below. The others resume just after the shared word.
            for state in reached.values():
                if state is not registers and name != "ECALL":
                    ways.append((following, state, None, pc))
                    if unknown:
                        ways.append((pc + 1, dict(state), targets[pc], pc))
            stop, reached = None, {}
        if name == "ECALL":
            for words, _ in sites:
                if len(words) > 1 and words[1] in arithmetic:
                    raise ValueError(f"word {words[1]}: an address low word also runs as arithmetic")
            return found
        result, target = nothing, None
        if name == "ADDI":
            completes = a is not None and first and fresh and row["rd"] == row["rs1"]
            if not completes:
                arithmetic.add(origin[pc])
        if name == "LUI":
            value = row["upper_immediate"] << 12
            # An ADDI can lead back from the end of WINDOW.
            address = value >= base or WINDOW.base <= value <= WINDOW.end
            own = low and bank // 4 <= value < bank // 2
            result = value, ((origin[pc],), value) if address else mark if own else (), not own
        elif name == "ADDI" and a is not None:
            value = a + _signed(row["immediate"], 12) & 0xFFFFFFFF
            result = value, ((*first[0], origin[pc]), value) if completes else first, False
        elif name == "ADD" and None not in (a, b) and not (first and second):
            result = a + b & 0xFFFFFFFF, first or second, False
        elif first and not (first is mark and name in users) or second or any(
                registers.get(row.get(field), nothing)[1] for field in ("size_register", "host_base_register")) or registers.get(
                row.get("local_address_register"), nothing)[1] not in ((), mark):
            raise ValueError(f"word {origin[pc]}: {name} reads {'its own place or ' if places else ''}a "
                             f"{'VMEM' if low else 'DRAM'} address")
        elif name.startswith("DMA_CONFIG") and row["host_base_register"]:
            raise ValueError(f"word {origin[pc]}: a DMA base other than zero")
        elif name.startswith(_DMA):
            address, constant, _ = registers.get(row["host_address_register"], nothing)
            if address is None or not constant:
                doubt = doubt or f"word {origin[pc]}: a DMA address does not start from a constant"
            if (size := registers.get(row["size_register"], nothing)[0]) is None:
                raise ValueError(f"word {origin[pc]}: a DMA size is not known")
            found.append((constant, address, size))
            sites.setdefault(constant, Counter())[run, call if at in inside else at] += 1
        elif unknown:
            ways.append((pc + 1, dict(registers), targets[pc], pc))
        elif pc in targets:
            if name not in _BRANCHES:
                raise ValueError(f"word {origin[pc]}: {name} is a branch that the walk does not take")
            target = targets[pc] if _BRANCHES[name](a, b) else None
        elif name in _SCALAR and a is not None:
            if "immediate" in row:
                b = _signed(row["immediate"], 12) & 0xFFFFFFFF
            if (b := row.get("shift", b)) is not None:
                result = _SCALAR[name](a, b) & 0xFFFFFFFF, (), False
        if (span := checker.vmem_span(
                design.software["configuration"], name, row, lambda n: registers.get(n, nothing)[0])) != ():
            access(span)
            moves, writes = name.startswith(_DMA), name.startswith("DMA_LOAD") or name in ("VSTORE", *checker._SCALAR_STORES)
            near, far = [WINDOW.base + at for at in span or (0, 0)], (address, address + size) if moves and address else (0, 0)
            read, written = (far, near) if writes else (near, far)
            if span is None and (moves or flying):
                doubt = doubt or f"word {origin[pc]}: {name} at an unknown place in VMEM"
            if any(meet(written, used) or meet(written, made) or meet(read, made) for used, made in flying.values()):
                raise RuntimeError(f"word {origin[pc]}: {name} comes before the wait of an earlier DMA")
            flying |= {row["channel"]: (read, written)} if moves else {}
        elif name.startswith("DMA_WAIT"):
            flying.pop(row["channel"], None)
        if row.get("rd"):
            registers[row["rd"]] = result
        registers |= places.get(origin[pc], {})
        pc, later, before = following, target, pc
    raise ValueError(f"the image does not end within {WALK_WORDS} words")


def _dma_ports(abi, moves):
    """Find the one port that holds each DMA. For a tile read in place, count the bytes in its rows."""
    port = _ports(moves)
    steps = {p["address"]: p["step"] for p in abi["inputs"] if p.get("step")}

    def transfer(constant, address, size):
        start = constant[1]
        if step := steps.get(start):
            row, byte = divmod(address - start, step)
            found = port(start, row * 64 + byte + size) if row >= 0 and (step == 64 or byte + size <= 64) else None
        else:
            found = port(address, size)
        if found is None:
            raise ValueError(f"word {constant[0][0]}: a DMA of {size} bytes at {address:#x} leaves its port")
        return found

    return transfer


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
    port = _dma_ports(abi, moves)
    for constant, value, size in _walk(code, abi, design):
        word = constant[0][0]
        found = port(constant, value, size)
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
    """Return TRANSFERS with the 64 loads of a tile of PORTS sorted where they follow each other from its first byte on, since
    a routine for other rows has them in another order. All others keep their order."""
    tiles, ordered, at = {}, [], 0
    for port in ports:
        if "reserved" in port:
            rows = [("load", row + half, 32) for row, _ in row_spans(port) for half in (0, 32)]
            tiles.setdefault(port["address"], []).append(sorted(rows))
    while at < len(transfers):
        rows = tiles.get(transfers[at][1])
        count = 64 if rows and sorted((op, start, size) for op, start, _, size in transfers[at:at + 64]) in rows else 1
        ordered += sorted(transfers[at:at + count])
        at += count
    return ordered


def moved_transfers(transfers, moves, ports=(), low=False):
    """Return the DMAs that an image ran as (operation, address, VMEM address, bytes) at its launch addresses. PORTS has the
    launch's ports, of which some are read in place. An image that is LOW has bank 3, its last one, in bank 1."""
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
        down = WINDOW.capacity_bytes // 3 if low and row["vmem"] >= WINDOW.capacity_bytes // 2 else 0
        moved.append((row["op"], found[2] + offset, row["vmem"] - down, size))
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
            if [address for _, address, _ in _walk(moved, abi, design)] != placed:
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


def link_launch(calls, images, design, table, buffers=None):
    """Join the images of adjacent calls, with each port where the TABLE of `place_launches` has it.

    A port that is not in the table stays at its address in the image. BUFFERS has the address of each tensor that an image
    which `in_place` returned can read there. Its port keeps its place, and nothing uses it.
    """
    names, members = tuple(map(symbol, calls)), [images[symbol(call)][0] for call in calls]
    taken, direct, ports, outputs, kept = {}, {}, [], [], {}
    reads = {source: {} for source in (None, LOADED, RELAYED)}
    for call, image in zip(calls, members, strict=True):
        abi = {"lowered": True} if "lowered" in image.abi else {}
        if abi:  # It raises if anything but an address reads a constant of the bank that the loop has now.
            _follow(image.code, image.abi["geometry"]["input_base"], design, set().add, {}, True)
        for role, values, start in ("inputs", call.arguments, 0), ("outputs", call.results, len(call.arguments)):
            places = [table.get((call, start + i), (port["address"], None)) for i, port in enumerate(image.abi[role])]
            abi[role] = [dict(port, address=address) for port, (address, _) in zip(image.abi[role], places, strict=True)]
            if role == "inputs" and buffers:
                abi[role] = [dict(port, address=buffers[value], reserved=port["address"]) if port.get("step") else port
                             for value, port in zip(values, abi[role], strict=True)]
            for value, port, (address, source) in zip(values, abi[role], places, strict=True):
                if source == KEPT:
                    if any(table.get((use.operation, use.index)) != (address, KEPT) for use in value.uses):
                        raise ValueError(f"image {symbol(call)}: the host or a later launch reads a tile that stays in VMEM")
                    kept[address, port["bytes"]] = port
                elif role == "inputs" and value.owner not in calls:
                    reads[source].setdefault((address, port.get("step", 0)), (value, port))
                elif role == "outputs" and any(use.operation not in calls and table.get(
                        (use.operation, use.index), (0, None))[1] != RELAYED for use in value.uses):
                    outputs.append((value, port))
        if len(calls) > 1 or port_addresses(abi) != port_addresses(image.abi):
            for i, (value, port) in enumerate(zip(
                    [*call.arguments, *call.results], [*abi["inputs"], *abi["outputs"]], strict=True)):
                # A place in WINDOW can serve one tensor after another, but not two of one image.
                user = call if table.get((call, i), (0, None))[1] == KEPT else None
                rows = direct if "reserved" in port else taken.setdefault(user, {})
                rows.update(((value, at), size) for at, size in row_spans(port))
        ports.append(abi)
    # The rows that Atlas reads where the host has them may share bytes with each other, and with no tile.
    spans = [sorted((at, size, held is direct) for held in (rows, direct) for (_, at), size in held.items())
             for rows in taken.values()]
    if any(start + size > after and not (read and also) for rows in spans
           for (start, size, read), (after, _, also) in zip(rows, rows[1:])):
        raise ValueError("two tensors of a launch overlap")
    code = join_images([(name, image.code, image.abi) for name, image in zip(names, members, strict=True)],
                       list(map(port_addresses, ports)), design)
    inputs, constants, relayed = (tuple(rows.values()) for rows in reads.values())
    return Launch(names, code, tuple(ports), inputs, tuple(outputs), constants, relayed, tuple(kept.values()),
                  values=tuple((*call.arguments, *call.results) for call in calls))


def _addresses(calls, members, fixed, base, whole=False, ranges=None):
    """Return the address of each port of each image of a launch, with the pieces side by side from BASE but for the FIXED
    ones. An image alone at its own base keeps its addresses, gaps too, if it has no such piece and is not to be WHOLE.
    RANGES, {piece: bytes}, come first, and the tiles that they name go there."""
    if len(calls) == 1 and not ranges:
        abi, still = members[0].abi, fixed[0]
        if not still and not whole and base == abi["geometry"]["input_base"]:
            return [port_addresses(abi)]
        # It may read a tensor in two layouts, so each piece has its own place.
        ports, addresses = [*abi["inputs"], *abi["outputs"]], {}
        for start, size, piece in _pieces(abi):
            place, _ = still.get(start, (base, None))
            addresses.update((i, place + ports[i]["address"] - start) for i in piece)
            base += 0 if start in still else _whole(size)
        return [[addresses[i] for i in range(len(ports))]]
    places, found = _Places(base, ranges), []
    for call, image, still in zip(calls, members, fixed, strict=True):
        found.append(places.add(call, image, fixed=still))
        if found[-1] is None:
            raise ValueError(f"image {symbol(call)} needs a tensor of the launch in another place")
    return found


def _tool(name):
    if (tools := str(data_root() / "tools")) not in sys.path:
        sys.path.insert(0, tools)
    return import_module(name)
