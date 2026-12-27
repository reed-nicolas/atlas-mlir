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
WALK_WORDS = 1 << 24  # The most words that an image may execute, 34 seconds of walking.
WINDOW = MemoryRegion("vmem", VMEM_BUS_BASE, VMEM_BYTES, "atlas", "penguin_model.py")  # As a DMA reaches it over the bus.
# Where the place of a port comes from, see `place_launches`. None is a place in DRAM beside the launch's other tensors.
LOADED, RELAYED, KEPT, WAITING = "loaded", "relayed", "kept", "waiting"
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
    kept: tuple = ()  # The ports of the tiles that stay in VMEM, one for each place.
    whole: tuple = ()  # The tiles that the exactness check compares at its end, see `check_kept`.
    loads: tuple = ()  # The (address in DRAM, place in WINDOW, bytes) of each tile that it loads before its images.

    @property
    def stored(self):
        kept = {(port["address"], port["bytes"]) for port in self.kept}
        return [port for abi in self.ports for port in abi["outputs"] if (port["address"], port["bytes"]) not in kept]

    @property
    def record(self):
        """What a verifier needs to join the images again and compare the bytes."""
        return dict(images=list(self.symbols), addresses=list(map(port_addresses, self.ports)),
                    reached=[[i for i, port in enumerate([*abi["inputs"], *abi["outputs"]]) if "reached" in port]
                             for abi in self.ports],
                    loads=[list(row) for row in self.loads], sha256=sha256(self.code).hexdigest())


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

    def __init__(self, end=0):
        self.end, self.pieces, self.places = end, {}, {}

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


def _relayed(groups, images, moves, constants=frozenset(), join=None):
    """Return the (call, port number) pairs that can read a tensor where an earlier launch stored it, the last such
    launch of each value, the ranges that each launch stores for the loops of later ones, {launch: {piece: bytes}}, and
    the tensors that wait in their ports for JOIN, the host step after the last launch, which alone reads them.

    That needs one form on both sides. A port of its own is read at its place, and one LUI without an ADDI reaches only a
    multiple of a slot. A loop's range is read where its tiles lie in one stored piece at its distances. Else one
    launch must be able to store them side by side, and no launch before may read one of them elsewhere. A launch that
    cannot move may lie on any place, so no relay goes past it.
    """
    stored, reads, last, ranges, stuck, final = {}, set(), {}, {}, -1, -1

    def reserve(piece, size, whole):
        """Whether the tiles of PIECE lie as this range, or the launch that stores them all can store them so."""
        (number, *others), values = {stored[value][0] for value, _ in piece}, {value for value, _ in piece}
        held = ranges.setdefault(number, {})
        (_, begin), *more = {(stored[value][3], stored[value][2] - offset) for value, offset in piece}
        if piece in held or not more and not (whole and begin % SLOT_BYTES):
            return True
        if (others or len(values) < len(piece) or values & last.keys()
                or any(value in values for other in held for value, _ in other)):
            return False
        places = _Places()
        for other, room in (*held.items(), (piece, size)):
            places.reserve(other, room)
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
        for call, abi, _ in rows:
            relayed = {i: value for i, value in enumerate(call.arguments) if value in stored and value not in copied}
            reads.update((call, i) for i in relayed)
            last.update(dict.fromkeys(relayed.values(), number))
            values, ports = [*call.arguments, *call.results], [*abi["inputs"], *abi["outputs"]]
            # A launch that moves has its pieces at whole slots.
            stored.update((values[i], (number, _form(ports[i]), ports[i]["address"] - (0 if stays else start), (call, start)))
                          for start, _, members in _pieces(abi) for i in members if i >= len(abi["inputs"]))
    # Those of the last launch wait without a place of their own, since no launch follows it.
    waiting = {value for value in (join.arguments if join else ()) if value in stored
               and stuck <= stored[value][0] < final and all(use.operation is join for use in value.uses)}
    last.update(dict.fromkeys(waiting, final))
    return reads, last, ranges, waiting


def place_launches(groups, images, moves, constants=frozenset(), end=0, join=None, capacity=0, design=None):
    """Return {(call, port number): (address, source)} for each port of the launches, and the first byte of the constants.

    This table alone says where a tile lies. The first rule that fits a piece of an image gives its place:

    LOADED   It holds only CONSTANTS and the image can move. The loader writes it once below END, and every launch that
             reads the same tiles in the same layouts reads them there.
    KEPT     Only images make and read its tensors, and VMEM has room. They stay there until their last reader is through,
             also over the end of a launch. With the program room that is left of CAPACITY, a launch also loads a tile there
             itself, see `kept_tiles`. The table then has the tile's place in DRAM at (first call of the launch, tensor).
    RELAYED  An earlier launch stored it, and this one can read it there. It keeps its place until its last reader is
             through, and until then no launch puts another tensor there.
    WAITING  As None, for a result that only JOIN reads, the host step after the last launch. No later launch touches it.
    None     It lies beside the launch's other tensors in DRAM. The host or an image of the launch writes it.

    Places only move up, so a program can need more memory than with copies.
    """
    launches, slots, size = _launches(groups, images), {}, 0
    for call, image in [row for _, calls, members in launches for row in zip(calls, members, strict=True)]:
        for _, room, _, key in _constants(call, image, constants, moves):
            if key not in slots:
                slots[key] = size
                size += _whole(room)
    first, (reads, last, ranges, waiting) = end - size, _relayed(groups, images, moves, constants, join)
    room = {number: _room(capacity - sum(len(image.code) for image in members), design)
            for number, _, members in launches if capacity}
    held = kept_tiles(groups, images, moves, constants, room=room)
    live, table, there = {}, {}, {value for _, calls, _ in launches for call in calls for value in call.results}
    for number, calls, members in launches:
        live = {value: span for value, span in live.items() if last[value] >= number}
        fixed = [{start: (first + slots[key], LOADED) for start, *_, key in _constants(call, image, constants, moves)}
                 | {start: (live[value][0] - offset, RELAYED) for start, value, offset in _read_in_place(call, image, reads)
                    if value in live}
                 | {start: (place, KEPT) for start, place in held.get(call, {}).items()}
                 for call, image in zip(calls, members, strict=True)]
        base, loads = members[0].abi["geometry"]["input_base"], {}
        for call, image in zip(calls, members, strict=True):
            homes = {i: first + slots[key] + image.abi["inputs"][i]["address"] - start
                     for start, _, piece, key in _constants(call, image, constants, moves) for i in piece}
            for i in (i for start, _, piece in _pieces(image.abi) if start in held.get(call, {}) for i in piece):
                if i < len(call.arguments) and (value := call.arguments[i]) not in there:
                    there.add(value)
                    if i in homes:
                        table[calls[0], value] = homes[i], LOADED
                    else:
                        loads[value] = _whole(image.abi["inputs"][i]["bytes"])
        lead = sum(loads.values())  # These places come first.
        # Only pieces at whole slots serve every reader, so one image alone does not keep its addresses for a relay.
        whole = moves[symbol(calls[0])][0] is not None and any(value in last for call in calls for value in call.results)
        sources = [{i: still.get(start, (0, None))[1] for start, _, piece in _pieces(image.abi) for i in piece}
                   for image, still in zip(members, fixed, strict=True)]
        while True:
            placed = _addresses(calls, members, fixed, base + lead, whole, ranges.get(number))
            spans = sorted([(base, base + lead)] * bool(lead) + [
                (at, at + port["bytes"]) for image, places, source in zip(members, placed, sources, strict=True)
                for i, (at, port) in enumerate(zip(
                    places, [*image.abi["inputs"], *image.abi["outputs"]], strict=True)) if source[i] is None])
            starts, stops = [start for start, _ in spans], [*accumulate((stop for _, stop in spans), max)]
            # A tensor meets a span if one that starts before the tensor's end stops after its begin.
            taken = [end for begin, end in live.values() if (n := bisect_left(starts, end)) and stops[n - 1] > begin]
            if not taken:
                break
            base = _whole(max(taken))
        if end and any(stop > first for _, stop in spans):
            raise ValueError(f"a launch needs more than the device memory beside {size} bytes of constants")
        table.update(((calls[0], value), (at, None)) for value, at in zip(loads, accumulate(loads.values(), initial=base)))
        for call, image, places, source in zip(calls, members, placed, sources, strict=True):
            table.update(((call, i), (at, WAITING if value in waiting else source[i]))
                         for i, (value, at) in enumerate(zip([*call.arguments, *call.results], places, strict=True)))
            live.update((value, (at, at + port["bytes"])) for i, (value, port, at) in enumerate(zip(
                call.results, image.abi["outputs"], places[len(call.arguments):], strict=True), len(call.arguments))
                if value in last and source[i] != KEPT)
    return table, first


def _launches(groups, images):
    """Return (number, calls, images) for each launch."""
    return [(number, calls, [images[symbol(call)][0] for call in calls])
            for number, calls in enumerate(groups) if symbol(calls[0]) in images]


def kept_tiles(groups, images, moves, constants=frozenset(), odd=None, room=None):
    """Return {call: {address in the image: place in WINDOW}} of the pieces whose tensors stay in VMEM.

    Pieces that share a tensor move together, over all launches. A tensor has its place from the image that stores it to the
    last one that reads it, and no other tensor lies there meanwhile. Pieces that move the most bytes for their room and for
    the root of their time come first, and those without room stay in DRAM. No tile is on a byte while an image runs that may
    use this byte itself. Each launch still stores a piece in DRAM, since its record has to name an output.

    One LUI without an ADDI states only whole slots. With ODD, a piece that finds none can also start in the middle of a slot,
    and ODD takes the ports that need an ADDI for that, by image.

    ROOM has the number of tiles that each launch can load itself. A tile that no image makes can then stay too, from the
    begin of the first launch that reads it, if this one reads it twice or more. These find their places last.
    """
    # TAKEN has the places that are in use at each image, and LEFT the number of pieces that each launch stores in DRAM.
    launches, pieces, users, taken, left = _launches(groups, images), [], {}, [], Counter()
    launched, heads = {call for _, calls, _ in launches for call in calls}, []
    for number, calls, members in launches:
        heads += [(len(heads), number)] * len(calls)
        for call, image in zip(calls, members, strict=True):
            values, ports = [*call.arguments, *call.results], [*image.abi["inputs"], *image.abi["outputs"]]
            loaded = {start for start, *_ in _constants(call, image, constants, moves)}
            for start, _, piece in _pieces(image.abi):
                if start not in loaded or room:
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
                good &= tile == [place, port["bytes"], _form(port)] and (
                    value.owner not in launched or {use.operation for use in value.uses} <= launched)
                for other, inner in users[value]:
                    if other not in at:
                        at[other] = place - inner
                        todo.append(other)
        seen |= at.keys()
        low, loads = min(at.values()), Counter()
        for value in [value for value in tiles if value.owner not in launched]:
            *tile, begin, end = tiles[value]
            head, number = heads[begin]
            good &= bool(room) and sum(heads[pieces[n][3]][0] == head for n, _ in users[value]) > 1
            tiles[value], moved = (*tile, head, end), moved - tile[1]
            loads[number] += 1
        rows = [(place - low, size, begin, end) for place, size, _, begin, end in tiles.values()]
        if good and moved and not any(
                one < two + size and two < one + room and begin <= until and since <= end
                for (one, room, begin, end), (two, size, since, until) in combinations(rows, 2)):
            top = max(place + size for place, size, *_ in rows)
            time = max(end for *_, end in rows) - min(begin for *_, begin, _ in rows) + 1
            # Counted on three large programs, neither the whole time nor no time keeps more traffic in VMEM than its root.
            pools.append((not loads, moved / _whole(top) / time ** .5, top, loads,
                          [(place - low, *port) for place, *port in bare], rows, [(*pieces[n][:3], place - low) for n, place in at.items()]))
    held = {}
    for *_, top, loads, bare, rows, places in sorted(pools, key=lambda pool: pool[:2], reverse=True):
        if any(room[number] < count for number, count in loads.items()):
            continue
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
        if fits and all(left[number] > count for number, count in stored.items()):
            left -= stored
            for number, count in loads.items():
                room[number] -= count
            for name, piece in far:
                odd.setdefault(name, set()).update(piece)
            for place, size, begin, end in rows:
                for used in taken[begin:end + 1]:
                    used.append((base + place, size))
            for call, start, _, place in places:
                held.setdefault(call, {})[start] = base + place
    return held


def check_kept(groups, images, table, moves):
    """Refuse the TABLE of `place_launches` if, from the image that stores a tile to the last one that reads it, an image may
    use one of its bytes itself or another tile takes one. Return {launch: ((address in VMEM, bytes, whether a later launch
    reads it), ...)}, the tiles to compare when the launch ends. A tile behind its last reader is among them only if no other
    tile and no image's own code, which counts even if it only reads, has come to its bytes since."""
    launches, lives, left, whole = _launches(groups, images), {}, {}, []
    calls = [call for _, group, _ in launches for call in group]
    heads = [group[0] for _, group, _ in launches for _ in group]
    for now, call in enumerate(calls):
        abi = images[symbol(call)][0].abi
        for i, (value, port) in enumerate(zip([*call.arguments, *call.results], [*abi["inputs"], *abi["outputs"]], strict=True)):
            place, source = table[call, i]
            if source == KEPT:
                # A tile that the launch loads is there before its first image.
                begin = heads.index(heads[now]) if (heads[now], value) in table else now
                lives.setdefault((value, place - WINDOW.base, port["bytes"]), [begin, now])[1] = now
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


def launch_groups(calls, images, capacity, design, moves=None, constants=frozenset(), stay=None):
    """Keep each host call alone and fill launches with adjacent images up to CAPACITY bytes of program.

    An image that needs a tensor of the launch in another layout or in another range starts the next one, since the host
    carries it there. One that reads the same tensor in two layouts or places runs alone, where each port has a place
    of its own. One whose addresses cannot be followed runs alone and keeps them. The loops of a launch, which alone run
    long, stay below the cycles that a launch may take. MOVES takes what `_can_move` returns for each image. One of
    CONSTANTS ends no launch, since each of its layouts has a place of its own, and neither does a tile that STAY of
    `kept_tiles` has.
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
        bare, _ = moves[name]
        own = _constants(call, image, constants, moves)
        fixed = {start: (0, LOADED) for start, *_ in own} | {start: (0, KEPT) for start in (stay or {}).get(call, ())}
        held = {i for start, _, piece in _pieces(image.abi) if start in fixed for i in piece}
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


def fill_launches(calls, images, capacity, design, moves, constants=frozenset()):
    """Return the launches of `launch_groups`, filled once more, since a tile that stays in VMEM ends none.

    Other launches can keep other tiles, so the new ones count only if their own tiles lead to them again, and if they are not
    more. On chip, where CAPACITY is 0, no tile stays in VMEM.
    """
    filled = lambda stay=None: launch_groups(calls, images, capacity, design, moves, constants, stay)
    groups = filled()
    if not capacity:
        return groups
    again = filled(kept_tiles(groups, images, moves, constants))
    fits = groups != again and len(again) <= len(groups) and again == filled(kept_tiles(again, images, moves, constants))
    return again if fits else groups


def fill_half_slots(groups, calls, images, capacity, design, moves, constants=frozenset()):
    """Return the launches and IMAGES with the ADDIs that let more tiles stay in VMEM, if that takes no launch more than GROUPS
    of `fill_launches`."""
    kept_tiles(groups, images, moves, constants, odd := {})
    made = {name: reach(images[name][0], ports, design) for name, ports in odd.items()}
    ready = images | {name: (image, images[name][1]) for name, image in made.items() if len(image.code) <= capacity}
    moved = {name: row for name, row in moves.items() if name not in odd}
    again = fill_launches(calls, ready, capacity, design, moved, constants)
    if len(again) > len(groups):
        return groups, images
    moves.update(moved)
    return again, ready


def _can_move(name, image, design):
    """Return the ports and ranges that a LUI without an ADDI reaches, or None if the image cannot move, and the (start, end)
    of the bytes of VMEM that the image may use itself."""
    memory, pieces = design.software["configuration"], [(start, start + size) for start, size, _ in _pieces(image.abi)]
    size = memory["vmem_banks"] * memory["vmem_bank_bytes"]
    if size != WINDOW.capacity_bytes:
        raise RuntimeError(f"the design has {size} bytes of VMEM, and the exactness model {WINDOW.capacity_bytes}")
    constants, bare, spans, own = {}, set(), set(), []
    try:
        for constant, address in _walk(image.code, image.abi, design, spans):
            (word, *low), value = constant
            start = next((start for start, end in pieces if start <= address < end), None)
            if start is None or constants.setdefault(constant, start) != start:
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


def odd_inputs(calls, images):
    """Return {image: the inputs that it reads alone, though some loop has them in a range where one LUI does not reach}."""
    odd, alone, found = set(), [], {}
    for call in calls:
        if symbol(call) in images:
            abi, values = images[symbol(call)][0].abi, [*call.arguments, *call.results]
            ports = [*abi["inputs"], *abi["outputs"]]
            for start, _, members in _pieces(abi):
                odd.update(values[i] for i in members if (ports[i]["address"] - start) % SLOT_BYTES)
                alone += [(symbol(call), i, values[i]) for i in members if len(members) == 1 and i < len(call.arguments)]
    for name, i, value in alone:
        if value in odd:
            found.setdefault(name, set()).add(i)
    return found


def reach(image, numbers, design):
    """Return IMAGE with an ADDI behind each LUI that alone states the address of a port in NUMBERS, so that these ports can lie
    at any place.

    A port whose LUI also serves another one, or has no place for an ADDI behind it, stays as it is, and so does an image
    that cannot move, or whose branches would not reach their targets past the new words. The other ports are marked as
    reached, so that a verifier can add the same words.
    """
    transfer, checker, users = _tool("transfer_calls"), _tool("check_delay_floors"), {}
    words, ports = [word for word, in struct.iter_unpack("<I", image.code)], [*image.abi["inputs"], *image.abi["outputs"]]
    port = _ports([(p["address"], p["bytes"], i) for i, p in enumerate(ports)])
    try:
        for (stated, _), address in _walk(image.code, image.abi, design):
            users.setdefault(stated, set()).add(port(address, 1))
    except ValueError:
        return image
    # A scalar load takes the only port that writes a register in the third cycle behind it, so no ADDI may come there.
    barred = {pc + n for pc, (name, _) in enumerate(checker.decode_image(design, image.code)) for n in (1, 2)
              if name in checker._SCALAR_LOADS or n == 1 and name in _BRANCHES}
    single = {stated[0]: used for stated, used in users.items() if len(stated) == 1}
    fixed = {row for pc, used in single.items() if len(used) > 1 or pc in barred for row in used}
    lone = {pc: row[2] for pc, (row, *_) in single.items() if row and row not in fixed and row[2] in numbers}
    bare, code = sorted(lone), []
    for pc, word in enumerate(words):
        if word & 0x7F in (0x63, 0x6F):  # A branch goes past the new words between it and its target.
            to = pc + transfer.distance(word)
            try:
                word = transfer.aimed(word, to + bisect_left(bare, to) - pc - bisect_left(bare, pc))
            except ValueError:
                return image
        code += [word, transfer.NOP | (word & 0xF80) | (word & 0xF80) << 8] if pc in lone else [word]
    marked = [dict(p, reached=True) if i in lone.values() else p for i, p in enumerate(ports)]
    abi = dict(image.abi, inputs=marked[:(count := len(image.abi["inputs"]))], outputs=marked[count:])
    return replace(image, code=struct.pack(f"<{len(code)}I", *code), abi=abi)


def _walk(code, abi, design, spans=None):
    """Run the scalar words of an image, and return (constant, address) for each DMA that it executes, in order. SPANS
    takes the VMEM bytes of each access, and None for one that the walk does not know.

    CONSTANT is the LUI and ADDI words that the address starts from, and their value. A register holds its value, this
    constant if it is a DRAM address, and whether nothing has read it since its LUI, so that an ADDI still completes it.
    A branch on data runs both ways up to the word where they meet, without a DMA, and only what both agree on is known.
    """
    checker = _tool("check_delay_floors")
    # A call of a transfer routine runs the routine in its place.
    flat, origin = _tool("transfer_calls").written_out([word for word, in struct.iter_unpack("<I", code)])
    code = struct.pack(f"<{len(flat)}I", *flat)
    decoded = checker.decode_image(design, code)
    targets = checker.branch_targets(decoded, code)
    if (halts := [name for name, _ in decoded].count("ECALL")) != 1:
        raise ValueError(f"the image has {halts} ECALL words and not one")
    base, nothing = abi["geometry"]["input_base"], (None, (), False)
    registers, found, pc, later, before = {0: (0, (), False)}, [], 0, None, 0
    seen, other = None, None  # The registers at each word of the first way, and the state in which the second one starts.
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
    port = _ports(moves)
    for constant, value in _walk(code, abi, design):
        word = constant[0][0]
        if (found := port(value, 1)) is None:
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


def moved_transfers(transfers, moves):
    """Return the DMAs that an image ran as (operation, address, VMEM address, bytes) at its launch addresses."""
    port, moved = _ports(moves), []
    for row in transfers:
        address, size = row["addr"], row["bytes"]
        if (found := port(address, size)) is None:
            raise ValueError(f"a DMA of {size} bytes at {address:#x} leaves its port")
        moved.append((row["op"], found[2] + address - found[0], row["vmem"], size))
    return moved


def port_moves(abi, addresses):
    """Return (address, bytes, new address) for each port of an image that moves to ADDRESSES."""
    ports = [port for role in ("inputs", "outputs") for port in abi[role]]
    return [(port["address"], port["bytes"], address) for port, address in zip(ports, addresses, strict=True)]


def _loader(loads, design):
    """Return the image, as `join_images` takes it, that does LOADS, (address in DRAM, place in WINDOW, bytes) each."""
    from merlin.contracts import isa

    unit, words = design.memory("vmem")["address_unit"]["bytes"], [("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0))]
    for address, place, size in loads:
        for register, number in (1, address), (2, (place - WINDOW.base) // unit), (3, size):
            words += [("LUI", dict(rd=register, upper_immediate=number + 0x800 >> 12 & 0xFFFFF)),
                      ("ADDI", dict(rd=register, rs1=register, immediate=number & 0xFFF))]
        words += [("DMA_LOAD_ANY", dict(host_address_register=1, local_address_register=2, size_register=3, channel=0)),
                  ("DMA_WAIT_ANY", dict(channel=0))]
    words += [("CSRRW", dict(rd=0, rs1=3, csr=COMPLETION_CSR)), ("ECALL", {})]
    code = struct.pack(f"<{len(words)}I", *(isa.encode(design.isa["instructions"], *word) for word in words))
    ports = [dict(address=address, bytes=size) for address, _, size in loads]
    base = min(port["address"] for port in ports) // SLOT_BYTES * SLOT_BYTES
    abi = dict(geometry=dict(input_base=base), inputs=ports, outputs=[])
    return "of the loads", _tool("call_blocks").call_blocks(design, code)[0], abi


def _room(capacity, design):
    """Return how many tiles a launch can load with CAPACITY bytes of program."""
    one, two = (len(_loader([(WINDOW.end, WINDOW.base, SLOT_BYTES)] * count, design)[1]) for count in (1, 2))
    return max(0, (capacity - one) // (two - one) + 1)


def join_images(images, addresses, design, loads=()):
    """Join IMAGES, (name, code, ABI) in order, with their ports at ADDRESSES. One image that stays keeps its words. The
    program does LOADS, (address in DRAM, place in WINDOW, bytes) each, before the first image."""
    from merlin.contracts import isa

    if loads:
        images, addresses = [_loader(loads, design), *images], [[address for address, *_ in loads], *addresses]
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
        # An image finds other values in the registers than when it runs alone, once the launch has loaded tiles.
        flat, _ = _tool("transfer_calls").written_out(words)
        if loads and (unset := _tool("call_blocks")._Program(design, struct.pack(f"<{len(flat)}I", *flat)).live()[0] - {0}):
            raise ValueError(f"image {name} reads register {min(unset)}, which it has not set")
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


def link_launch(calls, images, design, table):
    """Join the images of adjacent calls, with each port where the TABLE of `place_launches` has it.

    A port that is not in the table stays at its address in the image.
    """
    names, members = tuple(map(symbol, calls)), [images[symbol(call)][0] for call in calls]
    taken, ports, outputs, kept, loads = {}, [], [], {}, {}
    reads = {source: {} for source in (None, LOADED, RELAYED)}
    for call, image in zip(calls, members, strict=True):
        abi = {}
        for role, values, start in ("inputs", call.arguments, 0), ("outputs", call.results, len(call.arguments)):
            places = [table.get((call, start + i), (port["address"], None)) for i, port in enumerate(image.abi[role])]
            abi[role] = [dict(port, address=address) for port, (address, _) in zip(image.abi[role], places, strict=True)]
            for value, port, (address, source) in zip(values, abi[role], places, strict=True):
                if source == KEPT:
                    if role == "outputs" and any(
                            table.get((use.operation, use.index)) != (address, KEPT) for use in value.uses):
                        raise ValueError(f"image {symbol(call)}: the host or a later launch reads a tile that stays in VMEM")
                    kept[address, port["bytes"]] = port
                    if (calls[0], value) in table:
                        at, source = table[calls[0], value]
                        reads[source].setdefault(at, (value, dict(port, address=at)))
                        loads[at] = at, address, port["bytes"]
                elif role == "inputs" and value.owner not in calls:
                    reads[source].setdefault(address, (value, port))
                elif role == "outputs" and any(use.operation not in calls and table.get(
                        (use.operation, use.index), (0, None))[1] != RELAYED for use in value.uses):
                    outputs.append((value, port))
        if len(calls) > 1 or port_addresses(abi) != port_addresses(image.abi):
            for i, (value, port) in enumerate(zip(
                    [*call.arguments, *call.results], [*abi["inputs"], *abi["outputs"]], strict=True)):
                # A place in WINDOW can serve one tensor after another, but not two of one image.
                user = call if table.get((call, i), (0, None))[1] == KEPT else None
                taken.setdefault(user, {})[value, port["address"]] = port["bytes"]
        ports.append(abi)
    spans = [sorted((address, size) for (_, address), size in rows.items()) for rows in taken.values()]
    if any(start + size > after for rows in spans for (start, size), (after, _) in zip(rows, rows[1:])):
        raise ValueError("two tensors of a launch overlap")
    code = join_images([(name, image.code, image.abi) for name, image in zip(names, members, strict=True)],
                       list(map(port_addresses, ports)), design, tuple(loads.values()))
    inputs, constants, relayed = (tuple(rows.values()) for rows in reads.values())
    return Launch(names, code, tuple(ports), inputs, tuple(outputs), constants, relayed, tuple(kept.values()),
                  loads=tuple(loads.values()))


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
    places, found = _Places(base), []
    for piece, size in (ranges or {}).items():
        places.reserve(piece, size)
    for call, image, still in zip(calls, members, fixed, strict=True):
        found.append(places.add(call, image, fixed=still))
        if found[-1] is None:
            raise ValueError(f"image {symbol(call)} needs a tensor of the launch in another place")
    return found


def _tool(name):
    if (tools := str(data_root() / "tools")) not in sys.path:
        sys.path.insert(0, tools)
    return import_module(name)
