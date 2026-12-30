"""Experimental post-placement packing of constant refills with a near-duplicate suffix."""
from collections import defaultdict
from struct import iter_unpack, pack

from .launch_link import VMEM_BUS_BASE, VMEM_BYTES, _tool, _walk

PAGE = 2048


def _match(slabs):
    # Search tile boundaries, then extend the best suffix a page at a time.
    first = slabs[0]
    if len(first) < 2 * PAGE or len(first) % PAGE:
        return None

    def misses(back, n):
        return sum(x != y for x, y in zip(first[-n:], first[-n-back:-back]))

    back = min(range(PAGE, len(first), PAGE // 2), key=lambda d: misses(d, PAGE))
    length = 0
    while length + PAGE <= min(back, len(first) - back) and misses(back, length + PAGE) * 16 <= length + PAGE:
        length += PAGE
    if not length:
        return None
    patches = [[(j, y) for j, (x, y) in enumerate(zip(s[-length-back:-back], s[-length:])) if x != y] for s in slabs]
    size = (max(map(len, patches)) + 63) // 64 * 256
    if not size or size > PAGE or size * 4 > length:
        return None
    return length, back, size, patches


def _stream(enc, calls):
    """Recognize the complete two-pass constant load ending with a four-channel drain."""
    def advance(r, n):
        return enc("ADDI", rd=r, rs1=r, immediate=n)

    waits = [enc("DMA_WAIT_ANY", channel=i) for i in range(4)]
    for host, local in ((2, 4), (3, 5)):
        if host == 3:
            yield advance(6, 8)
        for channel, wait in enumerate(waits):
            yield wait
            yield enc("DMA_LOAD_ANY", local_address_register=local, channel=channel,
                      host_address_register=host, size_register=1)
            yield advance(local, 16)
            if channel == 3:
                yield calls.aimed(enc("BNE", rs1=local, rs2=6, immediate_4_1=0, immediate_10_5=0,
                                      immediate_11=0, immediate_12=0), -15)
            yield advance(host, 64)
    yield from waits


def _restore(enc, calls, dst, total, scratch, length, back, size):
    """Stage corrections before overwriting them. A record holds the VMEM byte address above the value."""
    def add(rd, rs, n):
        return enc("ADDI", rd=rd, rs1=rs, immediate=n & 4095)

    def li(r, n):
        return [enc("LUI", rd=r, upper_immediate=(n + 2048) >> 12), add(r, r, n)]

    def again(r, s, distance):
        return calls.aimed(enc("BNE", rs1=r, rs2=s, immediate_4_1=0, immediate_10_5=0,
                               immediate_11=0, immediate_12=0), distance)

    def copy():
        return [enc("DMA_LOAD_ANY", local_address_register=4, channel=0, host_address_register=5, size_register=1),
                enc("DMA_WAIT_ANY", channel=0)]

    end = dst + total
    tail = end - length
    bus = VMEM_BUS_BASE
    words = [*li(1, size), *li(4, scratch // 4), *li(5, bus + tail), *copy(),
             *li(1, PAGE), *li(4, tail // 4), *li(5, bus + tail - back), *li(6, end // 4),
             *copy(), add(4, 4, PAGE // 4), add(5, 5, 1024), again(4, 6, -4), add(5, 5, 1024),
             *li(1, scratch), *li(4, scratch + size),
             enc("LW", rd=5, rs1=1, immediate=0), enc("DELAY", cycles=4),
             enc("SRLI", rd=6, rs1=5, shift=8), enc("SB", rs1=6, rs2=5, immediate_low=0, immediate_high=0),
             add(1, 1, 4), again(1, 4, -5), calls.NOP,
             *li(1, length - size), enc("ADD", rd=2, rs1=2, rs2=1), enc("ADD", rd=3, rs1=3, rs2=1),
             *li(4, end // 4), add(5, 4, 8), add(6, 5, 0), add(1, 0, 32)]
    return [*li(6, (tail + size) // 4)], words


def inspect_launch(code, members, design, base, limit):
    """Collect exact dynamic refills and all resident readers before changing any constant."""
    from merlin.contracts import isa
    calls = _tool("transfer_calls")
    pattern = list(_stream(lambda op, **kw: isa.encode(design.isa["instructions"], op, kw), calls))
    words = [w for w, in iter_unpack("<I", code)]
    starts = {i for i, w in enumerate(words) if w == pattern[0] and words[i:i+len(pattern)] == pattern}
    for pc, w in enumerate(words):
        if w & 127 in (99, 111):
            target = pc + calls._distance(w)
            starts = {i for i in starts if i <= pc < i+len(pattern) or
                      (pc != i - 1 and not i < target < i+len(pattern))}
    spots, used, readers = defaultdict(list), set(), defaultdict(set)
    offset = 0
    for index, (_, original, abi) in enumerate(members):
        modes = _tool("check_delay_floors").decode_image(design, original)
        end = next(i for i, (op, _) in enumerate(modes) if op == "ECALL")
        moved = bytearray(code[4*offset:4*(offset + len(modes))])
        moved[4*(end-1):4*(end+1)] = original[4*(end-1):4*(end+1)]
        pending = {}

        def visit(pc, regs, name):
            at = offset + pc
            op, row = modes[pc]
            address = regs[row["host_address_register"]][0]
            if address is None:
                raise ValueError("unknown transfer address")
            count = regs[row["size_register"]][0]
            if name != op or not 0 < count < 8192 or count % 32:
                raise ValueError("inconsistent DMA during the packing walk")
            if VMEM_BUS_BASE <= address < VMEM_BUS_BASE + VMEM_BYTES:
                used.add((address - VMEM_BUS_BASE, address - VMEM_BUS_BASE + count))
            if address < limit and address + count > base:
                if op != "DMA_LOAD_ANY" or count != 32 or address % 32 or not base <= address < address + count <= limit:
                    raise ValueError("unexpected resident access")
                readers[address // PAGE].add(at)
            i = at - 1
            if i not in starts:
                return
            if pending.get(i):
                pending[i] -= 1
                return
            n, src, upper, local, second, stop = [regs[k][0] for k in range(1, 7)]
            if (n, upper, second) != (32, src + 32, local + 8) or stop <= local or (stop - local) % 64:
                raise ValueError("unexpected constant loop geometry")
            size = (stop - local) * 4
            pending[i] = size // 256 - 1
            spots[i].append((src, local*4, size))
        _walk(bytes(moved), abi, design, used.add, unmoved=original, visit_dma=visit)
        if any(pending.values()):
            raise ValueError("incomplete constant stream")
        offset += len(modes) - (2 if end+1 == len(modes) and index+1 < len(members) else 0)
    if None in used or offset*4 != len(code):
        raise ValueError("unknown VMEM use or member boundary")
    return dict(spots=dict(spots), readers=dict(readers), high=max(end for _, end in used), width=len(pattern))


def pack_launch(code, design, base, resident, info, exclusive):
    """Modify a private resident copy only at pages exclusive to one stream of this launch."""
    from merlin.contracts import isa
    def enc(op, **kw):
        return isa.encode(design.isa["instructions"], op, kw)

    calls = _tool("transfer_calls")
    words = [w for w, in iter_unpack("<I", code)]
    scratch = VMEM_BYTES - PAGE
    changes, edits, report = [], {}, []
    if info["high"] > scratch or any(w & 127 == 23 for w in words):
        return code, []
    for pc, events in info["spots"].items():
        _, dst, total = events[0]
        addresses = sorted(a for a, _, _ in events)
        if (dst % 32 or dst + total > scratch or total % PAGE or
                any(a + total > b for a, b in zip(addresses, addresses[1:])) or
                any((d, n) != (dst, total) or a % PAGE or not base <= a < a+n <= base+len(resident)
                    for a, d, n in events)):
            continue
        slabs = [resident[a-base:a-base+total] for a, _, _ in events]
        match = _match(slabs)
        if not match:
            continue
        length, back, size, patches = match
        pages = [(a+total-length)//PAGE for a, _, _ in events]
        if not all(
                p in exclusive and info["readers"][p] <= set(range(pc, pc+info["width"]))
                for start in pages for p in range(start, start+length//PAGE)):
            continue
        before, after = _restore(enc, calls, dst, total, scratch, length, back, size)
        if pc in edits or pc + info["width"] in edits:
            continue
        if len(words) + sum(map(len, edits.values())) + len(before) + len(after) > 32768:
            continue
        edits[pc] = before
        edits[pc+info["width"]] = after
        start = dst + total - length
        for (a, _, _), slab, diff in zip(events, slabs, patches, strict=True):
            padded = diff + [(0, slab[-length])] * (size//4 - len(diff))
            records = b"".join(pack("<I", (start+j) << 8 | value) for j, value in padded)
            pos = a-base+total-length
            changes.append((pos, records+bytes(length-size)))
        report.append(dict(pc=pc, dst=dst, total=total, length=length, back=back, size=size,
                           sources=[a for a, _, _ in events], counts=list(map(len, patches))))
    if not edits:
        return code, []

    # Branch destinations that entered the stream must also execute the new loop bound.
    def moved(pc):
        return pc + sum(len(v) for k, v in edits.items() if k < pc)

    out = []
    for pc, word in enumerate(words):
        out.extend(edits.get(pc, ()))
        if word & 127 in (99, 111):
            target = pc + calls._distance(word)
            word = calls.aimed(word, moved(target)-len(out))
        out.append(word)
    result = pack(f"<{len(out)}I", *out)
    order = _tool("check_dma_ring").check_binary(result)
    if order["status"] != "PASS":
        raise ValueError(order)
    _tool("check_delay_floors").require_floors(design, result)
    for pos, payload in changes:
        resident[pos:pos+len(payload)] = payload
    return result, report


def pack_program(launches, base, resident, design):
    """Pack a placed program, keeping the input bytes as the qualification reference.

    Each launch provides the joined binary and the original members supplied to join_images.
    Reserve scratch across all launches, including memory only reached through the bus.
    """
    launches = list(launches)
    original = [code for code, _ in launches]
    analyses = [inspect_launch(code, members, design, base, base + len(resident)) for code, members in launches]
    if any(info["high"] > VMEM_BYTES - PAGE for info in analyses):
        return original, resident, []
    owners = defaultdict(set)
    for i, info in enumerate(analyses):
        for page in info["readers"]:
            owners[page].add(i)
    packed = bytearray(resident)
    images, sites = [], []
    for i, (code, info) in enumerate(zip(original, analyses, strict=True)):
        exclusive = {page for page in info["readers"] if len(owners[page]) == 1}
        image, rows = pack_launch(code, design, base, packed, info, exclusive)
        images.append(image)
        sites.extend(dict(row, launch=i) for row in rows)
    return images, bytes(packed), sites
