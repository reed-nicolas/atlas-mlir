"""Replace profitable placed line loads with a synchronous, generation-checked host copy."""
from hashlib import sha256
import struct

from .launch_link import KEPT, SLOT_BYTES, VMEM_BYTES, _tool, _walk

BANK = VMEM_BYTES // 6

# A 200 MHz link saved 314270 cycles for 565248 bytes with serial vector stores.
# Round down to half a cycle per byte and charge for synchronization.
def gain(size):
    return size // 2 - 4096


def _pages(start, end):
    return range(start // SLOT_BYTES, (end + SLOT_BYTES - 1) // SLOT_BYTES)


def kept_pages(ports):
    """Protect each retained value from its producer through its last reader, including intervening launches."""
    spans, held = {}, {}
    for index, value, address, size in ports:
        if address in KEPT:
            start = address - KEPT.start
            first, pages = spans.setdefault(value, (index, _pages(start, start + size)))
            if first > index or pages != _pages(start, start + size):
                raise ValueError("inconsistent retained port")
            for launch in range(first, index + 1):
                held.setdefault(launch, set()).update(pages)
    return held


def retained_pages(members):
    """Reconstruct value lifetimes from the physical ports in both the linker and the verifier."""
    def ports():
        writers = {}
        for index, abi, addresses in members:
            inputs = abi["inputs"]
            for k, (port, at) in enumerate(zip([*inputs, *abi["outputs"]], addresses, strict=True)):
                if at in KEPT:
                    if k >= len(inputs):
                        writers[at] = object()
                    yield index, writers.get(at, at), at, port["bytes"]
    return kept_pages(ports())


def _alternates(local, busy, dst, size):
    # A bank may contain retained bus ports on other pages, but no local LSU or DMA.
    # A LUI alone must select the slot, so both bases have the same low bits.
    return [alt for bank in reversed(range(0, VMEM_BYTES, BANK))
            if local.isdisjoint(_pages(bank, bank + BANK))
            for alt in range(bank + dst % 16384, bank + BANK - size + 1, 16384)
            if busy.isdisjoint(_pages(alt, alt + size))]


def _loops(encode, aimed, local0, end, grouped):
    """Match two sweeps or one loop over four lines, including the final drain."""
    def advance(reg, amount):
        return encode("ADDI", rd=reg, rs1=reg, immediate=amount)

    waits = [encode("DMA_WAIT_ANY", channel=i) for i in range(4)]
    for local, host in ((local0, 2), (local0 + 1, 3)):
        if host == 3 and not grouped:
            yield advance(end, 8)
        for channel, wait in enumerate(waits):
            yield wait
            yield encode("DMA_LOAD_ANY", local_address_register=local, channel=channel,
                         host_address_register=host, size_register=1)
            yield advance(local, 16)
            if channel == 3 and (not grouped or host == 3):
                yield aimed(encode("BNE", rs1=local0 if grouped else local, rs2=end, immediate_4_1=0,
                                   immediate_10_5=0, immediate_11=0, immediate_12=0), -31 if grouped else -15)
            yield advance(host, 64)
    yield from waits


def _service(mailbox, destination, size, a, e, encode, aimed, live=None, *, grouped=False):
    def addi(rd, rs, n):
        return encode("ADDI", rd=rd, rs1=rs, immediate=n & 4095)

    def constant(reg, n):
        return [encode("LUI", rd=reg, upper_immediate=(n + 2048) >> 12), addi(reg, reg, n)]

    def branch(op, left, right, distance):
        return aimed(encode(op, rs1=left, rs2=right, immediate_4_1=0, immediate_10_5=0,
                            immediate_11=0, immediate_12=0), distance)

    # The handshake reuses the old loop pointers and end. Only the live path needs one extra register.
    b, nop = a + 1, addi(0, 0, 0)
    # A host that never returns cannot time itself out. Bound each device wait
    # independently. In serial mode borrow x1 (known to hold 32) and restore it.
    timer, parity_test, select = 1, nop, []
    if live:
        alt, parity, reg = live
        # Both bases have the same low bits. Last use of the loop leaves its original slot populated.
        timer = reg
        parity_test = encode("ANDI", rd=e, rs1=b, immediate=1)
        select = [branch("BNE" if parity else "BEQ", e, 0, 3),
                  encode("LUI", rd=reg, upper_immediate=destination >> 14),
                  encode("LUI", rd=reg, upper_immediate=alt >> 14)]
    return [
        *(encode("DMA_WAIT_ANY", channel=i) for i in range(8)),
        encode("LUI", rd=a, upper_immediate=mailbox >> 12),
        encode("LW", rd=b, rs1=a, immediate=0),
        encode("LUI", rd=timer, upper_immediate=256), nop, encode("DELAY", cycles=34),
        addi(b, b, 1), encode("SW", rs1=a, rs2=b, immediate_low=0, immediate_high=0),
        encode("SLLI", rd=e, rs1=b, shift=2), encode("ADD", rd=a, rs1=a, rs2=e),
        encode("LW", rd=e, rs1=a, immediate=60), addi(timer, timer, -1), nop, nop,
        branch("BEQ", e, b, 5), parity_test,
        branch("BNE", timer, 0, -6), nop, encode("EBREAK"), *select,
        *constant(a, size), encode("ADD", rd=2, rs1=2, rs2=a), encode("ADD", rd=3, rs1=3, rs2=a),
        *constant(a, (destination + size) // 4), addi(b, a, 8), addi(e, a if grouped else b, 0),
        *([] if live else [addi(1, 0, 32)]),
    ]


def _readers(accesses, dst, size, visits):
    """Prove that every overwritten byte feeds just a fixed, complete set of vector loads."""
    count, readers, turns = {}, {}, []
    for pc, name, span in accesses:
        if name == "request":
            turns.append([])
            continue
        if name == "VLOAD":
            count[pc] = count.get(pc, 0) + 1
        if not turns or not span or span[1] <= dst or dst + size <= span[0]:
            continue
        if len(turns) == visits and len(turns[-1]) == size // 1024:
            continue
        if name != "VLOAD" or span[1] - span[0] != 1024:
            return {}
        offset = span[0] - dst
        if readers.setdefault(pc, offset) != offset:
            return {}
        turns[-1].append(offset)
    expected = list(range(0, size, 1024))
    if (len(turns) != visits or any(sorted(row) != expected for row in turns)
            or len(readers) != len(expected) or any(count[pc] != visits for pc in readers)):
        return {}
    return readers


def plan_fill(code, members, addresses, design, resident, held):
    """Prove every dynamic visit of a selected site. Each event records the DMA count before the refill."""
    from merlin.contracts import isa

    def encode(op, **fields):
        return isa.encode(design.isa["instructions"], op, fields)

    calls = _tool("transfer_calls")
    forms = {tuple(_loops(encode, calls.aimed, *pair, grouped)): (*pair, grouped)
             for pair in ((4, 6), (5, 8)) for grouped in (False, True)}
    lengths = {len(form) for form in forms}
    widths, grouped_sites = {}, set()
    first_wait = encode("DMA_WAIT_ANY", channel=0)
    words = list(struct.unpack(f"<{len(code) // 4}I", code))
    sites, events, invalid, used = {}, [], set(), set()
    # A launch-wide spare scalar register is needed only for alternating slots.
    spare = {29, 30, 31}
    readers = {}
    start = transfers = 0
    lo, hi = resident
    for index, (_, original, abi) in enumerate(members):
        modes = _tool("check_delay_floors").decode_image(design, original)
        for _, fields in modes:
            spare.difference_update(v for k, v in fields.items()
                                    if k in ("rd", "rs1", "rs2") or k.endswith("_register"))
        end = next(i for i, (op, _) in enumerate(modes) if op == "ECALL")
        length = len(modes) - (2 if end + 1 == len(modes) and index + 1 < len(members) else 0)
        # Restore just the member boundary for a separate walk.
        moved = bytearray(code[4*start:4*(start + len(modes))])
        moved[4*(end-1):4*(end+1)] = original[4*(end-1):4*(end+1)]
        candidates = {}
        for i in range(start, start + len(modes)):
            if words[i] != first_wait:
                continue
            for width in lengths:
                if i + width <= start + len(modes) and (form := forms.get(tuple(words[i:i+width]))):
                    a, e, grouped = form
                    candidates[i+1-start] = (i, a, e)
                    widths[i] = width
                    if grouped:
                        grouped_sites.add(i)
                    break
        for pc in range(start, start + len(modes)):
            if words[pc] & 127 in (0x63, 0x6F):
                target = pc + calls._distance(words[pc])
                for i, *_ in candidates.values():
                    if not i <= pc < i+widths[i] and (pc == i-1 or i < target < i+widths[i]):
                        invalid.add(i)
        remaining, accesses = {}, []
        sole = next(iter(candidates.values()))[0] if len(candidates) == 1 else None

        def access(pc, name, span):
            if sole is not None and not sole <= start + pc < sole + widths[sole]:
                accesses.append((start + pc, name, span))

        def observe(pc, registers, name):
            nonlocal transfers
            transfers += 1
            if pc not in candidates:
                return
            i, a, e = candidates[pc]
            if remaining.get(i, 0):
                remaining[i] -= 1
                return
            n, src, high, dst, second, limit = (registers.get(k, (None,))[0] for k in (1, 2, 3, a, a+1, e))
            if None in (src, dst, limit) or (n, high, second) != (32, src+32, dst+8):
                invalid.add(i)
                return
            size = (limit - dst) * 4
            if (size < 16384 or size % 256 or src % 64 or dst % 16 or gain(size) <= 0
                    or not 0 < lo <= src < src + size <= hi <= 1 << 32
                    or not 0 <= dst * 4 < limit * 4 <= VMEM_BYTES):
                invalid.add(i)
                return
            remaining[i] = size // 256 - 1
            if sites.setdefault(i, (dst*4, size, a, e)) != (dst*4, size, a, e):
                invalid.add(i)
            events.append((i, src, transfers - 1))
            if sole is not None:
                accesses.append((i, "request", None))

        _walk(bytes(moved), abi, design, used.add, unmoved=original, visit_dma=observe, visit_access=access)
        if sole in sites and sole not in invalid:
            visits = sum(pc == sole for pc, *_ in events)
            if visits >= 4:
                readers[sole] = _readers(accesses, *sites[sole][:2], visits)
        invalid.update(k for k, left in remaining.items() if left)
        start += length
    if None in used:
        return code, None
    local = {page for x, y in used for page in _pages(x, y)}
    busy = held | local
    alternatives = {i: _alternates(local, busy, dst, size) for i, (dst, size, *_) in sites.items()
                    if spare and readers.get(i) and dst % 128 == 0}
    best, choice = (0, 0), None
    for box in range(VMEM_BYTES-SLOT_BYTES, 0, -SLOT_BYTES):
        if box // SLOT_BYTES in busy:
            continue
        ok = {i for i, (v, n, *_) in sites.items() if i not in invalid and
              not v // BANK <= box // BANK <= (v+n-1) // BANK}
        chosen = [row for row in events if row[0] in ok]
        if len(chosen) > (SLOT_BYTES-64)//4:
            continue
        score = sum(gain(sites[i][1]) for i, *_ in chosen) - 512
        live = {i: next((a for a in slots if a // BANK != box // BANK), None)
                for i, slots in alternatives.items()}
        rank = score, sum(sites[i][1] for i, *_ in chosen if live.get(i) is not None)
        if score > 0 and rank > best:
            best, choice = rank, (box, ok, chosen, live)
    if not choice:
        return code, None
    box, ok, chosen, alternate = choice
    slots = [sites[pc][0] for pc, *_ in chosen]
    reg = max(spare, default=None)
    for i in sorted(ok):
        live = None
        dst = sites[i][0]
        if (alt := alternate.get(i)) is not None:
            positions = [j for j, (pc, *_) in enumerate(chosen) if pc == i]
            if positions[-1] - positions[0] + 1 == len(positions):
                live = alt, (positions[-1] + 1) & 1, reg
                for j in positions:
                    if (positions[-1] - j) % 2:
                        slots[j] = alt
                for pc, offset in readers[i].items():
                    immediate = (offset + dst % 16384) // 128
                    words[pc] = encode("VLOAD", rs1=reg, immediate=immediate,
                                       destination=words[pc] >> 7 & 31)
        body = _service(box, *sites[i], encode, calls.aimed, live, grouped=i in grouped_sites)
        if len(body) > widths[i]:
            raise ValueError("host service does not fit")
        words[i:i+widths[i]] = body + [calls.NOP] * (widths[i]-len(body))
    result = struct.pack(f"<{len(words)}I", *words)
    if _tool("check_dma_ring").check_binary(result)["status"] != "PASS":
        raise ValueError("host fill failed DMA order check")
    _tool("check_delay_floors").require_floors(design, result)
    plan = dict(mailbox=box, slots=slots, original=sha256(code).hexdigest(), image=sha256(result).hexdigest(),
                events=[[i, src, *sites[i][:2], pos] for i, src, pos in chosen])
    if grouped_sites & ok:
        plan["grouped_sites"] = sorted(grouped_sites & ok)
    return result, plan


_FED = r'''#if defined(__riscv) && (defined(__riscv_vector) || defined(ATLAS_HOST_FILL_RVV))
#ifndef ATLAS_HOST_FILL_FED_DEFINED
#define ATLAS_HOST_FILL_FED_DEFINED
static int atlas_fill_has_vector(void) {
  uintptr_t isa, bytes;
  __asm__ volatile("csrr %0, misa" : "=r"(isa));
  if (!(isa & (1u << 21))) return 0;
  __asm__ volatile("csrs mstatus, %1\n\t"
                   "csrw 0x008, zero\n\t"
                   "csrr %0, 0xc22" : "=r"(bytes) : "r"(0x600u) : "memory");
  return bytes == 32;
}

static void atlas_fill_fed(volatile void *dst, const void *src, size_t bytes) {
  __asm__ volatile(
      ".option push\n\t.option arch,+v\n\t"
      "vsetivli zero, 4, e64, m1, ta, ma\n\t"
      "lw zero, 64(%1)\n\tlw zero, 128(%1)\n\tlw zero, 192(%1)\n\t"
      "li t4, 256\n"
      "1: bleu %2, t4, 2f\n\tlw zero, 256(%1)\n"
      "2: ld t0, 0(%1)\n\tld t1, 8(%1)\n\tld t2, 16(%1)\n\tld t3, 24(%1)\n\t"
      "vmv.v.x v8, t0\n\tvslide1down.vx v8, v8, t1\n\t"
      "vslide1down.vx v8, v8, t2\n\tvslide1down.vx v8, v8, t3\n\t"
      "ld t0, 32(%1)\n\tld t1, 40(%1)\n\tld t2, 48(%1)\n\tld t3, 56(%1)\n\t"
      "vmv.v.x v9, t0\n\tvslide1down.vx v9, v9, t1\n\t"
      "vslide1down.vx v9, v9, t2\n\tvslide1down.vx v9, v9, t3\n\t"
      "vs2r.v v8, (%0)\n\taddi %1, %1, 64\n\taddi %0, %0, 64\n\t"
      "addi %2, %2, -64\n\tbnez %2, 1b\n\t.option pop"
      : "+&r"(dst), "+&r"(src), "+&r"(bytes)
      :: "t0", "t1", "t2", "t3", "t4", "memory"
#ifdef __riscv_vector
      , "v8", "v9"
#endif
  );
}
#endif
#endif
'''


def service_source(name, plan):
    """One synchronous start. The caller owns the ports until success or an external reset."""
    events = plan["events"]
    slots = plan.get("slots", [event[2] for event in events])
    rows = ",\n    ".join(f"{{{src:#x}u, {KEPT.start + slots[j]:#x}u, {size}u, "
                           f"{int(j > 0 and events[j-1][0] == pc and slots[j] != slots[j-1])}u}}"
                           for j, (pc, src, _, size, _) in enumerate(events))
    return f"""
{_FED}
static int {name}(atlas_host *host, const atlas_host_buffer *ports, size_t count, size_t polls) {{
  static const struct {{ uint32_t src, dst, bytes, ahead; }} jobs[] = {{
    {rows}
  }};
  const size_t n = sizeof(jobs) / sizeof(*jobs);
  volatile uint32_t *box = (volatile uint32_t *){KEPT.start + plan["mailbox"]:#x}u;
  typedef uint64_t __attribute__((may_alias)) word;
  if ((!host->memory.coherent && !host->memory.sync) || host->active || !polls) return ATLAS_HOST_INVALID;
#ifdef ATLAS_HOST_FILL_FED_DEFINED
  const int fed = atlas_fill_has_vector();
#endif
  box[0] = 0;
  for (size_t i = 0; i < n; ++i) box[16+i] = 0;
  atlas_host_fence();
  for (size_t i = 0; i < n; ++i) if (box[16+i]) return ATLAS_HOST_INVALID;
  if (box[0]) return ATLAS_HOST_INVALID;
  size_t left = polls;
  int status = atlas_host_start(host, ports, count);
  if (status) return status;
  uint64_t begin = atlas_host_now(host);
  for (size_t i = 0; i < n; ++i) {{
    if (!jobs[i].ahead) {{
      for (;;) {{
        atlas_host_fence();
        uint32_t request = box[0];
        if (request == i + 1) break;
        if (request != i) {{ status = ATLAS_HOST_INVALID; goto fault; }}
        if (!left--) {{ status = ATLAS_HOST_TIMEOUT; goto fault; }}
        status = atlas_host_poll(host);
        if (status != ATLAS_HOST_BUSY) goto fault;
      }}
    }}
    atlas_host_fence();
    if (box[16+i]) {{ status = ATLAS_HOST_INVALID; goto fault; }}
    const word *src = (const word *)(uintptr_t)jobs[i].src;
    volatile word *dst = (volatile word *)(uintptr_t)jobs[i].dst;
#ifdef ATLAS_HOST_FILL_FED_DEFINED
    if (fed) atlas_fill_fed(dst, src, jobs[i].bytes);
    else
#endif
    {{
      size_t words = jobs[i].bytes / sizeof(word);
#if defined(__riscv)
      for (size_t j = 8; j < 32; j += 8)
        __asm__ volatile("lw zero, 0(%0)" :: "r"(src+j) : "memory");
#endif
      for (size_t j = 0; j < words; j += 8) {{
#if defined(__riscv)
        if (j + 32 < words) __asm__ volatile("lw zero, 0(%0)" :: "r"(src+j+32) : "memory");
#endif
        for (size_t k = j; k < j + 8; ++k) dst[k] = src[k];
      }}
    }}
    atlas_host_fence();
    if (jobs[i].ahead) {{
      for (;;) {{
        atlas_host_fence();
        uint32_t request = box[0];
        if (request == i + 1) break;
        if (request != i) {{ status = ATLAS_HOST_INVALID; goto fault; }}
        if (!left--) {{ status = ATLAS_HOST_TIMEOUT; goto fault; }}
        status = atlas_host_poll(host);
        if (status != ATLAS_HOST_BUSY) goto fault;
      }}
    }}
    if (box[0] != i+1 || box[16+i]) {{ status = ATLAS_HOST_INVALID; goto fault; }}
    box[16+i] = i+1;
    atlas_host_fence();
  }}
  if (host->clock) host->timings.wait_ticks += atlas_host_now(host) - begin;
  status = left ? atlas_host_wait(host, left) : ATLAS_HOST_TIMEOUT;
  if (!status && box[0] == n) return 0;
fault:
  atlas_host_quarantine(host, ports, count);
  return status ? status : ATLAS_HOST_BAD_HALT;
}}
"""


def remaining_dma(original, plan):
    """Remove only the load order matched at each replaced site."""
    kept, cursor = [], 0
    grouped = set(plan.get("grouped_sites", ()))
    for pc, src, dst, size, pos in plan["events"]:
        block = 256 if pc in grouped else size
        after = pos + size // 32
        if (size <= 0 or size % 256 or pos < cursor or after > len(original) or
                any(original[pos+j] != ("load", src+k, dst+k, 32)
                    for j, k in enumerate(base + offset for base in range(0, size, block)
                                          for h in (0, 32) for offset in range(h, block, 64)))):
            raise ValueError("host request differs from original ordered DMA")
        kept.extend(original[cursor:pos])
        cursor = after
    return kept + original[cursor:]
