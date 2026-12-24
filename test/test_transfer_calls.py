"""Transfers of blocks in straight code become calls of a routine, and each other form of such a call is refused."""
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import pytest
from merlin.contracts import isa, load_design

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import line_loads  # noqa: E402
from check_delay_floors import check_floors  # noqa: E402
from check_dma_ring import check_binary  # noqa: E402
from transfer_calls import _aimed, _distance, written_out  # noqa: E402

DRAM, SIZE, VMEM = 0x90000000, 2048, 0x8000  # the first block, its bytes, and its VMEM word
LOAD, STORE, WAIT = "DMA_LOAD_ANY", "DMA_STORE_ANY", "DMA_WAIT_ANY"
NOP, HALT = ("ADDI", dict(rd=0, rs1=0, immediate=0)), ("ECALL", {})


@pytest.fixture(scope="module")
def design():
    return load_design(Path(os.environ.get("ATLAS_MERLIN_SPEC", ROOT.parent / "merlin/examples/designs/atlas/spec")))


def pack(design, words):
    return struct.pack(f"<{len(words)}I", *(
        word if type(word) is int else isa.encode(design.isa["instructions"], *word) for word in words))


def unpack(image):
    return [word for word, in struct.iter_unpack("<I", image)]


def addi(rd, rs1, immediate):
    return "ADDI", dict(rd=rd, rs1=rs1, immediate=immediate & 0xFFF)


def lui(rd, upper):
    return "LUI", dict(rd=rd, upper_immediate=upper)


def move(name, channel, size=9):
    return name, dict(channel=channel, host_address_register=7, local_address_register=4, size_register=size)


def wait(channel):
    return WAIT, dict(channel=channel)


def delay(cycles):
    return "DELAY", dict(cycles=cycles)


def jump(name, words, **registers):
    return name, dict(registers, **line_loads._distance(name, words))


def straight(*, blocks=4, before=(delay(8),), first=(), behind=(), last=(), size=SIZE):
    """Load each block and store it again behind the blocks. BEFORE stands right before each command."""
    words = [*first, ("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0)), lui(9, size + 0x800 >> 12)]
    words += [addi(9, 9, size), *[NOP] * 20]
    for step in range(2 * blocks):
        dram, vmem = DRAM + step * size, VMEM + step % blocks * size // 4
        words += [lui(4, vmem + 0x800 >> 12), addi(4, 4, vmem), lui(7, dram + 0x800 >> 12), addi(7, 7, dram)]
        words += [*before, move(LOAD if step < blocks else STORE, step % 4), wait(step % 4), *behind]
    return [*words, *last, NOP, NOP, addi(1, 0, 1), ("CSRRW", dict(rd=0, rs1=1, csr=0xC10)), HALT]


@pytest.fixture(scope="module")
def pair(design):
    """The image before and after the step, and the record of it."""
    old = pack(design, straight())
    new, record, _ = line_loads.call_blocks(design, old)
    assert len(record["calls"]) == len(record["waits"]) == 8 and len(record["routines"]) == 2
    return SimpleNamespace(old=old, new=new, record=record, words=unpack(new), link=record["registers"][3],
                           calls=[at for _, at in record["calls"]], load=record["routines"][0], store=record["routines"][1])


def run(code, **options):
    from atlas_mlir.exactness.penguin_model import run_at

    data = bytes((7 * at + at // 256) % 251 for at in range(8 * SIZE))
    return run_at(code, DRAM, data[:4 * SIZE] + bytes(12 * SIZE), max_cycles=200_000, **options)


def test_calls_move_the_same_bytes_line_by_line(design, pair):
    (was, wanted), (now, found) = run(pair.old), run(pair.new)
    assert was.halt == now.halt == "ecall" and wanted == found and wanted[:4 * SIZE] == wanted[4 * SIZE:8 * SIZE]
    for op, start in (("load", 0), ("store", 4 * SIZE)):
        rows = [(row["addr"] - DRAM, row["bytes"]) for row in now.dma if row["op"] == op]
        # Each byte once: the lower halves of a block, and then the upper ones.
        assert rows == [(start + block + half + line, 32) for block in range(0, 4 * SIZE, SIZE)
                        for half in (0, 32) for line in range(0, SIZE, 64)]
    assert check_binary(pair.new)["status"] == "PASS" and not check_floors(design, pair.new)
    # The DELAY before each command stands in the delay slot of its call, and it takes over the cycle of no wait.
    assert {pair.words[at + 1] for at in pair.calls} == {unpack(pack(design, [delay(8)]))[0]}


def test_the_return_goes_to_the_word_behind_the_delay_slot(design):
    """JAL links the index of its delay slot on the reference, so `JALR x0, link, 1` skips it and `, 0` runs it again."""
    for offset, steps in ((1, 1), (0, 2)):
        words = [lui(7, DRAM >> 12), lui(4, 8), addi(9, 0, 32), addi(20, 0, 0),
                 jump("JAL", 7, rd=8), addi(7, 7, 64), move(LOAD, 0), wait(0), addi(1, 0, 1),
                 ("CSRRW", dict(rd=0, rs1=1, csr=0xC10)), HALT]
        # The second way back leaves for the word behind the call after two runs of its slot.
        routine = [addi(20, 20, 1), ("JALR", dict(rd=0, rs1=8, immediate=offset)), NOP]
        found, _ = run(pack(design, [*words, *routine]))
        assert found.halt == "ecall" and [row["addr"] - DRAM for row in found.dma] == [64 * steps]


def test_a_scalar_word_moves_into_the_slot_and_an_empty_slot_gets_a_nop(design):
    for before, expected in (((), "ADDI"), ((delay(8),), "DELAY"), ((wait(7),), None)):
        old = pack(design, straight(before=before))
        new, record, _ = line_loads.call_blocks(design, old)
        words = line_loads.decode_image(design, new)
        slots = [words[at + 1] for _, at in record["calls"]]
        assert len(slots) == 8 and all(slot == NOP for slot in slots) == (expected is None)
        assert expected is None or {name for name, _ in slots} == {expected}
        assert run(old)[1] == run(new)[1]


# Each fault edits the words of the image. L and S are the routines, C the calls.
def fault(at, word):
    return lambda design, words, p: words.__setitem__(at(p), word(p) if callable(word) else word)


def field(at, **fields):
    def edit(design, words, p):
        name, row = line_loads.decode_image(design, pack(design, words))[at(p)]
        words[at(p)] = (name, {**row, **fields})
    return edit


def routine(p, name, count, store=False, step=0):
    """The word STEP words behind the COUNTth word called NAME of a routine."""
    start = p.store if store else p.load
    found = [pc for pc in range(start, start + 33) if p.decoded[pc][0] == name]
    return found[count] + step


def to_loads(design, words, p):
    at = p.calls[-1]
    words[at] = jump("JAL", p.load - at, rd=p.link)


def crossed(design, words, p):
    """The word two before the command goes into the slot, across the one that needs its register."""
    at = p.calls[2]
    words[at - 1], words[at + 1] = words[at + 1], words[at - 1]


FAULTS = {
    # The routine moves other bytes.
    "a half line of a load twice": (field(lambda p: routine(p, LOAD, 0, step=2), immediate=0), "other pieces"),
    "a half line of a store twice": (field(lambda p: routine(p, STORE, 0, True, 2), immediate=0), "other pieces"),
    "a store to the wrong half": (field(lambda p: routine(p, "BNE", 1, True, -1), immediate=0), "other pieces"),
    "swapped places in VMEM": (field(lambda p: routine(p, LOAD, 1, step=1), immediate=0xFF0), "other pieces"),
    "a short loop": (field(lambda p: routine(p, "BNE", 0), rs1=0), "other pieces"),
    "one half of the lines": (field(lambda p: routine(p, "BNE", 1), rs1=0), "other pieces"),
    "a store that loads": (to_loads, "other pieces"),
    # It does not wait.
    "a transfer in flight at the end": (fault(lambda p: routine(p, WAIT, -1), NOP), "in flight"),
    "a store in flight at the end": (fault(lambda p: routine(p, WAIT, -2, True), NOP), "in flight"),
    "a channel that is used again": (fault(lambda p: routine(p, WAIT, 1), NOP), "a wait is gone whose channel is in flight"),
    # It is entered or left in another way.
    "a return to the delay slot": (field(lambda p: routine(p, "JALR", 0), immediate=0), "does not return behind"),
    "a return one word too far": (field(lambda p: routine(p, "JALR", 0), immediate=2), "does not return behind"),
    "a return by another register": (field(lambda p: routine(p, "JALR", 0), rs1=20), "does not return behind"),
    "a return that links": (field(lambda p: routine(p, "JALR", 0), rd=20), "does not return behind"),
    "a word in the slot of the return": (fault(lambda p: routine(p, "JALR", 0, step=1), addi(20, 0, 1)), "does not return"),
    "a program that runs on into it": (fault(lambda p: p.load - 1, NOP), "runs on into it"),
    "a call of its second word": (lambda design, words, p: words.__setitem__(
        p.calls[1], jump("JAL", p.load + 1 - p.calls[1], rd=p.link)), "runs on into it"),
    "a jump into it": (lambda design, words, p: words.__setitem__(
        4, jump("BEQ", p.load, rs1=1, rs2=2)), "a jump into"),
    "a jump out of it": (lambda design, words, p: words.__setitem__(
        routine(p, "BNE", 0), jump("BNE", 4 - routine(p, "BNE", 0), rs1=20, rs2=0)), "may not hold"),
    "a call with another link": (field(lambda p: p.calls[1], rd=20), "another link"),
    "a call that does not link": (field(lambda p: p.calls[1], rd=0), "a jump into"),
    "a call in a delay slot": (lambda design, words, p: words.__setitem__(
        p.calls[1] - 1, jump("BEQ", 3, rs1=1, rs2=2)), "in a delay slot"),
    "a jump to the slot of a call": (lambda design, words, p: words.__setitem__(
        4, jump("BEQ", p.calls[0] + 1 - 4, rs1=1, rs2=2)), "jump to the delay slot"),
    # Its delay slot holds something else.
    "a command in the slot": (fault(lambda p: p.calls[1] + 1, move(LOAD, 5)), "neither a DELAY nor a scalar word"),
    "a scalar load in the slot": (fault(
        lambda p: p.calls[1] + 1, ("LW", dict(rd=20, rs1=0, immediate=0))), "neither a DELAY"),
    "a slot that sets the link": (lambda design, words, p: words.__setitem__(
        p.calls[1] + 1, addi(p.link, 0, 0)), "neither a DELAY nor a scalar word without the link"),
    "a slot that reads the link": (lambda design, words, p: words.__setitem__(
        p.calls[1] + 1, addi(20, p.link, 0)), "neither a DELAY nor a scalar word without the link"),
    "another word in the slot": (fault(lambda p: p.calls[1] + 1, addi(7, 7, 32)), "word"),
    "a word that crosses another one": (crossed, "word"),
    "a shorter DELAY in the slot": (fault(lambda p: p.calls[1] + 1, delay(7)), "word"),
    # A word outside the calls differs.
    "another address": (field(lambda p: p.calls[1] - 1, immediate=32), "another word"),
    "a word behind the routines": (lambda design, words, p: words.append(NOP), "between or behind the routines"),
}


def broken(design, pair, name):
    edit, reason = FAULTS[name]
    words = list(pair.words)
    pair.decoded = line_loads.decode_image(design, pair.new)
    edit(design, words, pair)
    image = pack(design, words)
    assert image != pair.new
    return image, reason


@pytest.mark.parametrize("name", FAULTS)
def test_a_planted_fault_is_refused(design, pair, name):
    image, reason = broken(design, pair, name)
    with pytest.raises(ValueError, match=reason):
        line_loads.check_calls(design, pair.old, image, pair.record)


@pytest.mark.parametrize("name", [name for name, (_, reason) in FAULTS.items() if reason in (
    "does not return behind", "runs on into it", "a jump into", "may not hold", "another link", "in a delay slot",
    "jump to the delay slot", "neither a DELAY")])
def test_every_tool_that_follows_an_image_refuses_another_form(design, pair, name):
    image, reason = broken(design, pair, name)
    result = check_binary(image)
    assert result["status"] == "REFUSED" and "cannot be followed" in result["reason"]
    with pytest.raises(ValueError, match=reason):
        check_floors(design, image)


def with_words(design, pair, at, word):
    """Both images with a NOP near the start or the end replaced by the same word."""
    images = []
    for image in (pair.old, pair.new):
        words = unpack(image)
        halt = words.index(unpack(pack(design, [HALT]))[0])
        place = halt - 4 if at == "end" else at
        assert words[place] == unpack(pack(design, [NOP]))[0]
        words[place] = word
        images.append(pack(design, words))
    return images


@pytest.mark.parametrize("number", range(6))
def test_a_register_of_the_routine_that_is_read_later_is_refused(design, pair, number):
    # The link is the first of them.
    register = pair.record["registers"][3 + number]
    images = with_words(design, pair, "end", addi(21, register, 0))
    with pytest.raises(ValueError, match=f"x{register}(, the link of a call,)? is read behind"):
        line_loads.check_calls(design, *images, pair.record)
    # The step itself takes another register then.
    _, record, _ = line_loads.call_blocks(design, images[0])
    assert register not in record["registers"]


def test_a_call_needs_an_empty_ring_and_no_scalar_load_shortly_before(design, pair):
    for word in (move(LOAD, 5), ("LW", dict(rd=20, rs1=0, immediate=0))):
        at = 22  # The last NOP before the addresses of the first block.
        with pytest.raises(ValueError, match="in flight or a scalar load shortly before a call"):
            line_loads.check_calls(design, *with_words(design, pair, at, word), pair.record)
    # Farther before a call a scalar load has written its register. The words of a DELAY count as one.
    images = with_words(design, pair, 4, ("LW", dict(rd=20, rs1=0, immediate=0)))
    line_loads.check_calls(design, *images, pair.record)


def test_a_scalar_load_may_stand_at_any_distance_before_a_command(design):
    """The word before a command moves behind the call, so the call begins one word closer to the load."""
    first = next(pc for pc, (name, _) in enumerate(straight()) if name == LOAD)
    for at in range(4, 23):
        words = straight()
        assert words[at] == NOP
        words[at] = "LW", dict(rd=20, rs1=0, immediate=0)
        _, record, _ = line_loads.call_blocks(design, pack(design, words))
        # The DELAY before the first command is the word where its call would stand.
        assert (first in dict(record["calls"])) == (first - 1 - at > line_loads.QUIET) and len(record["calls"]) >= 6


def test_a_wait_may_go_only_with_its_transfer(design):
    words = straight()
    at = next(pc for pc, (name, _) in enumerate(words) if name == WAIT)
    # A small load on channel 6 and its wait stay beside the calls.
    words[at + 1:at + 1] = [addi(22, 0, 64), move(LOAD, 6, size=22), wait(6)]
    old = pack(design, words)
    new, record, _ = line_loads.call_blocks(design, old)
    left = [pc for pc, (name, row) in enumerate(words) if name == WAIT and row["channel"] == 6]
    assert len(record["calls"]) == 8 and not set(left) & set(record["waits"])
    code = unpack(new)
    place = code.index(unpack(pack(design, [wait(6)]))[0])
    # Without the wait the next call starts with that load in flight.
    for _, call in record["calls"]:
        if call < place:
            code[call] = _aimed(code[call], _distance(code[call]) - 1)
    del code[place]
    bad = dict(record, waits=sorted([*record["waits"], *left]), routines=[at - 1 for at in record["routines"]],
               calls=[(pc, at - (at > place)) for pc, at in record["calls"]])
    with pytest.raises(ValueError, match="a wait is gone whose channel is in flight"):
        line_loads.check_calls(design, old, pack(design, code), bad)


@pytest.mark.parametrize("block", [0, 4])
def test_a_delay_in_the_slot_that_is_too_short_is_refused(design, block):
    """A block moves only when the VSTORE to its place is done. A DELAY in the slot of a call counts in full for that."""
    # Before a store the rule of the check takes one cycle more than the reference, with a call as without one.
    spare = block // 4
    from atlas_mlir.exactness.penguin_model import run_program

    old = pack(design, straight(before=(("VSTORE", dict(source=2, rs1=4, immediate=0)), delay(33))))
    new, record, _ = line_loads.call_blocks(design, old)
    slot = record["calls"][block][1] + 1

    def with_delay(cycles):
        words = unpack(new)
        words[slot] = delay(cycles)
        return pack(design, words)

    assert not check_floors(design, old) and unpack(with_delay(33)) == unpack(new)
    # The first words of the routine take a part of the time.
    least = next(cycles for cycles in range(34) if not check_floors(design, with_delay(cycles)))
    assert 20 < least < 33
    assert run_program(with_delay(least), max_cycles=200_000).halt == "ecall"
    violation, = check_floors(design, with_delay(least - 1))
    assert violation["word"] == slot - 2 and violation["floor"] == violation["distance"] + 1
    assert violation["reader_word"] >= record["routines"][spare]  # The command that is too early is one of the routine.
    with pytest.raises(RuntimeError, match="schedule error"):
        run_program(with_delay(least - 1 - spare), max_cycles=200_000)
    # The check wants the DELAY of the image before the step, although a shorter one would do.
    with pytest.raises(ValueError, match="word"):
        line_loads.check_calls(design, old, with_delay(32), record)


@pytest.mark.parametrize("words, reason", [
    (straight(size=512), "no command that a call can replace"),
    (straight(first=[("AUIPC", dict(rd=20, upper_immediate=0))]), "a word depends on its own place"),
    (straight()[:-1], "the last word runs on"),
    (straight(before=[("LW", dict(rd=20, rs1=0, immediate=0))]), "no command that a call can replace"),
    (straight(last=[addi(21, register, 0) for register in range(5, 32)]), "no command that a call can replace"),
])
def test_an_image_that_keeps_its_form_says_why(design, words, reason):
    old = pack(design, words)
    image, why, places = line_loads.call_blocks(design, old)
    assert image == old and places is None and reason in why


def test_a_command_that_no_call_can_replace_stays(design):
    # The third command stands in a delay slot, and the fourth one is the target of a jump, so the word before it stays.
    words = straight()
    third, fourth = [pc for pc, (name, _) in enumerate(words) if name in (LOAD, STORE)][2:4]
    words[third - 1] = jump("BEQ", 2, rs1=0, rs2=0)
    words[4] = jump("BEQ", fourth - 4, rs1=1, rs2=2)
    old = pack(design, words)
    new, record, _ = line_loads.call_blocks(design, old)
    replaced = dict(record["calls"])
    assert third not in replaced and fourth in replaced and len(replaced) == 7
    assert line_loads.decode_image(design, new)[replaced[fourth] + 1] == NOP


def test_calls_written_out_do_what_the_calls_do(pair):
    flat, origin = written_out(pair.words)
    assert len(flat) == len(origin) and max(origin) < len(pair.words)
    size = pair.store - pair.load
    assert len(flat) == pair.load + 8 * size
    straight_run, called = (run(struct.pack(f"<{len(words)}I", *words)) for words in (flat, pair.words))
    assert straight_run[0].dma == called[0].dma or [
        (row["op"], row["addr"], row["bytes"]) for row in straight_run[0].dma] == [
        (row["op"], row["addr"], row["bytes"]) for row in called[0].dma]
    assert straight_run[1] == called[1] and straight_run[0].cycles == called[0].cycles


def test_a_loop_of_loads_and_calls_stand_in_one_image(design):
    import test_line_loads as loops

    stores = []
    for step in range(8):
        dram, vmem = DRAM + (step << 10) + (1 << 20), loops.BASE + (step << 8)
        stores += [lui(4, vmem + 0x800 >> 12), addi(4, 4, vmem), lui(7, dram + 0x800 >> 12), addi(7, 7, dram), delay(8),
                   move(STORE, step % 4), wait(step % 4)]
    words, start, end = loops.before(behind=stores)
    old = pack(design, words[:-1])  # The last word would run on into a routine.
    looped, ((_, _, size),) = line_loads.split(design, old, range(start, end))
    new, record, places = line_loads.call_blocks(design, looped)
    assert len(record["calls"]) == 8 and len(record["routines"]) == 1
    # The loop keeps its words, and only the stores behind it are called.
    assert unpack(new)[places[start]:places[start + size]] == unpack(looped)[start:start + size]
    assert check_binary(new)["status"] == "PASS" and not check_floors(design, new)
    images = [loops.transfers(design, image) for image in (old, new)]
    pieces = [sorted((row["op"], row["addr"] + at, row["vmem"] + at) for row in rows for at in range(0, row["bytes"], 32))
              for rows in images]
    assert pieces[0] == pieces[1] and len(set(pieces[1])) < len(pieces[1]) == 2 * (16 + 8) * 32
    # A fault in the loop is not hidden by the calls.
    code = unpack(new)
    code[places[start + size - 1]] = NOP
    with pytest.raises(ValueError):
        line_loads.check_calls(design, looped, pack(design, code), record)


def test_a_loop_whose_branch_could_not_span_its_calls_keeps_its_commands(design):
    import test_line_loads as loops

    for count in (8, 40):
        words, _, _ = loops.before(behind=[word for step in range(count) for word in (
            lui(4, 8), lui(7, (DRAM >> 12) + step), delay(8), move(STORE, step % 4), wait(step % 4))])
        inside, blocks = len(words) - 4, straight()[1:]
        old = pack(design, [*words[:-2], *blocks])  # The blocks behind the loop are called in both images.
        _, record, _ = line_loads.call_blocks(design, old)
        assert {pc > inside for pc, _ in record["calls"]} == ({True, False} if count == 8 else {True})
        assert len(record["calls"]) == (8 + 16 + 8 if count == 8 else 8)
    alone = pack(design, words[:-1])
    assert line_loads.call_blocks(design, alone) == (
        alone, "no command that a call can replace, since a branch would not reach over its calls", None)


def test_only_the_branch_that_is_too_long_keeps_its_commands(design):
    """The branch over fewer blocks is the longer one, by words that are no calls."""
    def around(blocks, words):
        body = [word for step in range(blocks) for word in (
            lui(4, 8), lui(7, (DRAM >> 12) + step), delay(8), move(LOAD, step % 4), wait(step % 4))] + [NOP] * words
        return [jump("BEQ", len(body) + 2, rs1=20, rs2=21), NOP, *body]

    first = straight()[:-5]
    _, record, _ = line_loads.call_blocks(design, pack(design, [*first, *around(40, 0), *around(38, 700), *straight()[-5:]]))
    assert [pc for pc, _ in record["calls"] if pc >= len(first)] == [len(first) + 5 + 5 * step for step in range(40)]


def test_one_block_becomes_a_call(design):
    """A single command may run many times, so its count in the words says nothing about what it costs."""
    one = pack(design, straight(blocks=1, size=1024)[:-12] + straight()[-5:])
    assert len(line_loads.call_blocks(design, one)[1]["calls"]) == 1


def test_a_block_that_passes_the_end_of_the_addresses_is_refused(design, pair):
    """The same address stands in both images, so that only the end of the addresses is wrong."""
    images = [unpack(pair.old), list(pair.words)]
    for words in images:
        at = next(pc for pc, word in enumerate(words) if word == unpack(pack(design, [lui(7, DRAM >> 12)]))[0])
        words[at + 1], = unpack(pack(design, [addi(7, 0, -32)]))
    with pytest.raises(ValueError, match="passes the end of the addresses"):
        line_loads.check_calls(design, *(pack(design, words) for words in images), pair.record)


@pytest.mark.parametrize("reads", (False, True), ids=("writes", "reads"))
def test_the_word_in_the_slot_may_use_a_register_that_nothing_reads_later(design, reads):
    """The JAL sets the link before the slot, so a register that the slot uses is not the link, or the slot gets a NOP."""
    for registers in ((1,), (2,), range(1, 32)):
        used = [r for r in registers if r not in (4, 7, 9)]
        # More blocks than registers, so that in the last case each register of the routine is in some slot.
        many = straight(blocks=4 if len(used) == 1 else 16, before=(delay(8), delay(8)))
        sites = [pc for pc, (name, _) in enumerate(many) if name in (LOAD, STORE)]
        for count, pc in enumerate(sites):
            register = used[count % len(used)]
            many[pc - 2:pc] = [addi(register, 0, 5), addi(0, register, 5) if reads else addi(register, 0, 6)]
        old = pack(design, many)
        new, record, _ = line_loads.call_blocks(design, old)
        assert len(record["calls"]) == len(sites)
        slots = [line_loads.decode_image(design, new)[at + 1] for _, at in record["calls"]]
        assert all(record["registers"][3] not in (row["rd"], row["rs1"]) for _, row in slots)
        assert (NOP in slots) == (len(used) > 1)


def test_a_size_that_differs_by_path_is_not_known(design):
    """The size is 2,048 on one path, and another multiple of a group or none of them on the other."""
    for other in (1056, 3072):
        words = straight()
        # Branch over the word that sets the other size.
        words[5:8] = [jump("BEQ", 3, rs1=1, rs2=2), NOP, addi(9, 0, other) if other < 2048 else lui(9, 1)]
        program = line_loads._Program(design, pack(design, words))
        first = next(pc for pc, (name, _) in enumerate(words) if name == LOAD)
        assert line_loads._number(program, first, 9) is None and line_loads._number(program, 5, 9) == SIZE
        assert line_loads.call_blocks(design, pack(design, words))[1] == "no command that a call can replace"


def test_a_wait_frees_its_own_channel_only(design):
    words = [("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0)), move(LOAD, 5), move(STORE, 6)]
    words += [wait(5), NOP, wait(6), HALT]
    pending = line_loads._Program(design, pack(design, words)).pending()
    assert [set(now) for now in pending[:7]] == [set(), set(), {5}, {5, 6}, {6}, {6}, set()]


def test_a_block_of_another_shape_stays_a_command(design):
    first = next(pc for pc, (name, _) in enumerate(straight()) if name == LOAD)
    for at, word in ((first - 5, addi(9, 0, 1152)),  # no multiple of a group of lines, although of 128
                     (first - 2, addi(7, 0, -32))):  # the block would pass the end of the addresses
        words = straight()
        words[at] = word
        _, record, _ = line_loads.call_blocks(design, pack(design, words))
        assert type(record) is str or first not in dict(record["calls"])


def test_a_register_that_many_words_add_up_is_not_known_and_does_not_end_the_compile(design):
    words = straight(first=[addi(9, 0, 0), *[addi(9, 9, 1)] * 1500])
    assert len(line_loads.call_blocks(design, pack(design, words))[1]["calls"]) == 8
    at = next(pc for pc, (name, _) in enumerate(words) if name == "DMA_CONFIG_ANY")
    program = line_loads._Program(design, pack(design, words))
    assert line_loads._number(program, at, 9) is None and line_loads._number(program, 50, 9) == 49


def test_a_register_that_is_read_only_behind_a_jump_is_not_taken(design):
    """The program ends on one path of a branch and reads the registers on the other one."""
    held = 2, 3, 5, 6, 8, 10  # straight() itself sets x1 at its end.
    end = [jump("BEQ", 4, rs1=20, rs2=21), NOP, HALT, NOP, *[addi(0, register, 0) for register in held], HALT]
    words = [*[addi(register, 0, register) for register in held], *straight()[:-1], *end]
    new, record, _ = line_loads.call_blocks(design, pack(design, words))
    assert len(record["calls"]) == 8 and not set(held) & set(record["registers"])


def test_a_wait_before_a_place_that_another_path_reaches_stays(design):
    small = [addi(22, 0, 32), move(STORE, 3, size=22)]
    # One path moves a block and waits for it. The other one arrives behind that wait with the store still in flight.
    paths = [jump("BEQ", 6, rs1=20, rs2=21), NOP, wait(3), delay(8), move(LOAD, 3), wait(3), NOP, wait(3)]
    words = straight(last=[*small, *paths])
    at = len(straight(last=small))
    assert words[at] == wait(3) and words[at - 1][0] == LOAD
    _, record, _ = line_loads.call_blocks(design, pack(design, words))
    assert at - 1 in dict(record["calls"]) and at not in record["waits"] and len(record["waits"]) == 8


def overlapping(blocks=8):
    """Each load is issued while the one before it is in flight, and small stores that stay commands stand between them."""
    words = [("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0)), addi(22, 0, 32), lui(9, 1), addi(9, 9, SIZE)]
    words += [NOP] * 20
    for step in range(blocks):
        dram, vmem = DRAM + step * SIZE, VMEM + step * SIZE // 4
        words += [lui(4, vmem + 0x800 >> 12), addi(4, 4, vmem), lui(7, dram + 0x800 >> 12), addi(7, 7, dram)]
        words += [delay(8), move(LOAD, step % 4)]
        if step:
            words += [wait((step - 1) % 4)]
        if step in (2, 5):  # The block before is there, and a part of it goes back to another place.
            words += [lui(4, vmem - SIZE // 4 + 0x800 >> 12), addi(4, 4, vmem - SIZE // 4), lui(7, (DRAM >> 12) + 5 + step),
                      delay(8), move(STORE, 6, size=22)]
        if step in (3, 6):
            words += [wait(6)]
    return [*words, wait((blocks - 1) % 4), NOP, NOP, addi(1, 0, 1), ("CSRRW", dict(rd=0, rs1=1, csr=0xC10)), HALT]


def test_a_transfer_that_stays_a_command_ends_before_the_next_call(design):
    old = pack(design, overlapping())
    new, record, places = line_loads.call_blocks(design, old)
    # Every load is called. The two calls behind a store wait for it first, and the wait that it had goes.
    assert len(record["calls"]) == 8 and [channels for _, channels in record["early"]] == [[6], [6]]
    words, waits = unpack(new), unpack(pack(design, [wait(6)]))
    assert words[:min(record["routines"])].count(waits[0]) == 2
    for pc, _ in record["early"]:
        assert words[places[pc] - 1] == waits[0] and places[pc] == dict(record["calls"])[pc]
    assert check_binary(new)["status"] == "PASS" and not check_floors(design, new)
    (was, wanted), (now, found) = run(old), run(new)
    assert was.halt == now.halt == "ecall" and wanted == found and any(wanted[4 * SIZE + 0x2000:])


def respaced(pair, at, word=None):
    """The image with WORD put in before the word AT, or without the word AT, its jumps aimed again, and its record."""
    step, words = 1 if word is not None else -1, list(pair.words)
    moved = [pc + step * (pc >= at + (step < 0)) for pc in range(len(words) + 1)]
    for pc, code in enumerate(pair.words):
        if code & 0x7F in (0x6F, 0x63):
            words[pc] = _aimed(code, moved[pc + _distance(code)] - moved[pc])
    words[at:at + (step < 0)] = [word] if step > 0 else []
    return words, dict(pair.record, calls=[(pc, moved[call]) for pc, call in pair.record["calls"]],
                       routines=[moved[start] for start in pair.record["routines"]])


def test_only_a_wait_for_the_transfer_in_flight_may_stand_before_a_call(design):
    """Each fault stands in an image whose jumps and record are right, so that nothing but the rule refuses it."""
    words = overlapping()
    # At the call behind the first store a small load on channel 5 is in flight too.
    store = next(pc for pc, (name, _) in enumerate(words) if name == STORE)
    words[store + 1:store + 1] = [lui(4, 12), lui(7, DRAM >> 12), delay(8), move(LOAD, 5, size=22)]
    words[words.index(wait(6)):words.index(wait(6))] = [wait(5)]
    old = pack(design, words)
    new, record, _ = line_loads.call_blocks(design, old)
    pair = SimpleNamespace(words=unpack(new), record=record)
    (site, channels), other = record["early"]
    assert channels == [5, 6] and other[1] == [6]
    line_loads.check_calls(design, old, new, record)
    assert run(old)[1] == run(new)[1]
    call = dict(record["calls"])[site]

    def refused(words, record, reason):
        with pytest.raises(ValueError, match=reason):
            line_loads.check_calls(design, old, pack(design, words), record)

    # No wait for the store, and a record that says so.
    bad, says = respaced(pair, call - 1)
    refused(bad, dict(says, early=[(site, [5]), other]),
            "a transfer in flight .* before a call|whose channel is in flight")
    # A wait for the other transfer in its place, and one for a channel without a transfer.
    for channel in (5, 7):
        bad = [*pair.words[:call - 1], wait(channel), *pair.words[call:]]
        refused(bad, dict(record, early=[(site, [5, channel]), other]), "channel is in flight|not for the transfer")
        refused(bad, record, "no wait where one comes early")
    # A wait more than needed.
    bad, says = respaced(pair, call - 2, wait(7))
    refused(bad, dict(says, early=[(site, [7, 5, 6]), other]), "a wait for channel 7, not for the transfer")
    # A word between the wait and the call.
    for word in (NOP, delay(1), addi(20, 0, 1)):
        bad, says = respaced(pair, call, word)
        refused(bad, says, "no command, or a call elsewhere")


def test_a_channel_with_two_transfers_is_not_free_behind_one_wait(design):
    words = overlapping()
    store = next(pc for pc, (name, _) in enumerate(words) if name == STORE)
    once = pack(design, [*words[:store], NOP, *words[store:]])
    new, record, _ = line_loads.call_blocks(design, once)
    # The same store twice on its channel, with one wait behind both.
    twice = pack(design, [*words[:store], words[store], *words[store:]])
    assert line_loads.call_blocks(design, twice) == (twice, "a channel is used again before its wait", None)
    code = unpack(new)
    at = code.index(unpack(pack(design, [words[store]]))[0]) - 1
    assert code[at] == unpack(pack(design, [NOP]))[0]
    code[at] = words[store]
    with pytest.raises(ValueError, match="a wait is gone whose channel is in flight"):
        line_loads.check_calls(design, twice, pack(design, code), record)
    # The same without a call behind them. The second wait goes, and one transfer runs on.
    small = [addi(22, 0, 32), NOP, move(STORE, 3, size=22), wait(3), wait(3)]
    new, record, _ = line_loads.call_blocks(design, pack(design, straight(last=small)))
    small[1] = small[2]
    twice, last = pack(design, straight(last=small)), min(record["routines"]) - 5
    words = unpack(new)
    assert words[last - 2] == words[last - 1] == unpack(pack(design, [wait(3)]))[0]
    words[last - 4] = words[last - 3]
    line_loads.check_calls(design, twice, pack(design, words), record)
    bad, says = respaced(SimpleNamespace(words=words, record=record), last - 1)
    says["waits"] = [*record["waits"], len(straight(last=small)) - 6]
    with pytest.raises(ValueError, match="a wait is gone whose channel is in flight"):
        line_loads.check_calls(design, twice, pack(design, bad), says)


STORE_6 = [lui(4, 12), lui(7, (DRAM >> 12) + 16), delay(8), move(STORE, 6, size=22)]
BLOCK = [lui(4, 8), lui(7, DRAM >> 12), delay(8), move(LOAD, 3), wait(3)]


@pytest.mark.parametrize("last", (
    # The first call has ended the store before the loop, so that only the one in the loop is in flight at the call there.
    [*STORE_6, *BLOCK, *BLOCK, wait(6), *STORE_6, addi(13, 13, -1), jump("BNE", -11, rs1=13, rs2=0), NOP],
    # The call on one side ends the first store, and the other side issues the second one.
    [*STORE_6, jump("BEQ", 9, rs1=20, rs2=21), NOP, *BLOCK, jump("JAL", 7, rd=0), NOP, wait(6), *STORE_6, *BLOCK],
), ids=("loop", "branch"))
def test_an_earlier_call_may_have_waited_for_some_of_the_transfers(design, last):
    old = pack(design, straight(last=[addi(22, 0, 32), addi(13, 0, 3), *last, wait(6)]))
    new, record, _ = line_loads.call_blocks(design, old)
    assert len(record["calls"]) == 10 and [channels for _, channels in record["early"]] == [[6], [6]]
    assert check_binary(new)["status"] == "PASS" and not check_floors(design, new)
    assert run(old)[1] == run(new)[1]


def between(*row, first=("VLI_ALL", dict(destination=32, immediate=1)), last=("VLOAD", dict(destination=0, rs1=0, immediate=0))):
    """Three blocks in flight, whose waits may stand in the ROW between two instructions that occupy a unit."""
    words = [("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0)), addi(9, 0, 1024), *[NOP] * 20]
    for channel in range(3):
        words += [lui(4, 0x10), addi(4, 4, 256 * channel), lui(7, (DRAM >> 12) + channel), move(LOAD, channel)]
    left = [wait(channel) for channel in range(3) if wait(channel) not in row]
    return [*words, first, *row, last, *left, delay(140), addi(1, 0, 1), ("CSRRW", dict(rd=0, rs1=1, csr=0xC10)), HALT]


@pytest.mark.parametrize("row, pair_of, given, wrong", (
    # VLI_ALL writes m32 for 32 cycles and VLOAD m0 from its third one, so 30 cycles are the least.
    ([wait(0), wait(1), delay(25), wait(2)], {}, 28, 27),
    # VREDSUM_BF16 writes m32 so late that VLI_ONE still writes m0 before it, for 31 cycles at the most.
    ([delay(30)], dict(first=("VREDSUM_BF16", dict(destination=32, source=4)), last=("VLI_ONE", dict(destination=0, immediate=1))),
     30, 31),
), ids=("shorter", "longer"))
def test_the_words_between_two_instructions_keep_their_distance(design, row, pair_of, given, wrong):
    """Both write one bank of the registers, which the floors do not know. A longer distance can be wrong too."""
    old = pack(design, between(*row, **pair_of))
    new, record, _ = line_loads.call_blocks(design, old)
    assert len(record["calls"]) == len(record["waits"]) == 3
    code = unpack(new)
    at = code.index(unpack(pack(design, [delay(given)]))[0])
    assert run(old)[0].halt == run(new)[0].halt == "ecall"
    code[at], = unpack(pack(design, [delay(wrong)]))
    bad = pack(design, code)
    assert not check_floors(design, bad)
    with pytest.raises(RuntimeError, match=r"MrfBankWrite\(0\) taken"):
        run(bad)
    with pytest.raises(ValueError, match=f"{wrong + 2} cycles behind word 34, and not {given + 2}"):
        line_loads.check_calls(design, old, bad, record)


@pytest.mark.parametrize("row, waits, delays", (
    ([delay(40), addi(5, 0, 1), wait(0), wait(1), wait(2)], 0, [43]),  # A DELAY takes over, also across a scalar word.
    ([delay(4094), wait(0), wait(1), wait(2), delay(40)], 0, [4094, 43]),  # One that would pass its longest time does not.
    ([addi(5, 0, 1), wait(0), wait(1), wait(2), *[NOP] * 30], 3, []),  # There is none, so the waits stay.
), ids=("scalar word", "longest", "none"))
def test_a_wait_without_a_delay_stays(design, row, waits, delays):
    old = pack(design, between(*row))
    new, record, _ = line_loads.call_blocks(design, old)
    words = line_loads.decode_image(design, new)[:min(record["routines"])]
    assert [name for name, _ in words].count(WAIT) == waits and len(record["waits"]) == 3 - waits
    assert [operands["cycles"] for name, operands in words if name == "DELAY"][:-1] == delays
    assert run(old)[1] == run(new)[1]


def test_a_wait_near_a_scalar_load_stays(design):
    """The load writes its register at a fixed time, and no other scalar word may write one in that cycle."""
    load, last = ("LW", dict(rd=20, rs1=0, immediate=0)), addi(5, 0, 1)
    old = pack(design, between(wait(0), last, wait(1), wait(2), delay(30), first=load))
    _, record, _ = line_loads.call_blocks(design, old)
    assert len(record["calls"]) == 3 and not record["waits"]
    # Behind another instruction all of them go. With the load in its place the check refuses that image.
    first = "VLI_ONE", dict(destination=4, immediate=1)
    images = [unpack(pack(design, between(wait(0), last, wait(1), wait(2), delay(30), first=first)))]
    new, record, _ = line_loads.call_blocks(design, pack(design, images[0]))
    assert len(record["waits"]) == 3
    images.append(unpack(new))
    for words in images:
        words[words.index(unpack(pack(design, [first]))[0])], = unpack(pack(design, [load]))
    with pytest.raises(ValueError, match="0 cycles behind word 35, and not 1"):
        line_loads.check_calls(design, *(pack(design, words) for words in images), record)


@pytest.mark.parametrize("row", ([], [delay(5)]), ids=("call", "delay"))
def test_a_wait_where_another_path_arrives_stays(design, row):
    """The jump goes around the block and the DELAY, so on its path only the wait stands between the two instructions."""
    block = [lui(4, 0x10), lui(7, DRAM >> 12), move(LOAD, 3), *row]
    path = [jump("BEQ", len(block) + 2, rs1=20, rs2=21), NOP, *block, wait(3), ("VLOAD", dict(destination=0, rs1=0, immediate=0))]
    old = pack(design, between(wait(0), wait(1), wait(2), delay(70), last=NOP)[:-5] + path + between()[-5:])
    new, record, _ = line_loads.call_blocks(design, old)
    at = next(pc for pc, word in enumerate(line_loads.decode_image(design, old)) if word == ("DMA_WAIT_ANY", {"channel": 3}))
    assert len(record["calls"]) == 4 and at not in record["waits"] and len(record["waits"]) == 3
    words = unpack(new)
    bad, says = respaced(SimpleNamespace(words=words, record=record), words.index(unpack(pack(design, [wait(3)]))[0]))
    with pytest.raises(ValueError, match=f"word {at + 1}: 0 cycles behind word {at}, and not 1"):
        line_loads.check_calls(design, old, pack(design, bad), dict(says, waits=[*record["waits"], at]))


def test_a_call_takes_longer_than_any_instruction_is_at_work(design, pair):
    """So the distance between two words with a call between them needs no check."""
    from check_delay_floors import floors, read_table

    timing = floors(read_table(), design)
    longest = max(*timing.uses.values(), *timing.paths.values(), *timing.banks.values(), *timing.drain.values(), timing.completion)
    # The shortest block, one cycle for each word, as if no transfer ever held it up.
    pc, cycles, later, held = pair.load, 0, None, {9: line_loads.TILE}
    while (word := line_loads.decode_image(design, pair.new)[pc])[0] != "JALR":
        (name, row), cycles, target = word, cycles + line_loads._cycles([word]), None
        if name == "ADDI":
            held[row["rd"]] = held.get(row["rs1"], 0) + line_loads._signed12(row["immediate"])
        elif name == "BNE" and held[row["rs1"]] != held.get(row["rs2"], 0):
            target = pc + _distance(pair.words[pc])
        pc, later = (pc + 1, target) if later is None else (later, target)
    assert longest == 130 < cycles
