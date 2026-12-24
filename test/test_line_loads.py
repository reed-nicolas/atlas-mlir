"""tools/line_loads.py: a run of tile loads becomes a loop of half-line loads, and the check refuses any other loop."""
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
from check_delay_floors import floors, read_table  # noqa: E402
from check_dma_ring import check_binary  # noqa: E402

TILE, STEPS, BASE = 1024, 16, 0x8000  # bytes, tiles in the run, and the VMEM word of the first slot


@pytest.fixture(scope="module")
def design():
    return load_design(Path(os.environ.get("ATLAS_MERLIN_SPEC", ROOT.parent / "merlin/examples/designs/atlas/spec")))


def pack(design, words):
    return struct.pack(f"<{len(words)}I", *(
        word if type(word) is int else isa.encode(design.isa["instructions"], word[0], word[1]) for word in words))


def addi(rd, rs1, immediate):
    return "ADDI", dict(rd=rd, rs1=rs1, immediate=immediate & 0xFFF)


def lui(rd, upper):
    return "LUI", dict(rd=rd, upper_immediate=upper)


def load(channel, host, local, size):
    return "DMA_LOAD_ANY", dict(channel=channel, host_address_register=host, local_address_register=local, size_register=size)


def wait(channel):
    return "DMA_WAIT_ANY", dict(channel=channel)


def branch(name, rs1, rs2, words):
    return name, dict(rs1=rs1, rs2=rs2, **line_loads._distance(name, words))


HALT, NOP = ("ECALL", {}), addi(0, 0, 0)


def before(*, steps=STEPS, places=None, first=(), last=(), behind=()):
    """Two rounds of a loop that load STEPS tiles each from x5. A later word reads x5, x6, and x9."""
    head = [lui(5, 0x90000), addi(6, 0, 2), *first, ("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0))]
    body = []
    for step in range(steps):
        dram, vmem = (places or {}).get(step, (step * TILE, BASE + step * TILE // 4))
        body += [lui(7, dram + 0x800 >> 12), addi(7, 7, dram), ("ADD", dict(rd=7, rs1=7, rs2=5)),
                 lui(4, vmem + 0x800 >> 12), addi(4, 4, vmem), addi(9, 0, TILE), load(step % 4, 7, 4, 9), wait(step % 4)]
    size = steps * TILE
    tail = [*last, *behind, lui(8, size + 0x800 >> 12), addi(8, 8, size), ("ADD", dict(rd=5, rs1=5, rs2=8)),
            addi(6, 6, -1), addi(9, 9, 1)]
    words = [*head, *body, *tail]
    words += [branch("BNE", 6, 0, len(head) - len(words)), addi(0, 0, 0), HALT, addi(0, 0, 0)]
    return words, len(head), len(head) + len(body)


@pytest.fixture(scope="module")
def pair(design):
    """The words before and after the step, and the run that it replaced."""
    words, start, end = before()
    old = pack(design, words)
    new, runs = line_loads.split(design, old, range(start, end))
    assert runs == [(start, end, end - start - (len(old) - len(new)) // 4)] and len(new) < len(old)
    return old, new, runs


def test_the_loop_loads_each_half_line_once_with_four_lines_under_way(design, pair):
    old, new, ((start, _, size),) = pair
    loads, _, most = line_loads._Program(design, new).run(start, start + size)
    loaded = line_loads._pieces(loads, 32)
    assert most == 4 and all(b[1] - a[1] == 64 for a, b in zip(loaded, loaded[1:]) if a[1] + 64 < STEPS * TILE)
    assert sorted(vmem for _, _, vmem in loaded) == list(range(4 * BASE, 4 * BASE + STEPS * TILE, 32))
    assert check_binary(new)["status"] == "PASS"
    line_loads.check(design, *pair)


@pytest.mark.parametrize("change", [
    dict(steps=2),                                     # the loop takes more words than the run
    dict(places={3: (3 * TILE + 64, BASE + 768)}),     # the tiles do not follow each other in DRAM
    dict(places={3: (3 * TILE, BASE + 768 + 4096)}),   # or in VMEM
    dict(first=[load(5, 5, 0, 5)], last=[wait(5)]),    # another transfer is in flight beside the run
    dict(first=[("LW", dict(rd=20, rs1=0, immediate=0))]),  # a scalar load may still write its register
    dict(first=[("VSTORE", dict(source=2, rs1=0, immediate=0)), ("DELAY", dict(cycles=31))]),  # it uses its bank up to the first word
    dict(first=[("AUIPC", dict(rd=20, upper_immediate=0))]),  # a word that may not move
    dict(behind=[("JAL", dict(rd=20, **line_loads._distance("JAL", 2))), NOP]),
])
def test_another_run_keeps_its_words(design, change):
    words, start, end = before(**change)
    old = pack(design, words)
    assert line_loads.split(design, old, range(start, end)) == (old, [])


def test_a_vector_access_that_has_left_its_bank_does_not_keep_a_run(design):
    words, start, end = before(first=[("VSTORE", dict(source=2, rs1=0, immediate=0)), ("DELAY", dict(cycles=32))])
    assert line_loads.split(design, pack(design, words), range(start, end))[1]
    assert line_loads.QUIET >= max(floors(read_table(), design).banks.values())


def test_a_later_reader_of_a_register_gets_its_value(design):
    words, start, end = before(behind=[addi(10, 7, 0), addi(11, 4, 0)])
    old = pack(design, words)
    new, ((_, _, size),) = line_loads.split(design, old, range(start, end))
    line_loads.check(design, old, new, [(start, end, size)])
    # A loop that leaves another value in one of them is refused.
    code = [word for word, in struct.iter_unpack("<I", new)]
    kept = next(pc for pc in reversed(range(start + size)) if line_loads.decode_image(design, new)[pc][1].get("rd") == 7)
    with pytest.raises(ValueError, match="x7 is read behind the loop"):
        line_loads.check(design, old, pack(design, [*code[:kept], addi(0, 0, 0), *code[kept + 1:]]), [(start, end, size)])



def places(part, name):
    return [pc for pc, (other, _) in enumerate(part) if other == name]


def set_field(name, count, step=0, **fields):
    """Change fields of the word STEP words behind the COUNTth word called NAME."""
    return lambda part: part[places(part, name)[count] + step][1].update(fields)


def blank(name, count, step=0):
    return lambda part: part.__setitem__(places(part, name)[count] + step, NOP)


def eighth(part):
    """Eight loads on eight channels, each waited for only one round later."""
    for count, pc in enumerate(places(part, "DMA_LOAD_ANY")):
        part[pc][1].update(channel=count)
    for count, pc in enumerate(places(part, "DMA_WAIT_ANY")):
        part[pc] = NOP if count < 8 else part[pc]


def swapped(part):
    """The first two loads of the loop exchange their places in VMEM."""
    one, two = places(part, "DMA_LOAD_ANY")[:2]
    move = next(pc for pc in range(one + 1, two) if part[pc][1].get("rd") == part[one][1]["local_address_register"])
    part[move][1].update(immediate=0xFF0)


# The words of a load are its wait, the load, the step of its VMEM register, and the step of its DRAM register.
FAULTS = {
    "hole": (set_field("DMA_LOAD_ANY", 3, 3, immediate=128), "once"),
    "duplicate": (set_field("DMA_LOAD_ANY", 0, 2, immediate=0), "once"),
    "swapped line": (swapped, "once"),
    "wrong stride": (set_field("DMA_LOAD_ANY", 1, 2, immediate=32), "once"),
    "short loop": (set_field("BNE", 0, rs1=0, rs2=0), "once"),
    "no drain": (blank("DMA_WAIT_ANY", -1), "in flight"),
    "no wait before a launch": (blank("DMA_WAIT_ANY", 2), "channel 2 is used again before its wait"),
    "eighth launch": (eighth, "used again before its wait|in flight"),
}


def faulty(design, new, start, size, edit):
    part = [(name, dict(operands)) for name, operands in line_loads.decode_image(design, new)[start:start + size]]
    edit(part)
    code = [word for word, in struct.iter_unpack("<I", new)]
    bad = pack(design, [*code[:start], *part, *code[start + size:]])
    assert bad != new
    return bad


@pytest.mark.parametrize("name", FAULTS)
def test_a_planted_fault_in_the_loop_is_refused(design, pair, name):
    old, new, runs = pair
    edit, reason = FAULTS[name]
    with pytest.raises(ValueError, match=reason):
        line_loads.check(design, old, faulty(design, new, runs[0][0], runs[0][2], edit), runs)


def test_no_word_of_the_loop_is_spare(design, pair):
    old, new, ((start, end, size),) = pair
    for at in range(size):
        name, operands = line_loads.decode_image(design, new)[start + at]
        if name == "ADDI" and operands["rd"] == operands["rs1"] and not operands["immediate"]:
            continue  # the address of the first tile ends in zeros
        try:
            line_loads.check(design, old, faulty(design, new, start, size, lambda part: part.__setitem__(at, NOP)), [(start, end, size)])
        except ValueError:
            continue
        pytest.fail(f"word {at} of the loop, {name} {operands}, may be left out")


def test_five_loads_in_flight_are_refused(design):
    words, start, end = before(steps=8)
    five = [addi(9, 0, 32), addi(7, 5, 0), lui(4, BASE >> 12)]
    for half in range(8 * TILE // 32):
        five += [wait(half % 5), load(half % 5, 7, 4, 9), addi(7, 7, 32), addi(4, 4, 8)]
    five += [wait(channel) for channel in range(5)]
    old = pack(design, words)
    tail = words[end:]
    at = len(tail) - 4
    tail[at] = branch("BNE", 6, 0, -(len(five) + at))
    with pytest.raises(ValueError, match="5 loads in flight"):
        line_loads.check(design, old, pack(design, [*words[:start], *five, *tail]), [(start, end, len(five))])


def test_a_drain_that_a_later_wait_hides_is_refused(design):
    # Behind the run another transfer uses channel 3 and waits for it, so no load is lost in the whole image.
    words, start, end = before(behind=[wait(3), load(3, 5, 4, 9), wait(3)])
    old = pack(design, words)
    new, ((_, _, size),) = line_loads.split(design, old, range(start, end))
    with pytest.raises(ValueError, match="channel 3 is still in flight"):
        line_loads.check(design, old, faulty(design, new, start, size, blank("DMA_WAIT_ANY", -1)), [(start, end, size)])


def test_a_transfer_in_flight_at_the_start_is_refused(design, pair):
    old, new, runs = pair
    start, end, size = runs[0]
    with pytest.raises(ValueError, match="in flight before the loop"):
        line_loads.check(design, *(pack(design, [load(6, 5, 0, 5), *struct.unpack(f"<{len(i) // 4}I", i)]) for i in (old, new)),
                         [(start + 1, end + 1, size)])


@pytest.mark.parametrize("inside, reason", [(5, "a jump into"), (0, None)])
def test_a_jump_from_outside_may_reach_only_the_first_word(design, pair, inside, reason):
    """The branch of the round goes to the first word of the run, or into it."""
    old, new, ((start, end, size),) = pair
    images = []
    for image in (old, new):
        code = [word for word, in struct.iter_unpack("<I", image)]
        at = max(pc for pc, (name, _) in enumerate(line_loads.decode_image(design, image)) if name == "BNE")
        code[at] = branch("BNE", 6, 0, start + inside - at)
        images.append(pack(design, code))
    if reason:
        with pytest.raises(ValueError, match=reason):
            line_loads.check(design, *images, [(start, end, size)])
        assert line_loads.split(design, images[0], range(start, end)) == (images[0], [])
    else:
        line_loads.check(design, *images, [(start, end, size)])


@pytest.mark.parametrize("edit, reason", [
    (lambda code: code.__setitem__(0, addi(5, 0, 0)), "word 0 differs"),                         # another base of the tiles
    (lambda code: code.__setitem__(-4, branch("BNE", 6, 0, 6 - len(code))), "differs outside"),  # one word before the run
    (lambda code: code.__setitem__(-4, branch("BNE", 5, 0, 7 - len(code))), "differs outside"),  # another register
    (lambda code: code.__setitem__(-4, branch("BNE", 6, 0, 7 - len(code))), None),               # the branch as it is
    (lambda code: code.append(NOP), "words that are in no run"),
])
def test_a_change_outside_the_runs_is_refused(design, pair, edit, reason):
    old, new, runs = pair
    code = [word for word, in struct.iter_unpack("<I", new)]
    edit(code)
    if reason is None:
        assert pack(design, code) == new
        return
    with pytest.raises(ValueError, match=reason):
        line_loads.check(design, old, pack(design, code), runs)


@pytest.mark.parametrize("offset, size, reason", [
    (48, 32, "a load of 32 bytes at DRAM byte"),    # half a line that lies in two lines
    (0, 64, "a load of 64 bytes"),                  # a whole line in one command
    ((1 << 32) - 32, 64, "a load of 64 bytes"),     # and one that passes the end of the addresses
])
def test_a_command_of_another_shape_is_refused(offset, size, reason):
    with pytest.raises(ValueError, match=reason):
        line_loads._pieces([(None, offset, 0, size)], line_loads.HALF)


def test_a_run_in_a_delay_slot_is_refused(design, pair):
    old, new, ((start, end, size),) = pair
    code = [struct.unpack(f"<{len(image) // 4}I", image) for image in (old, new)]
    images = [pack(design, [*words[:start], branch("BEQ", 5, 6, 1 + length), *words[start:]])
              for words, length in zip(code, (end - start, size))]
    with pytest.raises(ValueError, match="begins in a delay slot"):
        line_loads.check(design, *images, [(start + 1, end + 1, size)])


def test_a_register_that_only_the_next_round_reads_keeps_its_value(design):
    # x20 is read before the run, and the run leaves the size of a tile in it.
    words, start, end = before()
    words[start:end] = [(name, {**row, **{key: 20 for key in ("rd", "rs1", "size_register") if row.get(key) == 9}})
                        for name, row in words[start:end]]
    words[-5] = addi(9, 0, 1)
    words[2:2] = [addi(20, 0, 5)]
    words.insert(4, addi(21, 20, 0))
    at = len(words) - 4
    words[at] = branch("BNE", 6, 0, 3 - at)
    old = pack(design, words)
    new, ((start, end, size),) = line_loads.split(design, old, range(start + 2, end + 2))
    part = line_loads.decode_image(design, new)[start:start + size]
    kept = max(pc for pc, (_, row) in enumerate(part) if row.get("rd") == 20)
    with pytest.raises(ValueError, match="x20 is read behind the loop"):
        line_loads.check(design, old, faulty(design, new, start, size, lambda p: p.__setitem__(kept, NOP)), [(start, end, size)])


@pytest.fixture(scope="module")
def linked(design, pair):
    """The image after the step with its completion, its ABI, and the same words with every tile moved by 1 MiB."""
    from atlas_mlir_native.launch_link import move_ports, port_moves

    _, new, _ = pair
    code = pack(design, [*struct.unpack(f"<{len(new) // 4}I", new)[:-2], addi(1, 0, 1), ("CSRRW", dict(rd=0, rs1=1, csr=0xC10)), HALT])
    base, size = 0x90000000, 2 * STEPS * TILE
    abi = dict(geometry=dict(input_base=base), outputs=[], inputs=[
        dict(address=base + at, bytes=TILE) for at in range(0, size, TILE)])
    words, _ = move_ports(code, abi, port_moves(abi, [port["address"] + (1 << 20) for port in abi["inputs"]]), design)
    loop = dict(streamed_base=base, streamed_bytes=size, steps=STEPS)
    return SimpleNamespace(code=code, loop=loop, moved=words, after={**loop, "streamed_base": base + (1 << 20)})


def transfers(design, code):
    from atlas_mlir.exactness.penguin_model import penguin_binary, run_at

    run, _ = run_at(code, 0x90000000, bytes(2 << 20), max_cycles=200_000, binary=penguin_binary())
    assert run.halt == "ecall"
    return run.dma


def test_every_round_of_a_moved_loop_fills_the_same_slots(design, linked):
    from compile import check_rounds

    before, after = transfers(design, linked.code), transfers(design, pack(design, linked.moved))
    check_rounds(linked.loop, before)
    check_rounds(linked.after, after)
    assert [(row["addr"] + (1 << 20), row["vmem"], row["bytes"]) for row in before] == [
        (row["addr"], row["vmem"], row["bytes"]) for row in after]


@pytest.mark.parametrize("name, fields, reason", [
    ("LUI", dict(upper_immediate=0x90101), "into other places"),  # the base of the tiles moves by one page too many
    ("ADDI", dict(immediate=64), "into other places"),            # the second pass starts at a half line of the first
    ("ADDI", dict(immediate=16), "aligned to a beat"),            # or inside a half line
])
def test_a_broken_address_after_the_move_is_refused(design, linked, name, fields, reason):
    from compile import check_rounds

    words = line_loads.decode_image(design, pack(design, linked.moved))
    at = next(pc for pc, (other, _) in enumerate(words) if other == name)
    if name == "ADDI":  # the second DRAM pointer, which is the first one and 32
        at = next(pc for pc, (other, row) in enumerate(words) if other == name and row["immediate"] == 32 and row["rs1"] not in (0, row["rd"]))
    bad = pack(design, [*linked.moved[:at], (name, {**words[at][1], **fields}), *linked.moved[at + 1:]])
    with pytest.raises((RuntimeError, ValueError), match=reason):
        check_rounds(linked.after, transfers(design, bad))
