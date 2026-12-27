"""An image holds each repeated run of words once, does what it did, and no check follows a run that returns elsewhere."""
import os
import struct
import sys
from pathlib import Path

import pytest
from merlin.contracts import isa, load_design

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import call_runs as runs_tool
from call_blocks import call_blocks
from call_runs import LEAST, call_runs, check_runs
from check_delay_floors import check_floors
from check_dma_ring import check_binary
from compile import check_calls
from transfer_calls import NOP, aimed, call, run_sites, written_out

BASE = 0x90000000


@pytest.fixture(scope="module")
def design():
    return load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))


def program(design, count, odd=None, start=lambda put, index: None, held=lambda put, index: None, stored=9):
    """An image that packs COUNT tiles, the one of ODD with another scale, and its ABI. Half of the addresses need an ADDI.

    START puts words before each tile, and HELD puts some while the store of a tile is on its way. STORED is the register with the
    size of a store, 9 for the packed tile or 10 for twice that.
    """
    modes, code = design.isa["instructions"], []
    rows = {row["id"]: row for row in modes}

    def put(name, **fields):
        code.append(isa.encode(modes, name, {item["name"]: 0 for item in rows[name]["operands"]} | fields))

    def port(index, at, size, dtype, layout):
        return dict(index=index, address=BASE + at * 2048, bytes=size, dtype=dtype, layout=layout)

    put("LUI", rd=4, upper_immediate=0x20)
    put("ADDI", rd=9, rs1=0, immediate=1024)
    put("ADDI", rd=10, rs1=9, immediate=1024)
    for index in range(count):
        start(put, index)
        for name, place, size in ("DMA_LOAD_ANY", index, 10), ("DMA_STORE_ANY", count + index, stored):
            address = BASE + place * 2048
            put("LUI", rd=7, upper_immediate=address + 0x800 >> 12)
            put("ADDI", rd=7, rs1=7, immediate=address & 0xFFF)
            put(name, local_address_register=4, host_address_register=7, size_register=size)
            if name == "DMA_STORE_ANY":
                held(put, index)
            put("DMA_WAIT_ANY")
            if name == "DMA_LOAD_ANY":
                put("SELI", scale_register=3, scale_bits=127 + (index == odd))
                put("VLOAD", destination=2, rs1=4)
                put("DELAY", cycles=40)
                put("VLOAD", destination=3, rs1=4, immediate=8)
                put("DELAY", cycles=40)
                put("VFP8PACK", destination=1, scale_register=3, source=2)
                put("DELAY", cycles=80)
                put("VSTORE", source=1, rs1=4)
                put("DELAY", cycles=40)
    put("ADDI", rd=1, rs1=0, immediate=1)
    put("CSRRW", rd=0, rs1=1, csr=0xC10)
    put("ECALL")
    put("EBREAK")
    abi = dict(schema="atlas.oot.tile-abi.v1", geometry=dict(input_base=BASE),
               inputs=[port(n, n, 2048, "bf16", "bf16_column_halves") for n in range(count)],
               outputs=[port(n, count + n, 1024 * (stored - 8), "fp8_e4m3fn", "row_major") for n in range(count)])
    return struct.pack(f"<{len(code)}I", *code), abi


def unpacked(image):
    return list(struct.unpack(f"<{len(image) // 4}I", image))


def packed(words):
    return struct.pack(f"<{len(words)}I", *words)


def test_equal_runs_have_one_copy(design):
    image, abi = program(design, 8)
    after, (run,), places = call_runs(design, image, BASE)
    assert run["calls"] in (7, 8) and run["addresses"] and len(image) - len(after) >= 4 * LEAST
    assert not check_floors(design, after) and check_binary(after)["status"] == "PASS"
    check_runs(design, image, after)
    check_calls(design, image, after, abi)
    # Each word but the ways of the addresses is where the record says.
    before, words = unpacked(image), unpacked(after)
    assert all(word == words[at] for word, at in zip(before, places, strict=True) if word & 0x7F not in (0x13, 0x37))
    # Another pass finds nothing more to share.
    assert call_runs(design, after, BASE)[0] == after


def test_only_equal_runs_that_save_words_are_shared(design):
    image, abi = program(design, 8, odd=3)
    after, runs, places = call_runs(design, image, BASE)
    check_runs(design, image, after)
    check_calls(design, image, after, abi)
    before, words = unpacked(image), unpacked(after)
    scales = [pc for pc, word in enumerate(before) if word != before[4 + 3] and word & 0x1FFFF == before[4 + 3] & 0x1FFFF]
    assert all(before[pc] == words[places[pc]] for pc in scales)
    small, _ = program(design, 1)
    assert call_runs(design, small, BASE) == (small, [], range(len(small) // 4))


def test_a_changed_word_or_a_register_in_use_is_refused(design):
    """The results on random operands hide many vector words, and a lost wait shows on the chip only."""
    image, abi = program(design, 8)
    after, (run,), _ = call_runs(design, image, BASE)
    check_runs(design, image, after)
    words, link = unpacked(after), unpacked(after)[run["word"] + run["words"]] >> 15 & 31
    for pc, word in enumerate(words):
        for other in {0x13, words[pc - 1], word ^ 1 << pc % 32, word ^ 1 << 31 - pc % 32} - {word}:
            with pytest.raises(ValueError):
                check_runs(design, image, packed([*words[:pc], other, *words[pc + 1:]]))
    # The image writes register 1 behind the last call, so the results do not show that a call takes it.
    names = {word >> 7 & 31 for word in words[:run["word"]]
             if word & 0x7F == 0x37 and word >> 7 & 31 not in {w >> 7 & 31 for w in unpacked(image) if w & 0x7F == 0x37}}
    for old in {link, *names}:
        taken = [word & ~0xF80 | 1 << 7 if word & 0x7F in (0x13, 0x37, 0x6F) and word >> 7 & 31 == old else word for word in words]
        taken = [word & ~0xF8000 | 1 << 15 if word & 0x7F in (0x13, 0x67) and word >> 15 & 31 == old else word for word in taken]
        check_calls(design, image, packed(taken), abi)
        with pytest.raises(ValueError, match="in use" if old == link else "another word"):
            check_runs(design, image, packed(taken))


@pytest.mark.parametrize("slot", ["address", "return"])
def test_a_run_puts_no_part_of_an_address_or_return_in_a_delay_slot(design, slot):
    """A taken branch runs the word in its slot and skips the one behind it."""
    modes = design.isa["instructions"]
    rows = {row["id"]: row for row in modes}

    def word(name, **fields):
        return isa.encode(modes, name, {item["name"]: 0 for item in rows[name]["operands"]} | fields)

    halt = [word("ADDI", rd=1, immediate=1), word("CSRRW", rs1=1, csr=0xC10), word("ECALL"), word("EBREAK")]
    back, store = 0x100067 | 9 << 15, word("SW", rs2=7)
    if slot == "address":
        branch, address = aimed(word("BEQ"), 3), (word("LUI", rd=8, upper_immediate=0x25), word("ADDI", rd=8, rs1=8, immediate=4))
        before = [branch, word("LUI", rd=7, upper_immediate=0x25), word("ADDI", rd=7, rs1=7, immediate=4), NOP, store, *halt]
        after = [*address, call(9, 6), NOP, *halt, branch, word("ADDI", rd=7, rs1=8), NOP, NOP, store, back, NOP]
    else:
        loop = [word("ADDI", rd=7, rs1=7, immediate=0xFFF), aimed(word("BNE", rs1=7), -1)]
        before = [word("ADDI", rd=7, immediate=2), *loop, word("ADDI", rd=6, rs1=6, immediate=1), store, *halt]
        after = [before[0], call(9, 8), NOP, *before[3:], *loop, back, NOP]
    with pytest.raises(ValueError, match="skip the ADDI" if slot == "address" else "in the delay slot of a jump"):
        check_runs(design, packed(before), packed(after))


@pytest.mark.parametrize("fault, reason", [
    ("address", "moves other bytes|computes something else"), ("return", "a JAL that links calls no run"),
    ("past", "a JAL that links calls no run"), ("jalr", "a run holds another JALR"),
    ("into", "a jump into or out of a run"), ("link", "a run changes its link"),
    ("entry", "a JAL that links calls no run|runs on into it"),
])
def test_a_wrong_call_is_refused(design, fault, reason):
    image, abi = program(design, 8)
    after, (run,), _ = call_runs(design, image, BASE)
    words = unpacked(after)
    first, last = run["word"], run["word"] + run["words"]
    site = next(pc for pc, word in enumerate(words) if word & 0xFFF == words_link(words, last))
    if fault == "address":
        words[next(pc for pc in range(site, 0, -1) if words[pc] & 0x7F == 0x37)] += 1 << 12
    elif fault == "return":
        words[last] ^= 1 << 15
    elif fault == "past":
        words[last] += 1 << 20
    elif fault == "into":
        words[2] = 0x63 | ((first - 2) & 15) << 8 | (first - 2 >> 4 & 63) << 25
    elif fault == "jalr":
        words[first + 1] = 0x100067 | 19 << 15
    elif fault == "link":
        words[first + 1] = 0x13 | (words[last] >> 15 & 31) << 7
    else:
        words[site] += 1 << 21
    with pytest.raises(ValueError, match=reason):
        check_calls(design, image, packed(words), abi)


def test_a_moved_transfer_is_refused_where_the_results_hide_it(design):
    """Each tile also goes to a place that nothing reads, so the address of this load shows only in the transfers."""
    def unread(put, index):
        put("LUI", rd=5, upper_immediate=0x21)
        put("LUI", rd=7, upper_immediate=BASE + index * 2048 + 0x800 >> 12)
        put("ADDI", rd=7, rs1=7, immediate=index * 2048 & 0xFFF)
        put("DMA_LOAD_ANY", local_address_register=5, host_address_register=7, size_register=10)
        put("DMA_WAIT_ANY")

    image, abi = program(design, 8, start=unread)
    after, (run,), _ = call_runs(design, image, BASE)
    check_runs(design, image, after)
    check_calls(design, image, after, abi)
    words, faults = unpacked(after), []
    for pc in range(run["word"]):
        if words[pc] & 0x7F == 0x37 and words[pc] >= BASE:
            with pytest.raises(ValueError) as error:
                check_calls(design, image, packed([*words[:pc], words[pc] + (1 << 12), *words[pc + 1:]]), abi)
            faults.append(str(error.value))
    assert "the image with calls moves other bytes" in faults


def test_a_run_holds_no_part_of_a_loop(design):
    """The loops before the tiles differ in the word that they go back to, so the rest of each would be a run."""
    def loop(put, index):
        put("ADDI", rd=11, rs1=0, immediate=2)
        put("ADDI", rd=12, rs1=0, immediate=index)
        for _ in range(LEAST):
            put("ADDI", rd=12, rs1=12, immediate=1)
        put("ADDI", rd=11, rs1=11, immediate=0xFFF)
        back = aimed(0x63, -LEAST - 2)
        put("BNE", rs1=11, rs2=0, immediate_4_1=back >> 8 & 15, immediate_10_5=back >> 25 & 63,
            immediate_11=back >> 7 & 1, immediate_12=back >> 31)
        put("ADDI")

    image, abi = program(design, 8, start=loop)
    after, runs, _ = call_runs(design, image, BASE)
    assert runs
    check_runs(design, image, after)
    check_calls(design, image, after, abi)


def test_a_call_keeps_its_distance_from_a_scalar_load(design):
    """The words behind each load are equal, but a call there would write a register in the cycle of the load."""
    image, abi = program(design, 8, start=lambda put, index: put("LW", rd=13, rs1=0, immediate=4 * index))
    after, runs, _ = call_runs(design, image, BASE)
    assert runs
    check_runs(design, image, after)
    check_calls(design, image, after, abi)


@pytest.mark.parametrize("between", ["a jump before the LUI", "a jump to the ADDI", "a call"])
def test_a_call_states_a_whole_address_only_where_no_other_path_or_reader_is(design, between):
    """An ADDI that some path does not take, or that follows a transfer from the address of the LUI, stays in the run."""
    def block(put, index):
        page = (BASE >> 12) + index % 6
        if between == "a jump to the ADDI":
            put("LUI", rd=7, upper_immediate=page)
            put("BEQ", immediate_4_1=3)
            put("ADDI")
        elif between == "a jump before the LUI":
            put("BEQ", immediate_4_1=3)
        put("LUI", rd=7, upper_immediate=page)
        if between == "a call":
            put("DMA_LOAD_ANY", local_address_register=4, host_address_register=7, size_register=9)
            put("DMA_WAIT_ANY")
        put("ADDI", rd=7, rs1=7, immediate=1024)
        put("DMA_LOAD_ANY", local_address_register=4, host_address_register=7, size_register=9)
        put("DMA_WAIT_ANY")

    image, abi = program(design, 8, start=block)
    if between == "a call":  # The routine needs one size for all blocks, and the last load of a tile brings all of it.
        image, _, places = call_blocks(design, packed([
            word & ~(31 << 20) | 10 << 20 if word & 0x7F == 0x7B else word for word in unpacked(image)]))
        abi["outputs"] = [dict(port, bytes=2048, dtype="bf16", layout="bf16_column_halves") for port in abi["outputs"]]
        assert places
    after, runs, _ = call_runs(design, image, BASE)
    assert runs
    check_runs(design, image, after)
    check_calls(design, image, after, abi)


def test_a_run_starts_at_no_delay_slot(design):
    """The tiles load and store a block in turn, so the words behind the calls of the two routines are equal."""
    def block(put, index):
        address = BASE + (index + 8 * (index % 2)) * 2048
        put("LUI", rd=7, upper_immediate=address + 0x800 >> 12)
        put("ADDI", rd=7, rs1=7, immediate=address & 0xFFF)
        put("DMA_STORE_ANY" if index % 2 else "DMA_LOAD_ANY", local_address_register=4, host_address_register=7, size_register=10)
        put("DMA_WAIT_ANY")

    image, abi = program(design, 8, start=block)
    # The routines need one size for all blocks.
    image, _, places = call_blocks(design, packed([
        word & ~(31 << 20) | 10 << 20 if word & 0x7F == 0x7B else word for word in unpacked(image)]))
    abi["outputs"] = [dict(port, bytes=2048, dtype="bf16", layout="bf16_column_halves") for port in abi["outputs"]]
    after, runs, _ = call_runs(design, image, BASE)
    assert places and runs
    check_runs(design, image, after)
    check_calls(design, image, after, abi)


def test_a_call_can_break_a_floor_that_the_program_keeps(design):
    """The load writes the register bank of the sum in the cycles behind it, and a call between the two delays that."""
    def sums(put, index):
        put("VREDSUM_BF16", destination=4, source=2)
        put("DELAY", cycles=57)
        put("ADDI", rd=12, rs1=0, immediate=index)
        put("VLOAD", destination=37, rs1=4)
        put("DELAY", cycles=150)

    image, _ = program(design, 8, start=sums)
    after, runs, _ = call_runs(design, image, BASE)
    assert runs and not check_floors(design, image) and check_floors(design, after)


def test_a_run_can_return_while_a_transfer_is_on_its_way(design):
    image, abi = program(design, 8, held=lambda put, index: put("ADDI", rd=12, rs1=0, immediate=index))
    after, (run,), _ = call_runs(design, image, BASE)
    assert unpacked(after)[run["word"]] & 0x7F == 0x7B  # Its first word waits for the store before the call.
    check_runs(design, image, after)
    check_calls(design, image, after, abi)


def test_a_scale_register_is_no_link(design):
    """SELI writes a scale register, which can have the number of the link."""
    image, _ = program(design, 8)
    after, (run,), _ = call_runs(design, image, BASE)
    words = unpacked(after)
    words[run["word"] + 1] = 0x7003 | (words[run["word"] + run["words"]] >> 15 & 31) << 7
    assert len(written_out(words)[0]) > len(words)


def words_link(words, last):
    """The low bits of the JAL that calls the run whose JALR is word LAST."""
    return 0x6F | (words[last] >> 15 & 31) << 7


def blind(image):
    """IMAGE with the scale of the odd tile like the others."""
    words = unpacked(image)
    usual, other = words[4 + 3], next(word for word in words if word & 0x7F == words[7] & 0x7F and word != words[7])
    return packed([usual if word == other else word for word in words])


def test_runs_with_one_mark_are_compared(design, monkeypatch):
    image, abi = program(design, 8, odd=3)
    build = runs_tool._Runs.__init__

    def alike(self, design, image, base):
        build(self, design, blind(image), base)
        marks = self.marks
        build(self, design, image, base)
        self.marks = marks

    monkeypatch.setattr(runs_tool._Runs, "__init__", alike)
    after, runs, _ = call_runs(design, image, BASE)
    assert runs
    check_runs(design, image, after)
    check_calls(design, image, after, abi)


def test_a_run_with_one_other_word_is_not_equal(design, monkeypatch):
    """A search that takes such a run for an equal one gives an image that the check refuses."""
    image, abi = program(design, 8, odd=3)
    build = runs_tool._Runs.__init__
    monkeypatch.setattr(runs_tool._Runs, "__init__", lambda self, design, image, base: build(self, design, blind(image), base))
    after, runs, _ = call_runs(design, image, BASE)
    assert runs
    with pytest.raises(ValueError, match="computes something else"):
        check_calls(design, image, after, abi)


@pytest.mark.parametrize("other", ({}, {5: 4096}, {1: 0, 5: 0}), ids=("one form", "two forms", "some whole"))
def test_a_run_has_a_copy_for_each_way_to_load_its_tiles(design, monkeypatch, other):
    from dataclasses import dataclass

    from atlas_mlir.exactness.penguin_model import run_at
    from atlas_mlir_native.launch_link import _tool, by_call, in_place, join_images, moved_transfers, port_moves, row_spans

    @dataclass(frozen=True)
    class Image:
        code: bytes
        abi: dict

    def common(put, index):
        """Each call also loads tile 8, whose address stands in the run."""
        put("LUI", rd=7, upper_immediate=BASE + 16 * 2048 >> 12)
        put("DMA_LOAD_ANY", local_address_register=4, host_address_register=7, size_register=10)
        put("DMA_WAIT_ANY")

    # Tile 3 stands behind the call of a run and in none.
    code, abi = program(design, 8, odd=3, start=common, stored=10)
    abi["inputs"].append(dict(abi["inputs"][0], index=8, address=BASE + 16 * 2048))
    alone, _, _ = call_blocks(design, code)
    image = Image(call_runs(design, alone, BASE)[0], abi)
    wanted = dict.fromkeys(range(9), 1536) | other
    ready = in_place(image, wanted, design)
    assert {i: port["step"] for i, port in enumerate(ready.abi["inputs"])} == wanted
    assert len({*run_sites(unpacked(ready.code))[0].values()}) == len({*wanted.values()})
    # Tiles in place start at half a line, and the whole ones lie behind them.
    inputs = [dict(port, address=BASE + 0xA020 + 64 * i, reserved=0) if port["step"] else
              dict(port, address=BASE + 0x30020 + 2048 * i) for i, port in enumerate(ready.abi["inputs"])]
    places = [port["address"] for port in (*inputs, *abi["outputs"])]
    linked = join_images([("image", ready.code, ready.abi)], [places], design)

    def ran(code, ports):
        memory = bytearray(0x40000)
        for i, port in enumerate(ports):
            # Each tile has a value of its own in each half line.
            tile = b"".join(struct.pack("<H", 0x3C00 + 64 * i + half) * 16 for half in range(64))
            for at, row in row_spans(port, tile):
                memory[at - BASE:at - BASE + len(row)] = row
        found, after = run_at(code, BASE, bytes(memory), max_cycles=200_000)
        assert found.halt == "ecall"
        return found.dma, after[8 * 2048:16 * 2048]

    dma, stored = ran(alone, abi["inputs"])
    moved = by_call(moved_transfers(dma, port_moves(abi, places), inputs), inputs)

    def same(code, ports=inputs):
        """Whether CODE moves what the image before both steps moves, and stores the same."""
        dma, found = ran(code, ports)
        return by_call([(row["op"], row["addr"], row["vmem"], row["bytes"]) for row in dma], inputs) == moved, found == stored

    assert same(linked) == (True, True)
    assert same(linked, [inputs[1], inputs[0], *inputs[2:]]) == (True, False)
    if other:  # A call of the copy for another way loads other bytes.
        words = unpacked(linked)
        calls, _ = run_sites(words)
        one = next(pc for pc, to in calls.items() if to != calls[min(calls)])
        words[one] = aimed(words[one], calls[min(calls)] - one)
        assert same(packed(words)) == (False, False)
    # Where the DMA order check cannot follow the copies, the image stays as it came, with one.
    monkeypatch.setattr(_tool("check_dma_ring"), "check_binary", lambda code: dict(status="REFUSED"))
    assert in_place(image, wanted, design) is image
