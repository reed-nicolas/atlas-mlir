"""An image holds each repeated run of words once, does what it did, and no check follows a run that returns elsewhere."""
import os
import struct
import sys
from pathlib import Path

import pytest
from merlin.contracts import isa, load_design

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import call_runs as runs_tool
from call_runs import LEAST, call_runs
from check_delay_floors import check_floors
from check_dma_ring import check_binary
from compile import check_calls
from transfer_calls import written_out

BASE = 0x90000000


@pytest.fixture(scope="module")
def design():
    return load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))


def program(design, count, odd=None):
    """An image that packs COUNT tiles, the one of ODD with another scale, and its ABI. Half of the addresses need an ADDI."""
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
        for name, place, size in ("DMA_LOAD_ANY", index, 10), ("DMA_STORE_ANY", count + index, 9):
            address = BASE + place * 2048
            put("LUI", rd=7, upper_immediate=address + 0x800 >> 12)
            put("ADDI", rd=7, rs1=7, immediate=address & 0xFFF)
            put(name, local_address_register=4, host_address_register=7, size_register=size)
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
    put("ADDI")
    put("ECALL")
    put("EBREAK")
    abi = dict(schema="atlas.oot.tile-abi.v1", geometry=dict(input_base=BASE), inputs=[port(n, n, 2048, "bf16", "bf16_column_halves") for n in range(count)],
               outputs=[port(n, count + n, 1024, "fp8_e4m3fn", "row_major") for n in range(count)])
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
    check_calls(design, image, after, abi)
    # Each word but the ways of the addresses is where the record says.
    before, words = unpacked(image), unpacked(after)
    assert all(word == words[at] for word, at in zip(before, places, strict=True) if word & 0x7F not in (0x13, 0x37))
    # Another pass finds nothing more to share.
    assert call_runs(design, after, BASE)[0] == after


def test_only_equal_runs_that_save_words_are_shared(design):
    image, abi = program(design, 8, odd=3)
    after, runs, places = call_runs(design, image, BASE)
    check_calls(design, image, after, abi)
    before, words = unpacked(image), unpacked(after)
    scales = [pc for pc, word in enumerate(before) if word != before[4 + 3] and word & 0x1FFFF == before[4 + 3] & 0x1FFFF]
    assert all(before[pc] == words[places[pc]] for pc in scales)
    small, _ = program(design, 1)
    assert call_runs(design, small, BASE) == (small, [], range(len(small) // 4))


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


def test_a_run_with_one_other_word_is_not_equal(design, monkeypatch):
    """A search that takes such a run for an equal one gives an image that the check refuses."""
    image, abi = program(design, 8, odd=3)
    build = runs_tool._Runs.__init__

    def blind(self, *args):
        """The scale of the odd tile looks like the others."""
        words = unpacked(args[1])
        usual, other = words[4 + 3], next(word for word in words if word & 0x7F == words[7] & 0x7F and word != words[7])
        build(self, args[0], packed([usual if word == other else word for word in words]), *args[2:])

    monkeypatch.setattr(runs_tool._Runs, "__init__", blind)
    after, runs, _ = call_runs(design, image, BASE)
    assert runs
    with pytest.raises(ValueError, match="computes something else"):
        check_calls(design, image, after, abi)
