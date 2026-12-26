"""A run of words that an image repeats has one copy, and the image does what it did."""
import os
import struct
import sys
from pathlib import Path

import pytest
from merlin.contracts import isa, load_design

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from call_runs import call_runs
from check_delay_floors import check_floors
from check_dma_ring import check_binary
from transfer_calls import written_out


@pytest.fixture(scope="module")
def design():
    return load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))


def repeated(design, count, last=0):
    """An image that loads COUNT tiles, doubles each, and stores it elsewhere, and the words of its DRAM addresses."""
    modes, code, constants = design.isa["instructions"], [], []
    rows = {row["id"]: row for row in modes}

    def put(name, **fields):
        code.append(isa.encode(modes, name, {item["name"]: 0 for item in rows[name]["operands"]} | fields))

    put("LUI", rd=4, upper_immediate=0x20)
    put("ADDI", rd=9, immediate=1024)
    for index in range(count):
        for name, place in ("DMA_LOAD_ANY", 0x90000 + index), ("DMA_STORE_ANY", 0x91000 + index):
            constants.append((len(code),))
            put("LUI", rd=7, upper_immediate=place)
            put(name, local_address_register=4, host_address_register=7, size_register=9)
            put("DMA_WAIT_ANY")
            put("VLOAD", destination=1, rs1=4)
            put("DELAY", cycles=40 + (last if index == count - 1 else 0))
            put("VSTORE", source=1, rs1=4)
            put("DELAY", cycles=40)
    put("ADDI")
    put("ECALL")
    return struct.pack(f"<{len(code)}I", *code), constants


def test_equal_runs_have_one_copy_and_the_same_program(design):
    image, constants = repeated(design, 6)
    after, runs = call_runs(design, image, constants)
    (run,) = runs
    assert run["calls"] == 6 and run["ports"] and len(after) < len(image)
    words = list(struct.unpack(f"<{len(after) // 4}I", after))
    flat, _ = written_out(words)
    assert not check_floors(design, after) and check_binary(after)["status"] == "PASS"
    # The words of the image are all there and in their order, but for the ways that an address takes.
    kept = [word for at, word in enumerate(struct.unpack(f"<{len(image) // 4}I", image)) if (at,) not in constants]
    rest = iter(flat)
    assert all(word in rest for word in kept)


def test_a_run_with_another_word_is_no_copy(design):
    image, constants = repeated(design, 2, last=1)
    _, runs = call_runs(design, image, constants)
    assert not runs or all(row["words"] < 14 for row in runs)


def test_a_call_into_a_run_that_does_not_return_is_refused(design):
    image, constants = repeated(design, 6)
    after, _ = call_runs(design, image, constants)
    words = list(struct.unpack(f"<{len(after) // 4}I", after))
    words[next(at for at, word in enumerate(words) if word & 0x707F == 0x67)] ^= 1 << 15
    with pytest.raises(ValueError, match="calls no run"):
        written_out(words)
