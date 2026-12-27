"""Join images made of a few real instruction words, and refuse the joins that would run wrong."""
import os
from contextlib import nullcontext
from dataclasses import make_dataclass, replace
from pathlib import Path
import re
import struct
from types import SimpleNamespace

import pytest
from merlin.compiler.frontend import ir
from merlin.contracts import isa, load_design

from atlas_mlir_native import launch_link
from atlas_mlir_native.launch_link import (
    SLOT_BYTES, WINDOW, check_kept, check_stored, fill_launches, in_place, join_images, kept_tiles, launch_groups,
    link_launch, moved_transfers, odd_ports, place_launches, plan_launches, symbol)

Image = make_dataclass("Image", ["code", "abi"], frozen=True)
BASE, BANK = 0x90000000, 256 << 10
GRAPH = """
func.func private @a(tensor<32x32xbf16>) -> tensor<32x32xbf16>
func.func private @host(tensor<32x32xbf16>) -> tensor<32x32xbf16>
func.func private @b(tensor<32x32xbf16>, tensor<32x32xbf16>) -> tensor<32x32xbf16>
func.func @main(%x: tensor<32x32xbf16>) -> tensor<32x32xbf16> {
  %0 = func.call @a(%x) : (tensor<32x32xbf16>) -> tensor<32x32xbf16>
  %1 = func.call @b(%x, %0) : (tensor<32x32xbf16>, tensor<32x32xbf16>) -> tensor<32x32xbf16>
  %2 = func.call @host(%1) : (tensor<32x32xbf16>) -> tensor<32x32xbf16>
  %3 = func.call @a(%2) : (tensor<32x32xbf16>) -> tensor<32x32xbf16>
  func.return %3 : tensor<32x32xbf16>
}
"""


@pytest.fixture(scope="module")
def design():
    return load_design(Path(os.environ.get(
        "ATLAS_MERLIN_SPEC", Path(__file__).resolve().parents[2] / "merlin/examples/designs/atlas/spec")))


COMPLETION = ("CSRRW", dict(rd=0, rs1=1, csr=0xC10)), ("ECALL", {})


def program(design, inputs, *, wait_store=True, first=(), early=(), late=(), end=COMPLETION):
    """Load each input port and store one output port, as the compiler numbers them.

    FIRST words come first, EARLY words between the last address and its DMA, and LATE words after all DMAs.
    """
    modes = design.isa["instructions"]
    words = [*first, ("LUI", dict(rd=9, upper_immediate=1)), ("ADDI", dict(rd=9, rs1=9, immediate=2048)),
             ("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0)), ("LUI", dict(rd=4, upper_immediate=32))]
    ports = []
    for index in range(inputs + 1):
        address, store = BASE + 2048 * index, index == inputs
        words.append(("LUI", dict(rd=7, upper_immediate=address + 0x800 >> 12)))
        if address & 0xFFF:
            words.append(("ADDI", dict(rd=7, rs1=7, immediate=address & 0xFFF)))
        words += early if store else ()
        words.append(("DMA_STORE_ANY" if store else "DMA_LOAD_ANY", dict(
            channel=index, host_address_register=7, local_address_register=4, size_register=9)))
        if wait_store or not store:
            words.append(("DMA_WAIT_ANY", dict(channel=index)))
        ports.append(dict(index=0 if store else index, address=address, bytes=2048, dtype="bf16", layout="bf16_column_halves"))
    words += late
    words += [("ADDI", dict(rd=1, rs1=0, immediate=1)), *end]
    code = struct.pack(f"<{len(words)}I", *(isa.encode(modes, name, operands) for name, operands in words))
    abi = dict(geometry=dict(input_base=BASE), inputs=ports[:-1], outputs=ports[-1:])
    return Image(code=code, abi=abi)


def decoded(design, code):
    return [isa.decode(design.isa["instructions"], word) for word, in struct.iter_unpack("<I", code)]


def transfers(design, code):
    registers, found = {}, []
    for name, row in decoded(design, code):
        if name == "LUI":
            registers[row["rd"]] = row["upper_immediate"] << 12
        elif name == "ADDI":
            registers[row["rd"]] = registers.get(row["rs1"], 0) + (row["immediate"] ^ 0x800) - 0x800
        elif name in ("DMA_LOAD_ANY", "DMA_STORE_ANY"):
            found.append((name, registers[row["host_address_register"]]))
    return found


def link(calls, images, design, constants=frozenset(), end=0, buffers=None):
    """Link one launch whose images may use all of VMEM themselves, so that each port has its place in DRAM."""
    table, _ = place_launches([calls], images, dict.fromkeys(images, (set(), [(0, WINDOW.capacity_bytes)])), constants, end)
    return link_launch(calls, images, design, table, buffers)


@pytest.fixture
def linked(design):
    module = ir.parse(GRAPH)
    calls = list(ir.entry_function(module).body.block.ops)[:-1]
    images = {"a": (program(design, 1), None), "b": (program(design, 2), None)}
    return calls, images, module


def test_adjacent_images_share_one_launch_and_a_stored_tensor(design, linked):
    calls, images, _ = linked
    groups = launch_groups(calls, images, 1 << 17, design)
    assert groups == [calls[:2], calls[2:3], calls[3:]]
    launch = link(groups[0], images, design)
    slot = [BASE + SLOT_BYTES * i for i in range(3)]
    load, store = "DMA_LOAD_ANY", "DMA_STORE_ANY"
    assert transfers(design, launch.code) == [
        (load, slot[0]), (store, slot[1]), (load, slot[0]), (load, slot[1]), (store, slot[2])]
    # The host writes %x once and reads back only the tensor that the host call uses.
    assert [port["address"] for _, port in launch.inputs] == slot[:1]
    assert [port["address"] for _, port in launch.outputs] == slot[2:]
    assert [port["address"] for port in launch.stored] == slot[1:]
    names = [name for name, _ in decoded(design, launch.code)]
    assert names.count("ECALL") == names.count("CSRRW") == 1 and names[-1] == "ECALL"


def test_a_launch_of_one_image_keeps_its_words(design, linked):
    calls, images, _ = linked
    launch = link(calls[3:], images, design)
    assert launch.code == images["a"][0].code and launch.ports[0] == {
        role: images["a"][0].abi[role] for role in ("inputs", "outputs")}


def test_instruction_memory_ends_a_launch(design, linked):
    calls, images, _ = linked
    size = len(images["a"][0].code) + len(images["b"][0].code)
    assert launch_groups(calls, images, size, design)[0] == calls[:2]
    assert launch_groups(calls, images, size - 4, design)[:2] == [calls[:1], calls[1:2]]
    assert launch_groups(calls, images, 0, design) == [[call] for call in calls]


def test_a_wait_that_the_move_drops_is_refused(design, linked, monkeypatch):
    calls, images, _ = linked
    move = launch_link.move_ports

    def dropping(code, *args):
        words, addresses = move(code, *args)
        wait = next(i for i, (name, _) in enumerate(decoded(design, code)) if name == "DMA_WAIT_ANY")
        words[wait] = isa.encode(design.isa["instructions"], *NOP)
        return words, addresses

    monkeypatch.setattr(launch_link, "move_ports", dropping)
    with pytest.raises(RuntimeError, match="DMA_STORE_ANY comes before the wait of an earlier DMA"):
        link(calls[:2], images, design)


def test_a_transfer_outside_the_ports_is_refused(design, linked):
    calls, images, _ = linked
    images["a"][0].abi["outputs"][0]["address"] += 8192
    with pytest.raises(ValueError, match="leaves its port"):
        link(calls[:2], images, design)


NOP = "ADDI", dict(rd=0, rs1=0, immediate=0)


def branch(words):
    offset = words & 0xFFF
    return "BLT", dict(rs1=0, rs2=9, immediate_4_1=offset & 15, immediate_10_5=offset >> 4 & 63,
                       immediate_11=offset >> 10 & 1, immediate_12=offset >> 11)


def on_data(words, name="BNE"):
    """A branch that compares zero with x5, which the walk does not know."""
    return name, dict(branch(words)[1], rs1=0, rs2=5)


UPPER = "LUI", dict(rd=7, upper_immediate=0x90001)
STORE = "DMA_STORE_ANY", dict(channel=1, host_address_register=7, local_address_register=4, size_register=9)


@pytest.mark.parametrize("early, late, message", [
    # A branch on data skips a second LUI, so two different words can set the address of the store.
    ([on_data(3), NOP, UPPER], [], "the ways of a branch disagree on the host address register"),
    ([], [branch(2), NOP, ("SW", dict(rs1=0, rs2=7, immediate_low=0, immediate_high=0))], "SW reads a DRAM address"),
    ([], [("ECALL", {}), NOP], "the image has 2 ECALL words and not one"),
    ([], [branch(5), NOP, NOP], "ECALL halts without its completion"),
])
def test_words_that_a_move_could_break_are_refused(design, linked, early, late, message):
    calls, images, _ = linked
    images["a"] = program(design, 1, early=early, late=late), None
    with pytest.raises(ValueError, match=message):
        link(calls[:2], images, design)


def test_the_record_rebuilds_the_launch(design, linked):
    calls, images, _ = linked
    launch = link(calls[:2], images, design)
    members = [(name, images[name][0].code, images[name][0].abi) for name in launch.record["images"]]
    assert join_images(members, launch.record["addresses"], design) == launch.code
    assert join_images(members[::-1], launch.record["addresses"][::-1], design) != launch.code


def test_a_layout_change_between_images_ends_the_launch(design, linked):
    calls, images, _ = linked
    images["b"][0].abi["inputs"][1]["layout"] = "row_major"
    assert launch_groups(calls, images, 1 << 17, design) == [[call] for call in calls]


def test_a_constant_in_two_layouts_ends_no_launch(design, linked):
    calls, images, _ = linked
    images["b"][0].abi["inputs"][0]["layout"] = "row_major"
    moves = {}
    constants, end = frozenset(calls[0].arguments), 0xC0000000
    assert launch_groups(calls, images, 1 << 17, design, moves)[:2] == [calls[:1], calls[1:2]]
    assert launch_groups(calls, images, 1 << 17, design, moves, constants)[0] == calls[:2]
    launch = link(calls[:2], images, design, constants, end)
    first = end - 2 * SLOT_BYTES
    load, store = "DMA_LOAD_ANY", "DMA_STORE_ANY"
    assert transfers(design, launch.code) == [(load, first), (store, BASE), (load, first + SLOT_BYTES),
                                              (load, BASE), (store, BASE + SLOT_BYTES)]
    assert not launch.inputs and [port["address"] for _, port in launch.constants] == [first, first + SLOT_BYTES]


def test_an_image_that_reads_one_tensor_twice_gets_both_ports(design):
    module = ir.parse(GRAPH.replace("@b(%x, %0)", "@b(%0, %0)"))
    calls = list(ir.entry_function(module).body.block.ops)[:-1]
    images = {"a": (program(design, 1), None), "b": (program(design, 2), None)}
    assert [port["address"] for _, port in link(calls[1:2], images, design).inputs] == [BASE, BASE + 2048]
    joined = link(calls[:2], images, design)
    assert [address for _, address in transfers(design, joined.code)][2:4] == [BASE + SLOT_BYTES] * 2


def test_a_reader_at_the_head_of_a_loop_is_refused(design, linked):
    calls, images, _ = linked
    store = "SW", dict(rs1=0, rs2=7, immediate_low=0, immediate_high=0)
    length = len(program(design, 1).code) // 4 - 3
    images["a"] = program(design, 1, first=[store], late=[branch(-1 - length), NOP]), None
    with pytest.raises(ValueError, match="SW reads a DRAM address"):
        link(calls[:2], images, design)


@pytest.mark.parametrize("end, message", [
    ((branch(-3), *COMPLETION), "CSRRW halts without its completion"),
    ((("CSRRW", dict(rd=0, rs1=1, csr=0xC11)), ("ECALL", {})), "does not end by publishing its completion"),
    ((COMPLETION[0], NOP), "the image has 0 ECALL words and not one"),
])
def test_an_image_must_end_with_its_completion(design, linked, end, message):
    calls, images, _ = linked
    images["a"] = program(design, 1, end=end), None
    with pytest.raises(ValueError, match=message):
        link(calls[:2], images, design)


def test_a_store_in_flight_at_a_seam_is_refused(design, linked):
    """The next image waits for the channel first, so the joined words alone pass the check."""
    calls, images, _ = linked
    a = program(design, 1, wait_store=False)
    b = program(design, 2, first=[WAIT_STORE])
    images.update(a=(a, None), b=(b, None))
    assert launch_link._tool("check_dma_ring").check_binary(a.code[:-8] + b.code)["status"] == "PASS"
    with pytest.raises(ValueError, match="image a, DMA order check failed"):
        link(calls[:2], images, design)


def test_a_result_that_is_read_too_soon_at_a_seam_is_refused(design, linked):
    calls, images, _ = linked
    images["a"] = program(design, 1, late=[("LW", dict(rd=5, rs1=0, immediate=0))]), None
    images["b"] = program(design, 2, first=[("ADDI", dict(rd=6, rs1=5, immediate=0))]), None
    with pytest.raises(ValueError, match="floor violation in the launch of a, b: "):
        link(calls[:2], images, design)


def test_a_port_takes_as_many_slots_as_it_needs(design, linked):
    calls, images, _ = linked
    images["a"][0].abi["outputs"][0]["bytes"] = 2 * SLOT_BYTES
    assert link(calls[:2], images, design).record["addresses"][1] == [BASE, BASE + SLOT_BYTES, BASE + 3 * SLOT_BYTES]


def test_an_image_that_reads_one_tensor_in_two_layouts_runs_alone(design):
    module = ir.parse(GRAPH.replace("@b(%x, %0)", "@b(%0, %0)"))
    calls = list(ir.entry_function(module).body.block.ops)[:-1]
    images = {"a": (program(design, 1), None), "b": (program(design, 2), None)}
    images["b"][0].abi["inputs"][1]["layout"] = "row_major"
    assert launch_groups([calls[1], calls[3]], images, 1 << 17, design) == [[calls[1]], [calls[3]]]


@pytest.mark.parametrize("ports", [
    [(BASE, 64), (BASE, 64)], [(BASE, 128), (BASE + 32, 32)], [(BASE + 64, 64), (BASE, 65)], [(BASE, 0)],
])
def test_ports_that_share_a_byte_are_refused(ports):
    row = dict(op="load", addr=BASE, bytes=32, vmem=0)
    with pytest.raises(ValueError, match="an empty port, or two ports that share a byte"):
        moved_transfers([row], [(address, size, BASE + 4096 * n) for n, (address, size) in enumerate(ports)])
    # Two ports may move to one place, and neighbors share no byte.
    assert moved_transfers([row], [(BASE, 32, BASE + 4096), (BASE + 32, 32, BASE + 4096)]) == [("load", BASE + 4096, 0, 32)]


def test_a_transfer_longer_than_its_port_is_refused():
    moves = [(BASE, 2048, BASE + SLOT_BYTES), (BASE + 2048, 2048, BASE)]
    row = dict(op="load", addr=BASE + 1024, vmem=64, bytes=1024)
    assert moved_transfers([row], moves) == [("load", BASE + SLOT_BYTES + 1024, 64, 1024)]
    with pytest.raises(ValueError, match="a DMA of 2048 bytes at 0x90000400 leaves its port"):
        moved_transfers([dict(row, bytes=2048)], moves)
    # A loop that left bank 3 has these bytes two banks lower, and all others where they were.
    for low, at, place in (True, 3 * BANK, BANK), (True, 3 * BANK - 32, 3 * BANK - 32), (False, 3 * BANK, 3 * BANK):
        assert moved_transfers([dict(row, vmem=at)], moves, (), low) == [("load", BASE + SLOT_BYTES + 1024, place, 1024)]


@pytest.mark.parametrize("in_range", [False, True])
def test_an_image_with_one_dma_across_two_ports_runs_alone(design, linked, in_range):
    calls, images, _ = linked
    image = program(design, 2)
    # Load both inputs at once and store the second tile. Both input ports are covered in a standalone run.
    words = [*constant(9, 4096), ("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0)),
             *constant(4, 0x20000), *constant(7, BASE), LOAD, WAIT,
             ("ADDI", dict(rd=4, rs1=4, immediate=512)), *constant(9, 2048),
             *constant(7, BASE + 4096), STORE, WAIT_STORE, *constant(1, 1), *COMPLETION]
    code = b"".join(struct.pack("<I", isa.encode(design.isa["instructions"], *word)) for word in words)
    image = replace(image, code=code)
    if in_range:
        image.abi["loop"] = dict(input_base=BASE, input_bytes=4096)
    images["b"] = image, None
    data = bytes(2048) + bytes([42]) * 2048
    places, after, _ = executed(image.code, data.ljust(1 << 16, b"\0"))
    assert places == [0, 4096]
    assert after[4096:6144] == data[2048:]
    moves = {}
    groups = launch_groups(calls[:2], images, 1 << 17, design, moves)
    assert moves["b"][0] is None
    assert groups == [calls[:1], calls[1:2]]
    table, _ = place_launches(groups, images, moves)
    alone = link_launch(groups[1], images, design, table)
    assert alone.code == image.code
    with pytest.raises(ValueError, match="a DMA of 4096 bytes at 0x90000000 leaves its port"):
        launch_link.move_ports(image.code, image.abi, launch_link.port_moves(
            image.abi, [BASE, BASE + SLOT_BYTES, BASE + 2 * SLOT_BYTES]), design)


def jump(words):
    offset = words & 0xFFFFF
    return "JAL", dict(rd=0, immediate_10_1=offset & 0x3FF, immediate_11=offset >> 10 & 1,
                       immediate_19_12=offset >> 11 & 0xFF, immediate_20=offset >> 19)


STEP = "ADDI", dict(rd=7, rs1=7, immediate=1024)
WAIT_STORE = "DMA_WAIT_ANY", dict(channel=1)
LOAD_OWN = "DMA_LOAD_ANY", dict(channel=2, host_address_register=7, local_address_register=4, size_register=9)
WAIT_OWN = "DMA_WAIT_ANY", dict(channel=2)
READ_OWN = "VLOAD", dict(destination=8, rs1=4, immediate=0)
READ_NEXT, READ_ANY = ("VLOAD", dict(READ_OWN[1], immediate=32)), ("VLOAD", dict(READ_OWN[1], rs1=5))
LOAD_ANY = LOAD_OWN[0], dict(LOAD_OWN[1], host_address_register=5)


@pytest.mark.parametrize("late, reason", [
    # A loop that steps the address of its store, for as many rounds as the data say, or for ever.
    ([STEP, on_data(-3), NOP], "DMA_STORE_ANY comes before the two ways of a branch meet"),
    ([STEP, branch(-3), NOP], "the image does not end within 1000 words"),
    ([("JALR", dict(rd=0, rs1=5, immediate=0)), NOP], "JALR target is unknown"),
    ([("EBREAK", {}), NOP], "EBREAK halts without its completion"),
    ([("SW", dict(rs1=0, rs2=7, immediate_low=0, immediate_high=0))], "SW reads a DRAM address"),
    ([("DMA_CONFIG_ANY", dict(channel=0, host_base_register=5))], "a DMA base other than zero"),
])
def test_an_image_whose_addresses_cannot_be_followed_runs_alone(design, linked, capsys, monkeypatch, late, reason):
    monkeypatch.setattr(launch_link, "WALK_WORDS", 1000)
    calls, images, _ = linked
    images["b"] = program(design, 2, late=late), None
    calls = [calls[0], calls[1], calls[3], calls[3]]
    groups = launch_groups(calls, images, 1 << 17, design)
    assert groups == [[calls[0]], [calls[1]], calls[2:]]
    line, = capsys.readouterr().out.splitlines()
    assert line.startswith("image b runs alone, ") and line.endswith(reason)
    alone = link(groups[1], images, design)
    assert alone.code == images["b"][0].code and [port["address"] for _, port in alone.inputs] == [BASE, BASE + 2048]
    with pytest.raises(ValueError, match="image b, "):
        link(calls[:2], images, design)


def test_a_completion_in_a_delay_slot_runs_alone(design, linked, capsys):
    calls, images, _ = linked
    images["a"] = program(design, 1, end=[jump(2), *COMPLETION]), None
    assert launch_groups(calls, images, 1 << 17, design) == [[call] for call in calls]
    assert "CSRRW halts without its completion" in capsys.readouterr().out


def test_an_image_that_runs_past_its_last_word_runs_alone(design, linked, capsys):
    calls, images, _ = linked
    images["a"] = program(design, 1, end=[jump(4), NOP, *COMPLETION]), None
    assert launch_groups(calls, images, 1 << 17, design) == [[call] for call in calls]
    assert "the image has no word after it" in capsys.readouterr().out


def test_a_jump_forward_joins(design, linked):
    calls, images, _ = linked
    images["a"] = program(design, 1, late=[jump(2), NOP]), None
    assert launch_groups(calls, images, 1 << 17, design)[0] == calls[:2]
    assert transfers(design, link(calls[:2], images, design).code)[1] == ("DMA_STORE_ANY", BASE + SLOT_BYTES)


def test_a_store_that_a_jump_back_reaches_moves(design, linked):
    calls, images, _ = linked
    store = [("LUI", dict(rd=7, upper_immediate=0x90001)), ("ADDI", dict(rd=7, rs1=7, immediate=0x800)),
             ("DMA_STORE_ANY", dict(channel=1, host_address_register=7, local_address_register=4, size_register=9)),
             ("DMA_WAIT_ANY", dict(channel=1))]
    # The first jump goes to the last one, which goes back to the store, and the second jump leaves.
    images["a"] = program(design, 1, late=[jump(8), NOP, *store, jump(4), NOP, jump(-6), NOP]), None
    assert launch_groups(calls, images, 1 << 17, design)[0] == calls[:2]
    code = link(calls[:2], images, design).code
    assert transfers(design, code)[1:3] == [("DMA_STORE_ANY", BASE + SLOT_BYTES)] * 2


@pytest.mark.parametrize("words", [3, 1024 + 3, 2048 + 3])
def test_a_jump_over_a_constant_moves_the_one_that_the_store_uses(design, linked, words):
    calls, images, _ = linked
    images["a"] = program(design, 1, early=[jump(words), *[NOP] * (words - 2), UPPER]), None
    assert launch_groups(calls, images, 1 << 17, design)[0] == calls[:2]
    assert executed(link(calls[:2], images, design).code)[0] == [0, 4096, 0, 4096, 8192]


@pytest.mark.parametrize("early, late, stores", [
    # A copy, a step inside the port, and a new constant after the DMA leave the first constant as it is.
    ([], [("ADDI", dict(rd=6, rs1=7, immediate=0)), ("ADDI", dict(rd=7, rs1=6, immediate=0)), STORE, WAIT_STORE], [4096]),
    ([("ADDI", dict(rd=9, rs1=0, immediate=1024))],
     [STEP, ("ADDI", dict(rd=4, rs1=4, immediate=256)), STORE, WAIT_STORE], [5120]),
    ([], [UPPER, ("ADDI", dict(rd=7, rs1=7, immediate=0x800)), STORE, WAIT_STORE], [4096]),
    ([], [jump(3), NOP], []),  # Straight to the completion, which is the next image after the join.
])
def test_an_address_may_be_used_again(design, linked, early, late, stores):
    calls, images, _ = linked
    images["a"] = program(design, 1, early=early, late=late), None
    assert launch_groups(calls, images, 1 << 17, design)[0] == calls[:2]
    assert executed(link(calls[:2], images, design).code)[0] == [0, 4096, *stores, 0, 4096, 8192]


# The first lane that the image loaded, which scalar loads find at four times its VMEM address.
READ = [("LUI", dict(rd=10, upper_immediate=128)), ("LHU", dict(rd=5, rs1=10, immediate=0)), *[NOP] * 3]


def test_an_image_that_uses_an_address_low_word_as_arithmetic_runs_alone(design, linked, capsys):
    calls, images, _ = linked
    # The jump runs the same ADDI twice. It first makes the mask for AND, then completes the store address.
    low = "ADDI", dict(rd=7, rs1=7, immediate=0x800)
    flag = "ADDI", dict(rd=8, rs1=0, immediate=0)
    early = [*READ, flag, *constant(7, 2048), low,
             ("BNE", dict(branch(7)[1], rs1=8, rs2=0)), NOP, ("AND", dict(rd=6, rs1=5, rs2=7)),
             ("SH", dict(rs1=10, rs2=6, immediate_low=0, immediate_high=0)),
             (flag[0], dict(flag[1], immediate=1)), jump(-6), UPPER]
    image = program(design, 1, early=early)
    images["a"] = image, None
    data = b"\x00\x08" + bytes([42]) * 2046
    places, after, _ = executed(image.code, data.ljust(1 << 16, b"\0"))
    assert places == [0, 2048]
    assert after[2048:4096] == bytes(2) + data[2:]
    moves = {}
    groups = launch_groups(calls[:2], images, 1 << 17, design, moves)
    assert groups == [calls[:1], calls[1:2]]
    assert "an address low word also runs as arithmetic" in capsys.readouterr().out
    table, _ = place_launches(groups, images, moves)
    alone = link_launch(groups[0], images, design, table)
    assert alone.code == image.code


STORE_WORD = "SW", dict(rs1=10, rs2=0, immediate_high=0, immediate_low=0)


@pytest.mark.parametrize("late, uses", [
    ([], [2]),
    # The last tile of bank 2, one that ends a line later, and the first of bank 3.
    ([("LUI", dict(rd=10, upper_immediate=0x30)), ("VLOAD", dict(destination=0, rs1=10, immediate=0xFF8))], [2]),
    ([("LUI", dict(rd=10, upper_immediate=0x30)), ("VLOAD", dict(destination=0, rs1=10, immediate=0))], [2, 3]),
    ([("LUI", dict(rd=10, upper_immediate=0x30)), ("VSTORE", dict(source=0, rs1=10, immediate=0xFF9))], [2, 3]),
    ([("LUI", dict(rd=10, upper_immediate=0xC0)), STORE_WORD], [2, 3]),
    ([("LUI", dict(rd=4, upper_immediate=0x30)), ("LUI", dict(rd=7, upper_immediate=BASE >> 12)),
      ("DMA_LOAD_ANY", dict(channel=5, host_address_register=7, local_address_register=4, size_register=9)),
      ("DMA_WAIT_ANY", dict(channel=5))], [2, 3]),
    # A slot at four times its index, and a shift that leaves the 32 bits of a register.
    ([("LUI", dict(rd=10, upper_immediate=0x2F)), ("SLLI", dict(rd=10, rs1=10, shift=2)), STORE_WORD], [2]),
    ([("LUI", dict(rd=10, upper_immediate=0x30)), ("SLLI", dict(rd=10, rs1=10, shift=2)), STORE_WORD], [2, 3]),
    ([("LUI", dict(rd=10, upper_immediate=0x40030)), ("SLLI", dict(rd=10, rs1=10, shift=2)), STORE_WORD], [2, 3]),
    # An address from data, the last line of VMEM, and one line behind it.
    ([*READ, ("VLOAD", dict(destination=0, rs1=5, immediate=0))], range(6)),
    ([("LUI", dict(rd=10, upper_immediate=0x60)), ("VLOAD", dict(destination=0, rs1=10, immediate=0xFF8))], [2, 5]),
    ([("LUI", dict(rd=10, upper_immediate=0x60)), ("VLOAD", dict(destination=0, rs1=10, immediate=0))], range(6)),
])
def test_an_image_names_each_bank_that_it_may_use(design, late, uses):
    _, own = launch_link._can_move("image", program(design, 1, late=late), design)
    assert [i for i in range(6) if any(start < (i + 1) * BANK and i * BANK < end for start, end in own)] == [*uses]


def test_a_design_with_another_vmem_than_the_model_is_refused(design, monkeypatch):
    monkeypatch.setattr(launch_link, "WINDOW", replace(WINDOW, capacity_bytes=5 * BANK))
    with pytest.raises(RuntimeError, match="the design has 1572864 bytes of VMEM, and the exactness model 1310720"):
        launch_link._can_move("image", program(design, 1), design)


@pytest.mark.parametrize("short", [False, True])
def test_the_next_image_reads_a_tile_from_the_end_of_vmem(design, linked, short):
    from atlas_mlir.exactness.penguin_model import run_at

    calls, images, _ = linked
    call_blocks = launch_link._tool("call_blocks").call_blocks
    members = [(name, call_blocks(design, image.code)[0] if short else image.code, image.abi)
               for name, (image, _) in images.items()]
    memory, results = bytes(at * 31 % 253 for at in range(4 * SLOT_BYTES)), []
    # An ADDI leads back from the first address behind the banks.
    for place in BASE + SLOT_BYTES, WINDOW.end - 2048:
        code = join_images(members, [[BASE, place], [BASE, place, BASE + 2 * SLOT_BYTES]], design)
        run, after = run_at(code, BASE, memory, max_cycles=200_000)
        assert run.halt == "ecall"
        results.append(after[2 * SLOT_BYTES:])
    assert results[0] == results[1] and results[1][:2048] == memory[:2048]
    assert {row["mem"] for row in run.dma} == {"dram", "vmem"}
    assert after[SLOT_BYTES:2 * SLOT_BYTES] == memory[SLOT_BYTES:2 * SLOT_BYTES]


# Three rounds of a counter.
LANES = [("ADDI", dict(rd=6, rs1=0, immediate=0)), ("ADDI", dict(rd=6, rs1=6, immediate=1)),
         ("SLTIU", dict(rd=8, rs1=6, immediate=3)), ("BNE", dict(branch(-2)[1], rs1=8, rs2=0)), NOP]


@pytest.mark.parametrize("first, then, refused", [
    # The address in x7 is that of the port in DRAM, and x8 is where the bus has the second tile of VMEM.
    ("load", "VLOAD", True), ("load", "VSTORE", True), ("store", "VSTORE", True), ("store", "VLOAD", False),
    ("load", "load", True), ("load", "store", True), ("store", "load", True), ("store", "store", True),
    # Two DMAs with other bytes of VMEM share only those in DRAM.
    ("load", "load next", False), ("load", "store next", True), ("store", "load next", True), ("store", "store next", True),
    ("load next", "load from next", True),
    ("load", "VLOAD next", False), ("store to next", "VLOAD next", True), ("store to next", "VSTORE", True),
    ("load from next", "VSTORE next", True), ("load from next", "VLOAD next", False), ("store to next", "load next", True)])
def test_what_needs_the_bytes_of_a_transfer_comes_after_its_wait(design, linked, first, then, refused):
    """No run shows a late wait if the model's memory has answered by then."""
    calls, images, _ = linked

    def word(what, channel):
        name, _, place = what.partition(" ")
        local = 5 if place == "next" else 4
        if name[0] == "V":
            return name, {"rs1": local, "immediate": 0, "source" if name == "VSTORE" else "destination": 8}
        return f"DMA_{name.upper()}_ANY", dict(channel=channel, host_address_register=8 if place in ("to next", "from next") else 7,
                                               local_address_register=local, size_register=9)

    places = [("LUI", dict(rd=8, upper_immediate=0x20081)), ("ADDI", dict(rd=8, rs1=8, immediate=0)),
              ("LUI", dict(rd=5, upper_immediate=32)), ("ADDI", dict(rd=5, rs1=5, immediate=1024))]
    waits = [("DMA_WAIT_ANY", dict(channel=channel)) for channel in (2, 3)]
    for between in [], waits[:1]:
        images["a"] = program(design, 1, late=[*places, word(first, 2), *between, word(then, 3), *waits[len(between):]]), None
        code, abi = images["a"][0].code, images["a"][0].abi
        assert launch_link._tool("check_dma_ring").check_binary(code)["status"] == "PASS"
        if refused and not between:
            with pytest.raises(RuntimeError, match=f"{word(then, 3)[0]} comes before the wait of an earlier DMA"):
                launch_groups(calls, images, 1 << 17, design)
        else:
            assert launch_link._walk(code, abi, design)


def test_a_second_walk_of_the_same_words_gives_the_same(design):
    image = program(design, 1)
    (first, *_), again = [(launch_link._walk(image.code, image.abi, design, spans := set(), sites := {}), spans, sites) for _ in range(2)]
    assert first == again[0] and all(again)
    # An address below the first one of the inputs is no constant of a DMA.
    with pytest.raises(ValueError, match="a DMA address does not start from a constant"):
        launch_link._walk(image.code, dict(image.abi, geometry={"input_base": BASE + (1 << 24)}), design)


@pytest.mark.parametrize("name, field, arg, expected", [
    ("ANDI", "immediate", -5, -32), ("ORI", "immediate", -5, -5), ("SLTI", "immediate", 5, 1),
    ("SRLI", "shift", 5, (1 << 27) - 1), ("SRAI", "shift", 5, -1),
    *((name, "rs2", 6, value) for name, value in [
        ("SUB", -37), ("AND", 0), ("OR", -27), ("XOR", -27), ("SLT", 1), ("SLTU", 0),
        ("SLL", -1024), ("SRL", (1 << 27) - 1), ("SRA", -1)])])
def test_a_known_scalar_decides_whether_a_read_needs_a_wait(design, name, field, arg, expected):
    op = name, {"rd": 5, "rs1": 5, field: arg & 0xFFF}
    setup = [*constant(5, -32), *constant(6, 5), *constant(10, expected), op, LOAD_OWN]
    for kind in "BEQ", "BNE":
        skip = kind, dict(branch(4)[1], rs1=5, rs2=10)
        image = program(design, 1, late=[*setup, skip, NOP, READ_OWN, ("DELAY", dict(cycles=40)), WAIT_OWN])
        with pytest.raises(RuntimeError, match="VLOAD comes before the wait") if kind == "BNE" else nullcontext():
            assert launch_link._walk(image.code, image.abi, design)


@pytest.mark.parametrize("fall, taken", [(32, 48), (48, 32), (48, 64)])
def test_a_read_after_a_branch_uses_the_address_of_each_way(design, fall, taken):
    # The load writes bank 2. The branch picks bank 2, 3 or 4 for the read.
    choose = [on_data(5), NOP, *constant(5, fall << 12), jump(3), NOP, *constant(5, taken << 12)]
    image = program(design, 1, late=[*READ, LOAD_OWN, *choose, READ_ANY, ("DELAY", dict(cycles=40)), WAIT_OWN])
    if 32 in (fall, taken):
        with pytest.raises(RuntimeError, match="VLOAD comes before the wait"):
            launch_link._walk(image.code, image.abi, design)
    else:
        assert launch_link._walk(image.code, image.abi, design, spans := set())
        assert {(bank * BANK, bank * BANK + 1024) for bank in (3, 4)} <= spans


@pytest.mark.parametrize("when", ["before", "during", "twice"])
def test_a_branch_that_both_ways_take_skips_the_early_read(design, when):
    # Both ways give x5 and x6 the same value, though the value depends on the input.
    choose = [on_data(5), NOP, *constant(5, 0), jump(4), *constant(6, 0), *constant(5, 4096), *constant(6, 4096)]
    setup = [LOAD_OWN, *choose] if when == "during" else [*choose, LOAD_OWN]
    if when == "twice":
        # Read a different word, then let another branch change x12 on one of its ways.
        setup += [("LW", dict(rd=11, rs1=0, immediate=0)), *[NOP] * 3,
                  ("BNE", dict(branch(3)[1], rs1=11, rs2=0)), NOP, *constant(12, 0)]
    for kind in "BEQ", "BNE":
        skip = kind, dict(branch(4)[1], rs1=5, rs2=6)
        image = program(design, 1, late=[*READ, *setup, skip, NOP, READ_OWN, ("DELAY", dict(cycles=40)), WAIT_OWN])
        with pytest.raises(RuntimeError, match="VLOAD comes before the wait") if kind == "BNE" else nullcontext():
            sites = {}
            assert len(launch_link._walk(image.code, image.abi, design, sites=sites)) == 3
            assert sum(count.total() for count in sites.values()) == 3


def test_one_way_reads_the_lui_so_only_the_lui_moves(design, linked):
    calls, images, _ = linked
    early = [*READ, on_data(3), NOP, ("ADDI", dict(rd=6, rs1=7, immediate=0)), ("ADDI", dict(rd=7, rs1=7, immediate=0))]
    images["b"] = program(design, 2, early=early), None
    assert launch_groups(calls, images, 1 << 17, design)[0] == calls[:2]
    code = link(calls[:2], images, design).code
    for byte in (0, 1):
        tile = bytes([byte]) * 2048
        addresses, result, _ = executed(code, tile + bytes((1 << 16) - len(tile)))
        assert addresses == [0, 4096, 0, 4096, 8192] and result[8192:10240] == tile


def test_both_ways_resume_at_the_jump_target_after_a_shared_wait(design):
    # The jump waits in its delay slot and skips a second transfer on both ways.
    late = [*READ, LOAD_OWN, on_data(3), NOP, *constant(6, 0), jump(5), WAIT_OWN,
            LOAD_OWN, READ_OWN, WAIT_OWN, READ_OWN, ("DELAY", dict(cycles=40))]
    image = program(design, 1, late=late)
    assert len(launch_link._walk(image.code, image.abi, design)) == 3


def test_too_many_register_states_leave_an_image_alone(design, linked, monkeypatch):
    monkeypatch.setattr(launch_link, "WALK_STATES", 1)
    calls, images, _ = linked
    for value in 0, 4096:
        late = [*READ, *constant(6, 0), on_data(3), NOP, *constant(6, value), LOAD_OWN, WAIT_OWN]
        images["a"] = program(design, 1, late=late), None
        assert launch_groups(calls, images, 1 << 17, design)[0] == (calls[:1] if value else calls[:2])


def test_a_zero_dma_base_in_a_branch_delay_slot_still_joins(design, linked):
    calls, images, _ = linked
    for base in 0, 5:
        config = "DMA_CONFIG_ANY", dict(channel=0, host_base_register=base)
        images["a"] = program(design, 1, early=[*READ, on_data(3), config, NOP]), None
        assert launch_groups(calls, images, 1 << 17, design)[0] == (calls[:1] if base else calls[:2])


@pytest.mark.parametrize("late, error, reason", [
    ([LOAD_OWN, READ_OWN, WAIT_OWN], RuntimeError, "VLOAD comes before the wait of an earlier DMA"),
    # Two ways of a branch on data that leave the transfers alone, with the wait behind them or behind the access.
    ([LOAD_OWN, on_data(3), NOP, NOP, WAIT_OWN, READ_OWN], None, ""),
    ([LOAD_OWN, on_data(3), NOP, NOP, READ_OWN, WAIT_OWN], RuntimeError, "VLOAD comes before the wait of an earlier DMA"),
    ([LOAD_OWN, on_data(3), WAIT_OWN, NOP, READ_OWN], ValueError,
     "DMA_WAIT_ANY comes before the two ways of a branch meet"),
    # One way waits and reads the tile, and the other one reads another tile and waits then. That is right.
    ([LOAD_OWN, on_data(6), NOP, WAIT_OWN, READ_OWN, jump(4), NOP, READ_NEXT, WAIT_OWN], ValueError,
     "DMA_WAIT_ANY comes before the two ways of a branch meet"),
    # The walk does not know every address, and the last one has another fault behind it.
    ([STORE, READ_ANY, WAIT_STORE], ValueError, "VLOAD at an unknown place in VMEM"),
    ([LOAD_ANY, WAIT_OWN, READ_OWN], ValueError, "a DMA address does not start from a constant"),
    ([LOAD_ANY, READ_OWN, WAIT_OWN], RuntimeError, "VLOAD comes before the wait of an earlier DMA")])
def test_the_walk_refuses_a_late_wait_on_the_ways_that_it_follows(design, late, error, reason):
    image = program(design, 1, late=late)
    with pytest.raises(error, match=reason) if error else nullcontext():
        assert launch_link._walk(image.code, image.abi, design)


@pytest.mark.parametrize("between", [
    [*READ, on_data(len(LANES) + 2), NOP, *LANES], [*READ, on_data(4, "BEQ"), NOP, jump(len(LANES) + 2), NOP, *LANES],
    # Each way sets a register of its own, and the delay slot that completes the address belongs to both.
    [*READ, UPPER, on_data(4), ("ADDI", dict(rd=7, rs1=7, immediate=0x800)), jump(3), ("ADDI", dict(rd=6, rs1=0, immediate=1)),
     ("ADDI", dict(rd=6, rs1=0, immediate=2))],
    # Two branches in a row, and any kind of branch.
    [*READ, on_data(3, "BGEU"), NOP, NOP, on_data(4, "BLT"), NOP, NOP, NOP],
])
def test_a_branch_on_data_joins_when_both_ways_meet(design, linked, between):
    """A tile of zeros takes one way and a tile of ones the other, and both ways run the same transfers."""
    calls, images, _ = linked
    images["a"] = program(design, 1, early=between), None
    assert launch_groups(calls, images, 1 << 17, design)[0] == calls[:2]
    code = link(calls[:2], images, design).code
    lengths = set()
    for byte in b"\0\1":
        places, after, length = executed(code, bytes([byte]) * 2048 + bytes((1 << 16) - 2048))
        assert places == [0, 4096, 0, 4096, 8192] and after[4096:6144] == bytes([byte]) * 2048
        lengths.add(length)
    assert len(lengths) == 2


@pytest.mark.parametrize("early, late, reason", [
    # Only one way changes the address, reads the LUI, or takes a DMA.
    ([on_data(3), NOP, STEP], [], "the ways of a branch disagree on the host address register"),
    ([on_data(3), NOP, ("LUI", dict(rd=9, upper_immediate=1))], [], "the ways of a branch disagree on the size register"),
    ([], [UPPER, on_data(3), NOP, ("ADDI", dict(rd=6, rs1=7, immediate=0)), ("ADDI", dict(rd=7, rs1=7, immediate=0x800)),
          STORE, WAIT_STORE], "one LUI does not state every place of its port or range"),
    ([], [on_data(4), NOP, STORE, WAIT_STORE], "ECALL comes before the two ways of a branch meet"),
    ([], [on_data(4), NOP, jump(4), NOP, STORE, WAIT_STORE], "DMA_STORE_ANY comes before the two ways of a branch meet"),
    # A register holds an address after one way only, and a word reads it after both.
    ([], [on_data(3), NOP, ("ADDI", dict(rd=6, rs1=7, immediate=0)), ("SW", dict(rs1=0, rs2=6, immediate_low=0, immediate_high=0))],
     "SW reads a DRAM address"),
    # The same, when a DMA or the other way comes in between.
    ([], [on_data(3), NOP, ("ADDI", dict(rd=6, rs1=7, immediate=0)), STORE, WAIT_STORE,
          ("SW", dict(rs1=0, rs2=6, immediate_low=0, immediate_high=0))], "SW reads a DRAM address"),
    ([], [on_data(4), NOP, jump(3), NOP, ("ADDI", dict(rd=6, rs1=7, immediate=0)),
          ("SW", dict(rs1=0, rs2=6, immediate_low=0, immediate_high=0))], "SW reads a DRAM address"),
    # Both ways set the same address from a LUI of their own, and a move must change both.
    ([on_data(5), NOP, UPPER, jump(3), NOP, UPPER], [], "the ways of a branch disagree on the host address register"),
    # The other way reads the LUI.
    ([], [UPPER, on_data(4), NOP, jump(3), NOP, ("ADDI", dict(rd=6, rs1=7, immediate=0)),
          ("ADDI", dict(rd=7, rs1=7, immediate=0x800)), STORE, WAIT_STORE],
     "one LUI does not state every place of its port or range"),
    # Each way leaves another count, so only one reaches the store.
    ([], [("ADDI", dict(rd=6, rs1=0, immediate=0)), on_data(3), NOP, ("ADDI", dict(rd=6, rs1=0, immediate=1)),
          ("BNE", dict(branch(4)[1], rs1=6, rs2=0)), NOP, STORE, WAIT_STORE],
     "DMA_STORE_ANY comes before the two ways of a branch meet"),
    # A second branch on data comes before the two ways of the first one meet.
    ([], [on_data(4), NOP, jump(6), NOP, on_data(3), NOP, NOP, NOP], "BNE comes before the two ways of a branch meet"),
    ([], [branch(3), on_data(2), NOP], "illegal redirect delay slot"),
])
def test_a_branch_on_data_that_changes_the_transfers_runs_alone(design, linked, capsys, early, late, reason):
    calls, images, _ = linked
    images["b"] = program(design, 2, early=early, late=late), None
    assert launch_groups(calls, images, 1 << 17, design)[:2] == [[calls[0]], [calls[1]]]
    line, = capsys.readouterr().out.splitlines()
    assert line.startswith("image b runs alone, word ") and line.endswith(reason)


SIZE = 2048
PANEL = "tensor<32x32xbf16>"
LOOPS = f"""
func.func private @loop({PANEL}, {PANEL}) -> ({PANEL}, {PANEL})
func.func private @one({PANEL}) -> {PANEL}
func.func private @two({PANEL}, {PANEL}) -> {PANEL}
func.func @main(%x: {PANEL}, %y: {PANEL}, %z: {PANEL}) -> ({PANEL}, {PANEL}) {{
  %a, %b = func.call @loop(%x, %y) : ({PANEL}, {PANEL}) -> ({PANEL}, {PANEL})
  NEXT
  func.return %c, %d : {PANEL}, {PANEL}
}}
"""


def constant(register, value):
    return [("LUI", dict(rd=register, upper_immediate=value + 0x800 >> 12)),
            ("ADDI", dict(rd=register, rs1=register, immediate=value & 0xFFF))][:1 + bool(value & 0xFFF)]


def looped(design, *, streamed=BASE, output=BASE + 3 * SIZE, bases=None, step=SIZE, apart=SLOT_BYTES, ahead=(), extra=()):
    """Copy two tiles in a loop of two rounds. Its completion comes before its body, and its results stand APART
    bytes from each other."""
    first, last = bases or (constant(18, streamed), constant(19, output))
    transfer = dict(host_address_register=7, local_address_register=4, size_register=9)
    body = [*ahead, ("ADDI", dict(rd=7, rs1=18, immediate=0)), ("DMA_LOAD_ANY", dict(channel=0, **transfer)),
            ("DMA_WAIT_ANY", dict(channel=0)), ("ADDI", dict(rd=7, rs1=19, immediate=0)),
            ("DMA_STORE_ANY", dict(channel=1, **transfer)), ("DMA_WAIT_ANY", dict(channel=1)), *extra,
            ("ADD", dict(rd=18, rs1=18, rs2=22)), ("ADD", dict(rd=19, rs1=19, rs2=23)),
            ("ADDI", dict(rd=20, rs1=20, immediate=1))]
    words = [*constant(9, SIZE), ("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0)), *constant(4, 0x20000), *first, *last,
             *constant(22, step), *constant(23, apart), ("ADDI", dict(rd=20, rs1=0, immediate=0)),
             ("SLTIU", dict(rd=21, rs1=20, immediate=2)), ("BNE", dict(branch(5)[1], rs1=21, rs2=0)), NOP,
             ("ADDI", dict(rd=1, rs1=0, immediate=1)), *COMPLETION, *body, jump(-len(body) - 6), NOP]
    code = b"".join(struct.pack("<I", isa.encode(design.isa["instructions"], *word)) for word in words)
    ports = [[dict(index=i, address=base + far * i, bytes=SIZE, dtype="bf16", layout="bf16_column_halves") for i in (0, 1)]
             for base, far in ((streamed, SIZE), (output, apart))]
    ranges = dict(streamed_base=streamed, streamed_bytes=2 * SIZE, output_base=output, output_bytes=2 * apart)
    return Image(code=code, abi=dict(geometry=dict(input_base=BASE), inputs=ports[0], outputs=ports[1], loop=ranges))


def loops(design, following, **form):
    calls = list(ir.entry_function(ir.parse(LOOPS.replace("NEXT", following))).body.block.ops)[:-1]
    return calls, {"loop": (looped(design, **form), None), "one": (program(design, 1), None), "two": (program(design, 2), None)}


def then(names):
    return f"%c, %d = func.call @loop({names}) : ({PANEL}, {PANEL}) -> ({PANEL}, {PANEL})"


def ones(name):
    return f"%c = func.call @one({name}) : ({PANEL}) -> {PANEL}\n  %d = func.call @one(%c) : ({PANEL}) -> {PANEL}"


def both(names):
    return f"%c = func.call @two({names}) : ({PANEL}, {PANEL}) -> {PANEL}\n  %d = func.call @one(%c) : ({PANEL}) -> {PANEL}"


def executed(code, memory=bytes(1 << 16)):
    from atlas_mlir.exactness.penguin_model import penguin_binary, run_at

    run, after = run_at(code, BASE, memory, max_cycles=100_000, binary=penguin_binary())
    assert run.halt == "ecall"
    return [row["addr"] - BASE for row in run.dma], after, run.instructions


@pytest.mark.parametrize("following, first, second", [
    # The next loop reads the range that this one read.
    (then("%x, %y"), 0, 12288),
    # An image without a loop follows, with one slot for each tensor.
    (ones("%z"), 12288, 16384),
])
def test_a_looped_image_joins_its_neighbors(design, following, first, second):
    calls, images = loops(design, following)
    assert launch_groups(calls, images, 1 << 17, design) == [calls]
    tiles = b"".join(bytes([n]) * SIZE for n in (1, 2))
    places, after, _ = executed(link(calls, images, design).code, tiles.ljust(1 << 16, b"\0"))
    # Each loop loads and stores one tile a round, and the ports of a range keep their distance.
    assert places[:4] == [0, 4096, 2048, 8192] and after[4096:][:SIZE] + after[8192:][:SIZE] == tiles
    assert places[4:6] == [first, second]
    if len(calls) == 2:
        assert places[6:] == [first + SIZE, second + SLOT_BYTES]
        assert after[second:][:SIZE] + after[second + SLOT_BYTES:][:SIZE] == tiles


@pytest.mark.parametrize("following", [then("%a, %b"), then("%b, %a"), then("%y, %x"), then("%a, %x")])
def test_a_tensor_in_another_piece_starts_the_next_launch(design, following):
    calls, images = loops(design, following)
    assert [len(group) for group in launch_groups(calls, images, 1 << 17, design)] == [1, 1]
    with pytest.raises(ValueError, match="needs a tensor of the launch in another place"):
        link(calls, images, design)


@pytest.mark.parametrize("following, loads", [
    (both("%a, %b"), [4096, 8192]), (both("%b, %a"), [8192, 4096]), (both("%x, %y"), [0, 2048]),
    (both("%a, %y"), [4096, 2048]), (ones("%x"), [0]), (ones("%b"), [8192])])
def test_a_port_uses_its_place_inside_an_earlier_range(design, following, loads):
    calls, images = loops(design, following)
    assert launch_groups(calls, images, 1 << 17, design) == [calls]
    launch = link(calls, images, design)
    tiles = b"".join(bytes([n]) * SIZE for n in (1, 2))
    places, after, _ = executed(launch.code, tiles.ljust(1 << 16, b"\0"))
    assert places[4:] == [*loads, 12288, 12288, 16384]
    # The image without a loop stores the last tile that it loaded, and the host writes each tile once.
    last = tiles[SIZE * (loads[-1] in (2048, 8192)):][:SIZE]
    assert after[12288:][:SIZE] == after[16384:][:SIZE] == last
    assert [port["address"] - BASE for _, port in launch.inputs] == [0, 2048]


@pytest.mark.parametrize("words", [2046, 2047])
def test_a_port_gets_no_addi_that_a_branch_does_not_reach_past(design, words):
    """This branch leads over the LUI of the first input. A branch reaches 2,047 words forward."""
    image = program(design, 2, first=[("BNE", dict(branch(words)[1], rs2=0)), NOP], late=[NOP] * 2048)
    ready = in_place(image, {0: 0}, design)
    assert len(ready.code) == len(image.code) + 4 * (words == 2046) and (ready == image) == (words == 2047)


@pytest.mark.parametrize("following", [both("%y, %x"), ones("%y")])
def test_a_port_without_an_addi_needs_a_whole_slot(design, following):
    calls, images = loops(design, following)
    assert [len(group) for group in launch_groups(calls, images, 1 << 17, design)] == [1, 2]
    with pytest.raises(ValueError, match="does not use its slot"):
        link(calls, images, design)


@pytest.mark.parametrize("following, odd", [(both("%b, %a"), "%b"), (ones("%b"), "%b"), (ones("%y"), "%y")])
def test_a_tile_between_two_others_of_a_loop_is_read_with_an_addi(design, following, odd):
    calls, images = loops(design, following, apart=SIZE)
    value = calls[0].results[1] if odd == "%b" else calls[0].arguments[1]
    reader, number = symbol(calls[1]), list(calls[1].arguments).index(value)
    assert odd_ports(calls, images) == {reader: {number: 0}}
    full = sum(len(images[symbol(call)][0].code) for call in calls)
    assert [len(group) for group in launch_groups(calls, images, full, design)] == [1, 2]
    ready = images | {reader: (in_place(images[reader][0], {number: 0}, design), None)}
    more = sum(len(ready[symbol(call)][0].code) for call in calls) - full
    # The new words count, so the launch ends before an image that no longer fits.
    assert more == 4 * [symbol(call) for call in calls].count(reader)
    assert len(launch_groups(calls, ready, full, design)) == 2 and launch_groups(calls, ready, full + more, design) == [calls]
    launch, tiles = link(calls, ready, design), b"".join(bytes([n]) * SIZE for n in (1, 2))
    # A verifier adds the same words to the images as they were compiled.
    assert launch.record["reached"] == [[[number, 0]] if symbol(call) == reader else [] for call in calls]
    members = [(name, (made := in_place(images[name][0], dict(steps), design)).code, made.abi)
               for name, steps in zip(launch.symbols, launch.record["reached"], strict=True)]
    assert join_images(members, launch.record["addresses"], design) == launch.code
    places, after, _ = executed(launch.code, tiles.ljust(1 << 16, b"\0"))
    # The first loop copies both tiles, and the odd one lies 2,048 bytes behind the first.
    first = 0 if odd == "%y" else 4096
    assert after[4096:][:2 * SIZE] == tiles and places[4:][number] == first + SIZE


def test_an_image_keeps_its_words_where_an_addi_has_no_place(design):
    load = ("LW", dict(rd=20, rs1=0, immediate=0))
    whole = program(design, 3)
    ready = lambda image, *inputs: in_place(image, dict.fromkeys(inputs, 0), design)
    reached = lambda image, *inputs: [i for i, port in enumerate(ready(image, *inputs).abi["inputs"]) if "step" in port]
    # Inputs 0 and 2 have a LUI alone, and input 1 has its ADDI already.
    assert reached(whole, 0, 1, 2) == [0, 1, 2] and len(ready(whole, 0, 1, 2).code) == len(whole.code) + 8
    assert ready(whole, 1).code == whole.code and ready(whole) == whole
    # A scalar load writes its register in the third cycle behind it.
    words = [word for word, in struct.iter_unpack("<I", whole.code)]
    second = [at for at, (name, row) in enumerate(decoded(design, whole.code)) if name == "LUI" and row["rd"] == 7][2]
    put = isa.encode(design.isa["instructions"], *load)
    for behind, taken in (0, [0]), (1, [0]), (2, [0, 2]):
        changed = [*words[:second - behind], put, *words[second - behind:]]
        assert reached(Image(struct.pack(f"<{len(changed)}I", *changed), whole.abi), 0, 2) == taken
    # One LUI states two ports, and a copy of its register the second one.
    wait = "DMA_WAIT_ANY", dict(channel=2)
    both = program(design, 1, late=[*constant(9, 1024), *constant(7, place := BASE + 2 * SLOT_BYTES), LOAD_OWN, wait,
                                    ("ADDI", dict(rd=8, rs1=7, immediate=1024)),
                                    (LOAD_OWN[0], dict(LOAD_OWN[1], host_address_register=8)), wait])
    both.abi["inputs"] += [dict(both.abi["inputs"][0], index=i, address=place + 1024 * (i - 1), bytes=1024) for i in (1, 2)]
    assert reached(both, 0, 1, 2) == [0]
    # A LUI behind a jump runs before its target, and an ADDI behind that LUI would not run.
    slot = program(design, 1, late=[jump(2), *constant(7, place), LOAD_OWN, ("DMA_WAIT_ANY", dict(channel=2))])
    slot.abi["inputs"].append(dict(slot.abi["inputs"][0], index=1, address=place))
    assert reached(slot, 0, 1) == [0]
    # An image that cannot move is not changed.
    stuck = program(design, 1, late=FIXED)
    assert ready(stuck, 0).code == stuck.code


@pytest.mark.parametrize("where", ["extra", "ahead"])
def test_a_branch_still_reaches_its_target_past_a_new_word(design, where):
    # The loop reads a tile of its own in each round, so its two jumps go past the LUI of that tile, or one
    # of them goes to this LUI.
    own = [*constant(8, BASE + 5 * SLOT_BYTES), ("DMA_LOAD_ANY", dict(
        channel=2, host_address_register=8, local_address_register=4, size_register=9)), ("DMA_WAIT_ANY", dict(channel=2))]
    wide = looped(design, **{where: own})
    wide.abi["inputs"].append(dict(wide.abi["inputs"][1], index=2, address=BASE + 5 * SLOT_BYTES))
    ready = in_place(wide, {2: 0}, design)
    assert len(ready.code) == len(wide.code) + 4
    before, after = executed(wide.code), executed(ready.code)
    assert before[:2] == after[:2] and after[2] == before[2] + 2


FIXED = [("SW", dict(rs1=0, rs2=7, immediate_low=0, immediate_high=0))]  # An image with this word cannot move.


@pytest.mark.parametrize("late, following, relayed", [
    ((), ones, [0, 1, 1]), (FIXED, ones, [0, 0, 1]), (FIXED, lambda name: both(f"{name}, %c"), [0, 2, 1])])
def test_one_lui_reads_a_tensor_that_an_earlier_launch_stored(design, late, following, relayed):
    # Alone, an image stores half a slot after its base, where a LUI without an ADDI does not reach.
    rows = ones("%x").replace("@one", "@first", 1).splitlines()[:1] + [
        row.replace("%d", "%e").replace("%c =", "%d =").replace("(%c)", "(%d)") for row in following("%x").splitlines()]
    if following is ones:
        rows[1] = rows[1].replace("(%x)", "(%c)")
    calls, images = loops(design, "\n  ".join(rows))
    images["first"], calls, moves = (program(design, 1, late=late), None), calls[1:], {}
    groups = launch_groups(calls, images, 1, design, moves)
    table, _ = place_launches(groups, images, moves)
    launches = [link_launch(group, images, design, table) for group in groups]
    assert [len(launch.relayed) for launch in launches] == relayed
    for before, after, held in zip(launches, launches[1:], relayed[1:], strict=False):
        (_, store), loads = transfers(design, before.code)[-1], transfers(design, after.code)[:-1]
        assert (("DMA_LOAD_ANY", store) in loads) == bool(held)


def test_a_first_image_without_an_addi_for_a_port_inside_its_range_runs_alone(design):
    calls, images = loops(design, ones("%z"))
    apart = BASE + 5 * SLOT_BYTES
    wide = looped(design, extra=[*constant(8, apart), ("DMA_LOAD_ANY", dict(
        channel=2, host_address_register=8, local_address_register=4, size_register=9)), ("DMA_WAIT_ANY", dict(channel=2))])
    wide.abi["inputs"].append(dict(wide.abi["inputs"][1], index=2, address=apart))
    text = LOOPS.replace(f"@loop({PANEL}, ", f"@loop({PANEL}, {PANEL}, ").replace(
        "@loop(%x, %y) : (", f"@loop(%x, %y, %y) : ({PANEL}, ")
    calls, images["loop"] = list(ir.entry_function(ir.parse(text.replace("NEXT", ones("%z")))).body.block.ops)[:-1], (wide, None)
    groups = launch_groups(calls, images, 1 << 17, design)
    assert [len(group) for group in groups] == [1, 2]
    assert link(groups[0], images, design).code == wide.code


def test_equal_code_with_other_ranges_is_followed_again(design):
    # Three loads at 0, 2048, and 4096. In one range only the first address needs a whole slot, and as ports the third too.
    (calls,), images = launches_of(["%c = range(%x, %y, %z)", "%a, %b = loop(%x, %y)", "%d = ports(%a, %z, %y)"], ["%c", "%d"],
                                   arguments="xyz", range=program(design, 3), loop=looped(design), ports=program(design, 3))
    images["range"][0].abi["loop"] = dict(streamed_base=BASE, streamed_bytes=3 * SIZE)
    assert images["range"][0].code == images["ports"][0].code
    assert launch_groups(calls, images, 1 << 17, design) == [[call] for call in calls]


def test_equal_words_can_have_different_input_bases(design):
    # Only the second image treats the scalar operand as a movable address.
    late = [*constant(10, BASE - SLOT_BYTES), ("XORI", dict(rd=11, rs1=10, immediate=1))]
    (calls,), images = launches_of(["%a = one(%x)", "%b = other(%a)"], ["%b"],
                                   one=program(design, 1, late=late), other=program(design, 1, late=late))
    images["other"][0].abi["geometry"]["input_base"] -= SLOT_BYTES
    assert launch_groups(calls, images, 1 << 17, design) == [[call] for call in calls]


def test_a_port_inside_a_padded_range_needs_a_whole_slot_at_the_base_of_the_range():
    port = dict(bytes=SIZE, dtype="bf16", layout="bf16_column_halves")
    abi = dict(inputs=[dict(port, address=BASE), dict(port, address=BASE + SIZE)], outputs=[],
               loop=dict(streamed_base=BASE, streamed_bytes=2 * SIZE))
    padded = SimpleNamespace(abi=dict(abi, inputs=abi["inputs"][1:]))
    places = launch_link._Places(BASE)
    assert places.add(SimpleNamespace(arguments=["a", "b"], results=[]), SimpleNamespace(abi=abi)) == [BASE, BASE + SIZE]
    assert places.add(SimpleNamespace(arguments=["b"], results=[]), padded, {BASE}) == [BASE + SIZE]
    assert places.add(SimpleNamespace(arguments=["a"], results=[]), padded, {BASE}) is None


def test_a_range_does_not_take_the_place_of_an_earlier_port(design):
    calls, images = loops(design, both("%a, %b"))
    first, second, _ = calls
    assert [len(group) for group in launch_groups([second, first], images, 1 << 17, design)] == [1, 1]


def test_places_that_overlap_are_refused(design, monkeypatch):
    calls, images = loops(design, then("%x, %y"))
    add = launch_link._Places.add

    def close(places, call, image, fixed):
        addresses = add(places, call, image, fixed=fixed)
        places.end -= SLOT_BYTES
        return addresses

    monkeypatch.setattr(launch_link._Places, "add", close)
    with pytest.raises(ValueError, match="two tensors of a launch overlap"):
        link(calls, images, design)


def test_ports_that_overlap_in_one_range_are_refused(design):
    calls, images = loops(design, then("%x, %y"))
    images["loop"][0].abi["inputs"][1]["address"] -= SIZE // 2
    with pytest.raises(ValueError, match="two tensors of a launch overlap"):
        link(calls, images, design)


def test_a_loop_whose_abi_names_no_range_runs_alone(design, capsys):
    calls, images = loops(design, then("%x, %y"))
    del images["loop"][0].abi["loop"]
    assert launch_groups(calls, images, 1 << 17, design) == [calls[:1], calls[1:]]
    assert capsys.readouterr().out.endswith("a constant reaches 0x90000800, outside one port or range\n")


def test_a_range_moves_as_one_piece(design, monkeypatch):
    calls, images = loops(design, then("%x, %y"))
    members = [("loop", images["loop"][0].code, images["loop"][0].abi)] * 2
    addresses = link(calls, images, design).record["addresses"]
    apart = [addresses[0], [addresses[1][0], addresses[1][1] + SLOT_BYTES, *addresses[1][2:]]]
    with pytest.raises(ValueError, match="the ports of one range move apart"):
        join_images(members, apart, design)
    move = launch_link.move_ports
    monkeypatch.setattr(launch_link, "move_ports", lambda code, *rest: ([w for w, in struct.iter_unpack("<I", code)], move(code, *rest)[1]))
    with pytest.raises(ValueError, match="does not use its slot"):
        link(calls, images, design)


def test_a_constant_moves_with_the_addresses_that_it_reaches(design):
    """The LUI of the output base alone states an address of the streamed range, and its ADDI comes later."""
    streamed, output = BASE + 0x400, BASE + 0x1400
    upper, lower = constant(19, output)
    calls, images = loops(design, then("%x, %y"), streamed=streamed, output=output,
                          bases=([*constant(18, streamed), upper], [NOP, lower]))
    assert launch_groups(calls, images, 1 << 17, design) == [calls]
    places, _, _ = executed(link(calls, images, design).code)
    assert places == [0, 4096, 2048, 8192, 0, 12288, 2048, 16384]


def test_a_loop_may_start_after_the_first_tile_of_its_range(design):
    calls, images = loops(design, then("%x, %y"), output=BASE + 5 * SIZE)
    images["loop"][0].abi["loop"].update(output_base=BASE + 4 * SIZE, output_bytes=5 * SIZE)
    images["loop"][0].abi["outputs"].insert(0, dict(images["loop"][0].abi["outputs"][0], address=BASE + 4 * SIZE))
    members = [("loop", images["loop"][0].code, images["loop"][0].abi)] * 2
    new = [[BASE + 4096 * n, BASE + 4096 * n + SIZE, *(BASE + 4096 * (n + 1) + SIZE * i for i in (0, 1, 3))] for n in (0, 4)]
    assert executed(join_images(members, new, design))[0] == [0, 6144, 2048, 10240, 16384, 22528, 18432, 26624]


LOAD = "DMA_LOAD_ANY", dict(channel=0, host_address_register=7, local_address_register=4, size_register=9)
WAIT = "DMA_WAIT_ANY", dict(channel=0)


@pytest.mark.parametrize("form, reason", [
    (dict(step=2 * SIZE), "leaves its port"),
    # A second step takes the streamed address into the output range.
    (dict(output=BASE + 2 * SIZE, extra=[("ADD", dict(rd=18, rs1=18, rs2=22))]), "outside one port or range"),
    (dict(streamed=BASE + SIZE, output=BASE + 4 * SIZE, bases=(
        [("LUI", dict(rd=17, upper_immediate=0x90001)), ("ADDI", dict(rd=18, rs1=17, immediate=0x800))],
        constant(19, BASE + 4 * SIZE))), "one LUI does not state every place of its port or range"),
    # A word reads the LUI before the ADDI, so the two are not one constant.
    (dict(streamed=BASE + SIZE, output=BASE + 4 * SIZE, bases=(
        [("LUI", dict(rd=18, upper_immediate=0x90001)), ("ADDI", dict(rd=16, rs1=18, immediate=0)),
         ("ADDI", dict(rd=18, rs1=18, immediate=0x800))], constant(19, BASE + 4 * SIZE))),
     "one LUI does not state every place of its port or range"),
    (dict(extra=[("ADD", dict(rd=5, rs1=18, rs2=19))]), "ADD reads a DRAM address"),
    (dict(extra=[("SW", dict(rs1=0, rs2=18, immediate_low=0, immediate_high=0))]), "SW reads a DRAM address"),
    (dict(extra=[("DMA_LOAD_ANY", dict(LOAD[1], size_register=18)), WAIT]), "DMA_LOAD_ANY reads a DRAM address"),
    (dict(extra=[("ADDI", dict(rd=7, rs1=0, immediate=0)), LOAD, WAIT]), "a DMA address does not start from a constant"),
    (dict(extra=[("DMA_CONFIG_ANY", dict(channel=0, host_base_register=5))]), "a DMA base other than zero"),
    (dict(extra=[("BGE", dict(branch(2)[1], rs1=0, rs2=22)), NOP]), "BGE is a branch that the walk does not take"),
    (dict(extra=[("ECALL", {})]), "the image has 2 ECALL words and not one"),
    (dict(extra=[jump(-7), NOP]), "ECALL halts without its completion"),
    (dict(extra=[jump(5000), NOP]), "redirect leaves the program"),
    (dict(extra=[jump(0), NOP]), "the image does not end within 1000 words"),
])
def test_a_loop_that_cannot_be_followed_runs_alone(design, capsys, monkeypatch, form, reason):
    monkeypatch.setattr(launch_link, "WALK_WORDS", 1000)
    calls, images = loops(design, then("%x, %y"), **form)
    assert launch_groups(calls, images, 1 << 17, design) == [calls[:1], calls[1:]]
    line, = capsys.readouterr().out.splitlines()
    assert line.startswith("image loop runs alone, ") and line.endswith(reason)


@pytest.mark.parametrize("value, compare", [
    (("XORI", dict(rd=5, rs1=20, immediate=1)), ("BEQ", 5, 0)), (("XORI", dict(rd=5, rs1=20, immediate=1)), ("BNE", 5, 0)),
    (("ADDI", dict(rd=5, rs1=20, immediate=-1 & 0xFFF)), ("BLT", 5, 0)), (("ADDI", dict(rd=5, rs1=20, immediate=0)), ("BLT", 0, 5)),
    (("SLTIU", dict(rd=5, rs1=20, immediate=1)), ("BEQ", 5, 0)), (("SLTIU", dict(rd=5, rs1=4, immediate=-1 & 0xFFF)), ("BEQ", 5, 0)),
])
def test_the_walk_lists_the_transfers_that_the_words_run(design, value, compare):
    """In one round, in both, or in none, a branch skips a load. Its delay slot sets the address of the next one."""
    name, first, second = compare
    skip = name, dict(branch(4)[1], rs1=first, rs2=second)
    image = looped(design, extra=[value, skip, ("ADDI", dict(rd=7, rs1=18, immediate=0)), LOAD, WAIT, LOAD, WAIT])
    walked = launch_link._walk(image.code, image.abi, design)
    assert [address - BASE for _, address, _ in walked] == executed(image.code)[0]


def test_a_range_takes_as_many_slots_as_it_needs(design):
    calls, images = loops(design, then("%x, %y"), output=BASE + 4 * SIZE)
    images["loop"][0].abi["loop"]["streamed_bytes"] = 3 * SIZE
    assert link(calls, images, design).record["addresses"][0] == [
        BASE, BASE + SIZE, BASE + 8192, BASE + 8192 + SLOT_BYTES]


LINK = 24
MOVED = "ADD", dict(rd=4, rs1=4, rs2=LINK)


@pytest.mark.parametrize("early, reader", [
    # The link was zero before the call, and with zero the branch would skip a second address of the store.
    ([("BEQ", dict(branch(3)[1], rs1=LINK, rs2=0)), NOP, UPPER], "BEQ"),
    # The store takes its tile from another place in VMEM.
    ([MOVED], "ADD"),
    ([("AUIPC", dict(rd=LINK, upper_immediate=0)), MOVED], "ADD"),
    # The same, unless the bytes that the image loaded are zero and the link gets another value.
    ([*constant(5, 0), *constant(10, 0x80000), ("LHU", dict(rd=5, rs1=10, immediate=0)), *[NOP] * 4, on_data(3), NOP,
      *constant(LINK, 0), MOVED], "ADD"),
])
def test_an_image_that_uses_its_own_place_as_a_value_runs_alone(design, linked, capsys, early, reader):
    """What a call and an AUIPC write depends on where the image stands, and a launch moves the image."""
    calls, images, _ = linked
    tool = launch_link._tool("transfer_calls")
    image = program(design, 2, first=[("ADDI", dict(rd=LINK, rs1=0, immediate=0))], early=early)
    names, words = [name for name, _ in decoded(design, image.code)], [word for word, in struct.iter_unpack("<I", image.code)]
    load = names.index("DMA_LOAD_ANY")
    words[load:load + 2] = tool.call(LINK, len(words) - load), tool.SLOT
    words += tool.routine(tool.LOAD, (7, 4, 9, LINK, 25, 26, 27, 28, 29))
    images["b"] = SimpleNamespace(code=struct.pack(f"<{len(words)}I", *words), abi=image.abi), None
    assert launch_groups(calls, images, 1 << 17, design)[:2] == [[calls[0]], [calls[1]]]
    line, = capsys.readouterr().out.splitlines()
    assert line.startswith("image b runs alone, word ") and line.endswith(f"{reader} reads its own place or a DRAM address")


def test_images_with_calls_share_a_launch_and_a_stored_tensor(design, linked):
    """The routines of an image stand behind its last word, and the launch jumps over them to the next image."""
    from atlas_mlir.exactness.penguin_model import run_at

    calls, images, _ = linked
    call_blocks = launch_link._tool("call_blocks").call_blocks
    plain, called = link(calls[:2], images, design), {}
    for name, (image, group) in images.items():
        code, record, _ = call_blocks(design, image.code)
        assert len(record["calls"]) == len(image.abi["inputs"]) + 1
        called[name] = replace(image, code=code), group
        assert launch_link._can_move(name, called[name][0], design) == launch_link._can_move(name, image, design)
    assert launch_groups(calls, called, 1 << 17, design) == launch_groups(calls, images, 1 << 17, design)
    launch = link(calls[:2], called, design)
    assert launch.record["addresses"] == plain.record["addresses"]
    # One jump and its NOP stand in place of the two words that publish the completion of the first image.
    assert len(launch.code) == sum(len(called[name][0].code) for name in "ab")
    memory, found = bytes(at * 31 % 253 for at in range(4 * SLOT_BYTES)), []
    for code, size in ((plain.code, 2048), (launch.code, 32)):
        run, after = run_at(code, BASE, memory, max_cycles=200_000)
        assert run.halt == "ecall" and {row["bytes"] for row in run.dma} == {size}
        found.append((after, [sorted((row["op"], row["addr"] + at) for row in run.dma[start:start + 2048 // size]
                                     for at in range(0, size, 32)) for start in range(0, len(run.dma), 2048 // size)]))
    assert found[0] == found[1]


def test_tiles_in_vmem_serve_later_launches_and_their_places_the_next_tiles(design):
    """Image a copies its input, and image b its second one, so a wrong tile shows in the last result."""
    from atlas_mlir.exactness.penguin_model import bus_target, run_at

    groups, images = launches_of(
        ["%0 = a(%x)", "%1 = a(%y)", "%2 = b(%x, %y)", "",
         "%3 = b(%0, %1)", "%4 = b(%3, %0)", "%5 = a(%3)", "%6 = a(%4)", "", "%7 = b(%4, %6)"], ["%2", "%5", "%7"],
        a=program(design, 1), b=program(design, 2))
    table, _ = place_launches(groups, images, moves_of(images, design))
    launches = [link_launch(group, images, design, table) for group in groups]
    places = [table[call, len(call.arguments)] for group in groups for call in group]
    kept = launch_link.KEPT
    assert [source for _, source in places] == [kept, kept, None, kept, kept, None, kept, None]
    # The last one stands where %3 was until the image before it.
    assert [at - WINDOW.base for at, source in places if source] == [8192, 2048, 0, 4096, 0]
    _, window = bus_target(WINDOW.base, WINDOW.capacity_bytes)
    for handed_on in True, False:
        banks, results = bytes(WINDOW.capacity_bytes), []
        for launch in launches:
            memory = bytearray(8 * SLOT_BYTES)
            for value, port in launch.inputs:
                at = port["address"] - BASE
                memory[at:at + 2048] = (X, Y)[value.index]
            run, after = run_at(launch.code, BASE, bytes(memory), max_cycles=200_000, vmem=[(window, banks)],
                                dump_vmem=[(window, len(banks))])
            banks = run.vmem[0] if handed_on else banks
            results += [after[port["address"] - BASE:][:2048] for _, port in launch.outputs]
        assert (results == [Y, Y, X]) == handed_on


def launches_of(rows, returns, *, arguments="xy", hosts=None, **images):
    """Build calls with the ports of each image. An empty row starts the next launch.
    HOSTS gives the input and output counts of host calls, which have no image."""
    ports = {name: (len(image.abi["inputs"]), len(image.abi["outputs"])) for name, image in images.items()} | (hosts or {})
    kinds = {name: "({}) -> ({})".format(*(", ".join([PANEL] * n) for n in sizes)) for name, sizes in ports.items()}
    body = [re.sub(r"= (\w+)(.*)", lambda m: f"= func.call @{m[1]}{m[2]} : {kinds[m[1]]}", row) for row in rows]
    types = ", ".join([PANEL] * len(returns))
    inputs = ", ".join(f"%{name}: {PANEL}" for name in arguments)
    calls = iter(ir.entry_function(ir.parse("\n".join([
        *(f"func.func private @{name}{kind}" for name, kind in kinds.items()),
        f"func.func @main({inputs}) -> ({types}) {{", *body,
        f"func.return {', '.join(returns)} : {types}", "}"]))).body.block.ops)
    groups = [[]]
    for row in rows:
        groups[-1].append(next(calls)) if row else groups.append([])
    return groups, {name: (image, None) for name, image in images.items()}


def moves_of(images, design):
    return {name: launch_link._can_move(name, image, design) for name, (image, _) in images.items()}


def run_launches(launches, *inputs):
    """Run LAUNCHES on Penguin, each with the memories as the one before left them. Return the tiles that each stores in DRAM."""
    from atlas_mlir.exactness.penguin_model import run_at

    vmem, memory, results = bytes(WINDOW.capacity_bytes), bytearray(16 * SLOT_BYTES), []
    for launch in launches:
        for value, port in launch.inputs:
            at = port["address"] - BASE
            memory[at:at + SIZE] = inputs[value.index]
        run, after = run_at(launch.code, BASE, bytes(memory), max_cycles=200_000, vmem=[(0, vmem)], dump_vmem=[(0, len(vmem))])
        assert run.halt == "ecall"
        vmem, memory[:] = run.vmem[0], after
        results.append([after[port["address"] - BASE:][:SIZE] for port in launch.stored])
    return results


X, Y = (bytes(at * step % 253 for at in range(2048)) for step in (31, 37))


def test_the_host_writes_a_tile_again_after_a_launch_with_a_loop_that_reads_it_twice(design):
    """Image two reads %x at the second place of the loop, 2 KB into its slot, where the one LUI of image one does not reach."""
    groups, images = launches_of(["%a, %b = loop(%x, %x)", "%c = two(%y, %x)", "", "%d = one(%x)"], ["%a", "%b", "%c", "%d"],
                                 loop=looped(design, apart=SIZE), two=program(design, 2), one=program(design, 1))
    table, _ = place_launches(groups, images, moves_of(images, design))
    launches = [link_launch(group, images, design, table) for group in groups]
    assert table[groups[0][1], 1][0] == table[groups[0][0], 1][0] == table[groups[0][0], 0][0] + SIZE
    assert [value.index for value, _ in launches[1].inputs] == [0] and not launches[1].relayed
    assert run_launches(launches, X, Y) == [[X, X, X], [X]]


def check_waiting_tile(design, writes, places, message):
    """Plant each placement, compare its result on Penguin and check the linker's verdict independently."""
    groups, images = launches_of(["%r = one(%y)", "%a = one(%x)", "", "%b = own(%y)", "", "%c = two(%b, %a)"], ["%r", "%c"],
                                 one=program(design, 1), own=program(design, 1, late=writes), two=program(design, 2))
    moves = moves_of(images, design)
    table, _ = place_launches(groups, images, moves)
    tile = (groups[0][1], 1), (groups[2][0], 1)
    for at, right in places.items():
        placed = table | dict.fromkeys(tile, (WINDOW.base + at, launch_link.KEPT))
        results = run_launches([link_launch(group, images, design, placed) for group in groups], X, Y)
        assert (results == [[Y], [Y], [X]]) == right
        with nullcontext() if right else pytest.raises(ValueError, match=message):
            check_kept(groups, images, placed, moves)
    return moves, [table[port] for port in tile]


def test_a_tile_waits_on_bytes_that_no_image_uses_meanwhile(design):
    """Image one copies its input and image two its second one. Image own writes the first KB of banks 0 and 3 besides."""
    writes = [word for bank in (0, 3) for word in (("LUI", dict(rd=10, upper_immediate=bank << 4)),
                                                   ("VSTORE", dict(source=0, rs1=10, immediate=0)), *[NOP] * 40)]
    # The same tile in the bytes image own writes, right behind them, and where it holds its input.
    places = {SIZE: True, 0: False, 1024: True, 3 * BANK: False, 2 * BANK: False}
    moves, tile = check_waiting_tile(design, writes, places, "runs over a tile that waits in VMEM")
    assert {name: sorted({start // BANK for start, _ in own}) for name, (_, own) in moves.items()} == dict(
        one=[2], own=[0, 2, 3], two=[2])
    assert tile == [(WINDOW.base + SIZE, launch_link.KEPT)] * 2


def test_a_tile_is_whole_until_something_takes_its_bytes(design):
    """Image two reads %a last, and a launch that ends right there still has it."""
    late = lambda line: [("LUI", dict(rd=10, upper_immediate=line >> 12)), ("VSTORE", dict(source=0, rs1=10, immediate=line & 0xFFF))]
    groups, images = launches_of(["%a = one(%x)", "%b = two(%a, %y)", "%c = own(%y)", "%d = one(%y)", "", "%e = two(%b, %d)"], ["%c", "%e"],
                                 one=program(design, 1), two=program(design, 2), own=program(design, 1))
    kept, whole = launch_link.KEPT, (0, SIZE, False)
    tile = lambda *uses, at: dict.fromkeys(uses, (WINDOW.base + at, kept))
    (one, two, own, last), (reader,) = groups
    check = lambda table: check_kept(groups, images, table, moves_of(images, design))
    table = {(call, i): (BASE, None) for call in (one, two, own, last, reader) for i in range(3)} | tile((one, 1), (two, 0), at=0)
    for line, there in ((None, [whole]), (SIZE // 32, [whole]), (0, []), (0x60000, [])):
        # The last one leaves VMEM, so the walk does not know which bytes it takes.
        if line is not None:
            images["own"] = program(design, 1, late=late(line)), None
        assert check(table)[0] == (*there,)
    images["own"] = images["one"]
    # %d takes the bytes of %a or the ones behind it, and waits for the next launch.
    for at, there in ((0, []), (1024, []), (SIZE, [whole])):
        placed = table | tile((last, 1), (reader, 1), at=at)
        assert check(placed) == {0: (*there, (at, SIZE, True)), 1: ((at, SIZE, False),)}
    # An access that the walk does not know may touch a tile that still has a reader.
    images["two"] = program(design, 2, late=late(0x60000)), None
    with pytest.raises(ValueError, match="image two runs over a tile that waits in VMEM"):
        check(table)


BYTE = "SB", dict(rs1=10, rs2=0, immediate_high=0, immediate_low=0)


@pytest.mark.parametrize("late, first, places", [
    ([*constant(10, 5000), BYTE], 5000, {2048: True, 4096: False}),
    # The second round of a loop writes this byte, and the first one byte 3,976.
    ([*constant(10, 3976), *constant(11, 0), *constant(12, 2), BYTE, ("ADDI", dict(rd=11, rs1=11, immediate=1)), NOP,
      ("BNE", dict(branch(-3)[1], rs1=11, rs2=12)), ("ADDI", dict(rd=10, rs1=10, immediate=1024))], 3976, {0: True, 4096: False}),
    # A DMA to byte 2,052 takes whole lines from byte 2,048 on.
    ([*constant(4, 513), *constant(7, BASE), ("DMA_LOAD_ANY", dict(
        channel=5, host_address_register=7, local_address_register=4, size_register=9)), ("DMA_WAIT_ANY", dict(channel=5))],
     2048, {0: True, 32: False})])
def test_an_image_that_writes_a_byte_of_a_tile_in_its_bank_is_refused(design, late, first, places):
    """Image own writes some bytes of bank 0 itself, the first one at FIRST, where a tile waits for image two."""
    moves, _ = check_waiting_tile(design, late, places, "image own runs over a tile that waits in VMEM")
    assert moves["own"][1][0][0] == first and X[904]


def test_the_walk_knows_the_bytes_of_every_access(design):
    """Register 10 holds 4,098, which is a byte for a scalar access and a word for the others. Register 11
    holds 33, a size that Penguin refuses and that this step takes as it is. Nothing sets register 5."""
    transfer = dict(channel=5, local_address_register=10, host_address_register=7, size_register=9)
    accesses = [
        ("VLOAD", dict(rs1=0), (0, 1024)), ("VLOAD", dict(rs1=10), (16384, 17408)), ("VLOAD", dict(rs1=5), None),
        ("VSTORE", dict(rs1=0), (0, 1024)), ("VSTORE", dict(rs1=10, immediate=0xFFF), (16256, 17280)),
        ("DMA_LOAD_ANY", transfer, (16384, 18432)), ("DMA_STORE_ANY", transfer, (16384, 18432)),
        ("DMA_LOAD_ANY", transfer | dict(size_register=11), (16384, 16417)),
        ("SB", dict(rs1=10, immediate_low=1), (4099, 4100)), ("SB", dict(rs1=10, immediate_high=127, immediate_low=29), (4095, 4096)),
        ("SH", dict(rs1=10), (4098, 4100)), ("SW", dict(rs1=10), (4096, 4100)),
        *((name, dict(rs1=10, immediate=3), (4100, 4104)) for name in ("LB", "LBU", "LH", "LHU", "LW", "SELD"))]
    rows = {row["id"]: row for row in design.isa["instructions"]}
    fields = {name: dict.fromkeys((operand["name"] for operand in row["operands"]), 0) for name, row in rows.items()}
    assert {name for name, *_ in accesses} == {name for name, row in rows.items() if "local_address_register" in fields[name]
                                               or any(domain["unit"].startswith("vmem") for domain in row["operand_domains"])}
    for name, given, span in accesses:
        image = program(design, 1, late=[*constant(7, BASE), *constant(10, 4098), *constant(11, 33), (name, fields[name] | given)])
        launch_link._walk(image.code, image.abi, design, spans := set())
        assert spans == {(0x80000, 0x80800), span}, name


def test_two_tiles_that_wait_at_the_same_time_share_no_byte(design):
    groups, images = launches_of(["%r = one(%y)", "%a = one(%x)", "%b = one(%y)", "", "%c = two(%b, %a)"], ["%r", "%c"],
                                 one=program(design, 1), two=program(design, 2))
    table, _ = place_launches(groups, images, moves := dict.fromkeys(images, (set(), [])))
    check_kept(groups, images, table, moves)
    kept, (_, one, two), (last,) = launch_link.KEPT, *groups
    assert table[one, 1] == table[last, 1] == (WINDOW.base + SIZE, kept) and table[two, 1] == (WINDOW.base, kept)
    planted = table | dict.fromkeys([(one, 1), (last, 1)], (WINDOW.base + 1024, kept))
    with pytest.raises(ValueError, match="image one runs over a tile that waits in VMEM"):
        check_kept(groups, images, planted, moves)


@pytest.mark.parametrize("place", [(BASE + 8 * SLOT_BYTES, None), (WINDOW.base + SIZE, launch_link.KEPT)], ids=("DRAM", "elsewhere"))
def test_a_tile_that_is_read_in_vmem_was_stored_there(design, place):
    groups, images = launches_of(["%a = one(%x)", "%b = one(%a)"], ["%b"], one=program(design, 1))
    moves = dict(one=(set(), []))
    table, _ = place_launches(groups, images, moves)
    check_kept(groups, images, table, moves)
    maker, reader = groups[0]
    assert table[maker, 1] == table[reader, 0] == (WINDOW.base, launch_link.KEPT)
    with pytest.raises(ValueError, match="image one reads a tile in VMEM that no image has stored there"):
        check_kept(groups, images, table | {(maker, 1): place}, moves)


def test_a_tile_is_read_only_in_the_layout_that_was_stored(design):
    groups, images = launches_of(["%a = one(%x)", "%r = one(%y)", "", "%c = last(%a)"], ["%r", "%c"],
                                 one=program(design, 1), last=program(design, 1))
    images["last"][0].abi["inputs"][0]["layout"] = "row_major"
    table, _ = place_launches(groups, images, moves := dict.fromkeys(images, (set(), [])))
    (maker, _), (reader,) = groups
    assert table[reader, 0][1] is None
    planted = table | dict.fromkeys([(maker, 1), (reader, 0)], (WINDOW.base, launch_link.KEPT))
    with pytest.raises(ValueError, match="image last reads a tile in VMEM that no image has stored there"):
        check_kept(groups, images, planted, moves)
    check_stored(groups, images, table)
    with pytest.raises(ValueError, match="launch 1 reads a tile in DRAM where it does not lie"):
        check_stored(groups, images, table | {(reader, 0): (table[maker, 1][0], launch_link.RELAYED)})


@pytest.mark.parametrize("tile, message", [(0, "launch 2 reads a tile"), (1, "the join reads a tile")])
def test_nothing_is_written_over_a_tile_in_dram_that_something_still_reads(design, tile, message):
    """The third launch reads %a where the first one stored it, and %w and %b wait for the join."""
    (*groups, (join,)), images = launches_of(
        ["%a = one(%x)", "%w = one(%y)", "", "%b = one(%y)", "", "%c = two(%y, %a)", "",
         "%j = join(%w, %b, %c)"], ["%j"], hosts=dict(join=(3, 1)), one=program(design, 1), two=program(design, 2))
    moves = dict.fromkeys(images, (set(), [(0, WINDOW.capacity_bytes)]))  # The images use all of VMEM.
    table, _ = place_launches(groups, images, moves, join=join)
    (first, second), (between,), (last,) = groups
    place = table[(first, second)[tile], 1][0]
    assert table[last, 1] == (table[first, 1][0], launch_link.RELAYED)
    assert table[second, 1][1] == table[between, 1][1] == launch_link.WAITING
    check_stored(groups, images, table)
    for at in place, place + 1024, place - 1024:
        with pytest.raises(ValueError, match=message):
            check_stored(groups, images, table | {(between, 1): (at, launch_link.WAITING)})
    check_stored(groups, images, table | {(between, 1): (place + SIZE, launch_link.WAITING)})  # Right behind the tile.


@pytest.mark.parametrize("key", [(0, 1), (1, 0)], ids=("stored", "loaded"))
def test_a_tile_that_an_image_reads_was_stored_there_by_its_launch(design, key):
    groups, images = launches_of(["%a = one(%x)", "%b = one(%a)"], ["%b"], one=program(design, 1))
    table, _ = place_launches(groups, images, dict(one=(set(), [(0, WINDOW.capacity_bytes)])))  # The image uses all of VMEM.
    port = groups[0][key[0]], key[1]
    assert table[groups[0][0], 1] == table[groups[0][1], 0] == (table[port][0], None)
    check_stored(groups, images, table)
    with pytest.raises(ValueError, match="launch 0 reads a tile in DRAM where it does not lie"):
        check_stored(groups, images, table | {port: (table[port][0] + 4 * SLOT_BYTES, None)})


@pytest.mark.parametrize("room", [0, 4])
def test_the_addis_for_the_tiles_of_a_loop_cost_no_launch(design, room):
    """The loop reads %x and %y in one range, so image one gets an ADDI, if both of its calls still fit in one launch."""
    (calls,), images = launches_of(
        ["%a = one(%y)", "%b = one(%x)", "%h = host(%b)", "%c, %d = loop(%x, %y)"], ['%a', '%h', '%c', '%d'],
        hosts=dict(host=(1, 1)), one=program(design, 1, late=[NOP] * 32), loop=looped(design))
    assert odd_ports(calls, images) == {"one": {0: 0}}
    groups, ready = plan_launches(calls, images, 2 * (len(images["one"][0].code) + room), design, moves := {})
    assert groups == [calls[:2], calls[2:3], calls[3:]] and (ready == images) == (not room)
    assert moves == {name: launch_link._can_move(name, image, design) for name, (image, _) in ready.items()}


def test_a_tile_that_a_launch_loads_straight_from_an_input_lies_at_no_port(design):
    groups, images = launches_of(
        ["%a = one(%x)", "", "%b = two(%x)"], ['%a', '%b'],
        one=program(design, 1), two=program(design, 1))
    table, _ = place_launches(groups, images, dict.fromkeys(images, (set(), [])))
    assert table[groups[-1][0], 0] == (table[groups[0][0], 0][0], launch_link.RELAYED)
    check_stored(groups, images, table)
    images["one"][0].abi["inputs"][0]["step"] = 64
    with pytest.raises(ValueError, match="reads a tile in DRAM where it does not lie"):
        check_stored(groups, images, table)


@pytest.mark.parametrize("room, loop", [(33, False), (38, True), (52, False), (52, True)])
def test_a_launch_copies_a_tile_again_if_keeping_it_leaves_too_little_room(design, tmp_path, monkeypatch, room, loop):
    """A host tile or the inputs of a loop wait across a launch with eight ports. In 33 KiB the ports overflow,
    in 38 KiB only the application. With room the last launch reads the waiting tiles in place."""
    from atlas_mlir_native import authored_application as app

    busy = "%p = busy(%y, %y, %y, %y, %y, %y, %y)"
    rows = (["%a = one(%x)", "%b = one(%x)", busy, "%s, %t = loop(%a, %b)"] if loop else
            ["%s = one(%x)", busy, "%t = one(%x)"])
    (calls,), images = launches_of(rows, ["%s", "%p", "%t"], one=program(design, 1), busy=program(design, 7),
                                   loop=looped(design, apart=SIZE))
    linked = tmp_path / "linked.mlir"
    linked.write_text(ir.print_generic(calls[0].parent_op().parent_op()))
    for name in ("image-graph.json", "compile.json", "input.mlir", "abi.json", "program.bin"):
        (tmp_path / name).touch()
    for name, (image, _) in images.items():
        image.abi["geometry"].update(tile_m=32, register_bytes=64, result_registers=32)
        images[name] = image, tmp_path / "compile.json"
    # Leave room for the middle image alone.
    region = app.SOC.memory_region
    imem = replace(region("atlas_imem"), capacity_bytes=len(images["busy"][0].code))
    monkeypatch.setattr(type(app.SOC), "memory_region", lambda _, name: imem if name == "atlas_imem" else region(name))
    memory, *rest = app.deployment_ddr({})
    limited = replace(memory, capacity_bytes=BASE + room * 1024 - memory.base)
    monkeypatch.setattr(app, "deployment_ddr", lambda _: (limited, *rest))
    tile = SimpleNamespace(shape=(32, 32), dtype="bf16", nbytes=SIZE)
    case = SimpleNamespace(inputs=[tile] * 2, outputs=[tile] * 3)
    launches, *_ = app.publish_placed(tmp_path / "app", linked, images, {}, [dict(name=n, kind="input") for n in "xy"],
                                     [None, None], case, "test", design=design, clock=1, onchip=False, last_steps=[None, None])
    assert bool(launches[-1].relayed) == (room == 52)
    assert run_launches(launches, X, Y) == ([[X, X], [Y], [X, X]] if loop else [[X], [Y], [X]])


@pytest.mark.parametrize("room, joined", [(18432, True), (18431, False)])
def test_a_round_that_needs_more_dram_than_there_is_stays_out(design, room, joined):
    """With an ADDI for the tile that the loop also reads, the last image joins the others, and more tiles lie in DRAM at once."""
    (calls,), images = launches_of(
        ["%a, %b = loop(%x, %y)", "%c = reader(%b)", "%d = one(%y)"], ['%a', '%c', '%d'],
        loop=looped(design), one=program(design, 1), reader=program(design, 1))
    groups, ready = plan_launches(calls, images, 1 << 17, design, moves := {}, end=BASE + room)
    assert groups == ([calls] if joined else [calls[:2], calls[2:]]) and (ready != images) == joined
    place_launches(groups, ready, moves, end=BASE + room)


@pytest.mark.parametrize("room, joined", [(16384, True), (16383, False)])
def test_launches_that_are_filled_once_more_need_no_more_dram_than_there_is(design, room, joined):
    """The loop reads two tiles as one range, which two images stored each in a slot of its own."""
    (calls,), images = launches_of(
        ["%r = one(%y)", "%a = one(%x)", "%b = one(%y)", "%c, %d = loop(%a, %b)"], ['%r', '%c', '%d'],
        one=program(design, 1), loop=looped(design, apart=SIZE))
    groups, ready = plan_launches(calls, images, 1 << 17, design, moves := {}, end=BASE + room)
    assert groups == ([calls] if joined else [calls[:3], calls[3:]])
    place_launches(groups, ready, moves, end=BASE + room)


def test_a_range_has_its_place_before_the_images_that_make_its_tiles(design, monkeypatch):
    """The program returns %a, so the tiles of the first range are in DRAM. The second loop wants %b in another range, and the
    first one has it."""
    (calls,), images = launches_of(
        ["%a = one(%y)", "%b = one(%x)", "%c = one(%x)", "%d, %e = loop(%a, %b)",
         "%f, %g = loop(%b, %c)"], ['%a', '%d', '%e', '%f', '%g'],
        one=program(design, 1), loop=looped(design, apart=SIZE))
    assert launch_groups(calls, images, 1 << 17, design) == [calls[:3], calls[3:4], calls[4:]]
    groups = launch_groups(calls, images, 1 << 17, design, moves := {}, ranges=True)
    assert groups == [calls[:4], calls[4:]]
    table, _ = place_launches(groups, images, moves)
    check_stored(groups, images, table)
    (first, _), (second, _) = table[calls[0], 1], table[calls[1], 1]
    assert second == first + SIZE and table[calls[4], 0][1] is table[calls[4], 1][1] is None
    assert run_launches([link_launch(group, images, design, table) for group in groups], X, Y) == [[Y, X, X, Y, X], [X, X]]
    # Planted, image two stores its tile elsewhere, or no range comes first where the places are given.
    with pytest.raises(ValueError, match="launch 0 reads a tile in DRAM where it does not lie"):
        check_stored(groups, images, table | {(calls[1], 1): (second + 4 * SLOT_BYTES, None)})
    monkeypatch.setattr(launch_link, "_own_ranges", lambda rows: {})
    with pytest.raises(ValueError, match="needs a tensor of the launch in another place"):
        place_launches(groups, images, moves)


def test_a_loop_that_reads_one_tile_twice_starts_a_launch(design):
    (calls,), images = launches_of(
        ["%a = one(%x)", "%b, %c = loop(%a, %a)"], ['%b', '%c'],
        one=program(design, 1), loop=looped(design, apart=SIZE))
    groups, ready = plan_launches(calls, images, 1 << 17, design, moves := {})
    assert groups == launch_groups(calls, images, 1 << 17, design, ranges=True) == [calls[:1], calls[1:]]
    table, _ = place_launches(groups, ready, moves)
    for group in groups:
        link_launch(group, ready, design, table)


def test_a_range_does_not_come_first_for_more_bytes_over_dram(design):
    """With as many launches, the range alone would take 2,048 bytes more over DRAM."""
    (calls,), images = launches_of(
        ["%a = one(%y)", "%b = one(%y)", "%c, %d = loop(%x, %a)", "%e = one(%y)"], ['%b', '%d'],
        one=program(design, 1), loop=looped(design, apart=SIZE))
    plain = fill_launches(calls, images, 280, design, {})
    ranged = fill_launches(calls, images, 280, design, {}, ranges=True)
    assert plain != ranged and len(plain) == len(ranged) == 2
    assert plan_launches(calls, images, 280, design, {}) == (plain, images)


@pytest.mark.parametrize("room, launches", [(8, 3), (10, 2)])
def test_a_range_does_not_come_first_where_its_launch_has_no_room(design, room, launches):
    """The program returns five tiles. The first loop can join the images before it, but then more tiles lie there at a time."""
    (calls,), images = launches_of(
        ["%a = one(%y)", "%b = one(%x)", "%c = one(%x)", "%d, %e = loop(%a, %b)",
         "%f, %g = loop(%b, %c)"], ['%a', '%d', '%e', '%f', '%g'],
        one=program(design, 1), loop=looped(design, apart=SIZE))
    end = BASE + room * SIZE
    groups, ready = plan_launches(calls, images, 1 << 17, design, moves := {}, end=end)
    assert len(groups) == launches
    table, _ = place_launches(groups, ready, moves, end=end)
    check_stored(groups, ready, table)


def test_a_later_launch_reads_the_tiles_of_a_range_where_they_lie(design):
    """The loop of the first launch has %b 2,048 bytes into a slot, where the LUI of image one does not reach."""
    groups, images = launches_of(
        ["%a = one(%y)", "%b = one(%x)", "%c, %d = loop(%a, %b)", "",
         "%e, %f = loop(%a, %b)", "", "%g = one(%b)"], ['%a', '%c', '%d', '%e', '%f', '%g'],
        one=program(design, 1), loop=looped(design, apart=SIZE))
    table, _ = place_launches(groups, images, {
        name: launch_link._can_move(name, image, design) for name, (image, _) in images.items()})
    check_stored(groups, images, table)
    (first, _, loop), (again,), (last,) = groups
    assert [table[again, i] for i in (0, 1)] == [(table[loop, i][0], launch_link.RELAYED) for i in (0, 1)]
    assert table[last, 0][1] is None
    launches = [link_launch(group, images, design, table) for group in groups]
    assert run_launches(launches, X, Y) == [[Y, X, Y, X], [Y, X], [X]]


def test_a_tile_takes_the_middle_of_a_slot_where_an_addi_leads_there(design):
    """Only two whole slots are free here, and three tiles of image two wait there together. A LUI alone states its result."""
    groups, images = launches_of(
        ["%r = one(%y)", "%a = two(%x, %y)", "%b = two(%y, %x)", "%c = two(%x, %y)", "",
         "%d = last(%a, %b)", "%e = last(%c, %d)"], ["%r", "%e"],
        one=program(design, 1), two=program(design, 2), last=program(design, 2))
    full = lambda images: {name: (launch_link._can_move(name, image, design)[0], [(2 * SLOT_BYTES, WINDOW.capacity_bytes)])
                           for name, (image, _) in images.items()}
    held = lambda images, **more: sorted(
        at - WINDOW.base for call, places in kept_tiles(groups, images, full(images), **more).items() for at in places.values())
    assert len({*held(images)}) == 2
    assert {*held(images, odd=(odd := {}))} == {0, 2048, 4096, 6144} and odd == {"two": {2}, "last": {0}}
    ready = {name: (in_place(image, dict.fromkeys(odd.get(name, ()), 0), design), None) for name, (image, _) in images.items()}
    assert ["step" in ready["two"][0].abi[role][0] for role in ("inputs", "outputs")] == [False, True]
    table, _ = place_launches(groups, ready, moves := full(ready))
    check_kept(groups, ready, table, moves)
    # Without the ADDI, the moved words cannot state the place, and the launch is refused.
    with pytest.raises(ValueError, match="does not use its slot"):
        [link_launch(group, images, design, table) for group in groups]
    launches = [link_launch(group, ready, design, table) for group in groups]
    assert len({port["address"] for port in launches[0].kept}) == 3 and launches[0].record["reached"] == [[], *[[[2, 0]]] * 3]
    assert run_launches(launches, X, Y) == [[Y], [X]]


def test_an_image_stores_its_tile_in_the_middle_of_a_slot_for_the_range_of_a_loop(design):
    """A LUI alone states the result of image two, and %b lies 2,048 bytes behind %a. The program returns %a."""
    (calls,), images = launches_of(
        ["%a = two(%y, %x)", "%b = two(%x, %y)", "%c, %d = loop(%a, %b)"], ['%a', '%c', '%d'],
        two=program(design, 2), loop=looped(design, apart=SIZE))
    assert launch_groups(calls, images, 1 << 17, design) == [calls[:2], calls[2:]]
    groups, ready = plan_launches(calls, images, 1 << 17, design, moves := {})
    assert groups == [calls] and "step" in ready["two"][0].abi["outputs"][0]
    table, _ = place_launches(groups, ready, moves)
    assert run_launches([link_launch(calls, ready, design, table)], X, Y) == [[X, Y, X, Y]]


@pytest.mark.parametrize("spare", [0, 3])
def test_the_addis_for_the_middle_of_a_slot_cost_no_launch(design, spare):
    """The loop needs %b 2,048 bytes behind %a, so image two would state its result with an ADDI, in SPARE more words. If they
    do not fit, they would push %b out of its launch, where it is the only output, which has to go to DRAM."""
    (calls,), images = launches_of(
        ["%r = two(%x, %y)", "%a = two(%x, %y)", "%b = two(%y, %x)", "%c, %d = loop(%a, %b)"], ['%r', '%c', '%d'],
        two=program(design, 2), loop=looped(design, apart=SIZE, extra=[NOP] * 9))
    capacity = 3 * len(images["two"][0].code) + 4 * spare
    groups, ready = plan_launches(calls, images, capacity, design, moves := {})
    assert launch_groups(calls, images, capacity, design) == [calls[:3], calls[3:]] and len(groups) == 2
    assert (ready == images) == (not spare) and moves == {
        name: launch_link._can_move(name, image, design) for name, (image, _) in ready.items()}
    assert bool(kept_tiles(groups, ready, moves)) == bool(spare)


def test_the_middle_of_a_slot_costs_no_launch_that_the_second_filling_saved(design):
    """The second filling joins the first loop with the images before it. The ADDIs for the other loop would end a launch,
    though 8,192 fewer bytes would go over DRAM."""
    (calls,), images = launches_of(
        ["%r = one(%y)", "%a = one(%x)", "%b = one(%y)",
         "%c, %d = loopa(%a, %b)", "%h = host(%c)", "%s = two(%h, %y)",
         "%u = two(%h, %y)", "%v = two(%y, %h)", "%p = two(%h, %y)",
         "%q = two(%h, %y)", "%f, %g = loopb(%u, %v)"], ['%r', '%d', '%s', '%p', '%q', '%f', '%g'],
        hosts=dict(host=(1, 1)), one=program(design, 1), loopa=looped(design, apart=SIZE),
         two=program(design, 2, late=[NOP] * 96), loopb=looped(design, apart=SIZE))
    capacity = 3 * len(images["two"][0].code)
    assert len(launch_groups(calls, images, capacity, design)) == 5
    groups = fill_launches(calls, images, capacity, design, moves := {})
    kept_tiles(groups, images, moves, odd=(odd := {}))
    ready = {name: (in_place(image, dict.fromkeys(odd.get(name, ()), 0), design), None) for name, (image, _) in images.items()}
    assert len(groups) == 4 and len(fill_launches(calls, ready, capacity, design, {})) == 5
    assert plan_launches(calls, images, capacity, design, {}) == (groups, images)


@pytest.mark.parametrize("work, loops, again, taken", [(10, 6, False, False), (2, 2, False, False), (2, 2, True, True)])
def test_the_middle_of_a_slot_is_taken_only_for_fewer_bytes_over_dram(design, work, loops, again, taken):
    """One whole slot is free. The pair of the loops would take it for a long time from the tiles that wait in turn. That is
    worth it if each loop reads a tile of the pair twice."""
    rows = ["%r = two(%x, %y)", "%a = one(%x)", "%b = two(%y, %x)"]
    rows += [row for i in range(work) for row in (f"%w{i} = one(%x)", f"%d{i} = one(%w{i})")]
    rows += ["%h = host(%x)", *(f"%u{i}, %v{i} = loop(%a, %b)" for i in range(loops))]
    writes = [*constant(10, SLOT_BYTES // 4), *constant(11, WINDOW.capacity_bytes // 4)]
    body = [("VSTORE", dict(source=0, rs1=10, immediate=0)), *[NOP] * 40, ("ADDI", dict(rd=10, rs1=10, immediate=256))]
    writes += [*body, ("BNE", dict(branch(-len(body))[1], rs1=10, rs2=11)), NOP]
    ahead = [("ADDI", dict(rd=7, rs1=18, immediate=0)), LOAD, WAIT] * again
    (calls,), images = launches_of(
        rows, ["%r", "%h", f"%u{loops - 1}", f"%v{loops - 1}"],
        hosts=dict(host=(1, 1)), one=program(design, 1, first=writes), two=program(design, 2, first=writes),
        loop=looped(design, apart=SIZE, extra=writes, ahead=ahead))
    groups = fill_launches(calls, images, 1 << 17, design, moves := {})
    kept_tiles(groups, images, moves, odd=(odd := {}))
    assert odd and {tuple(own) for _, own in moves.values()} == {((SLOT_BYTES, WINDOW.capacity_bytes),)}
    again, ready = plan_launches(calls, images, 1 << 17, design, after := {})
    assert len(again) == len(groups) and [ready != images, after != moves] == [taken, taken]


@pytest.mark.parametrize("spare", [0, 1])
def test_an_image_that_could_not_move_past_an_addi_keeps_its_words(design, monkeypatch, spare):
    """The first image stores the pair of the loop, and the walk may take SPARE more words than it has. Its launch is full."""
    words = [*constant(9, SIZE), *constant(4, 0x20000), ("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0))]
    ports = [dict(index=max(0, i - 1), address=BASE + i * SLOT_BYTES, bytes=SIZE, dtype="bf16", layout="bf16_column_halves")
             for i in range(4)]
    for name, port in zip([LOAD, *[("DMA_STORE_ANY", LOAD[1])] * 3], ports, strict=True):
        words += [("LUI", dict(rd=7, upper_immediate=port["address"] >> 12)), name, WAIT]
    words += [*[NOP] * 96, ("ADDI", dict(rd=1, rs1=0, immediate=1)), *COMPLETION]
    code = struct.pack(f"<{len(words)}I", *(isa.encode(design.isa["instructions"], *word) for word in words))
    three = Image(code, dict(geometry=dict(input_base=BASE), inputs=ports[:1], outputs=ports[1:]))
    (calls,), images = launches_of(["%a, %b, %r = three(%x)", "%c, %d = loop(%a, %b)"], ["%r", "%c", "%d"],
                                   three=three, loop=looped(design, apart=SIZE))
    monkeypatch.setattr(launch_link, "WALK_WORDS", len(words) + spare)
    groups, ready = plan_launches(calls, images, len(code) + 4, design, moves := {})
    assert len(groups) == 2 and moves["three"][0] is not None and (ready == images) == (not spare)


def test_the_middle_of_a_slot_costs_no_words_for_nothing(design):
    """All plans have two launches that move equal bytes over DRAM, and the ADDIs would be more words."""
    (calls,), images = launches_of(
        ["%a = two(%y, %x)", "%b = two(%a, %y)", "%c = two(%x, %b)", "%d = two(%y, %a)",
         "%e, %f = loop(%d, %c)", "%g = two(%f, %b)", "%h = two(%a, %b)"], ['%e', '%g', '%h'],
        two=program(design, 2), loop=looped(design, apart=SIZE))
    for name, inputs in odd_ports(calls, images).items():
        images[name] = in_place(images[name][0], inputs, design), None
    groups = fill_launches(calls, images, 304, design, moves := {})
    kept_tiles(groups, images, moves, odd=(odd := {}))
    assert odd and plan_launches(calls, images, 304, design, moves) == (groups, images)


def fills(first, tiles, register):
    """Store TILES tiles of zeros from the start of bank FIRST on, in a loop that a counter ends."""
    body = [("VSTORE", dict(source=7, rs1=register, immediate=0)), *[NOP] * 40, ("ADDI", dict(rd=register, rs1=register, immediate=256)),
            ("ADDI", dict(rd=20, rs1=20, immediate=1)), ("SLTIU", dict(rd=21, rs1=20, immediate=tiles))]
    return [*constant(register, first << 16), ("ADDI", dict(rd=20, rs1=0, immediate=0)), *body,
            ("BNE", dict(branch(-len(body))[1], rs1=21, rs2=0)), NOP]


def spilled(design, late=()):
    """Fill bank 3 but for one tile, load a tile there, hold its halves in banks 2 and 3, and store them the other way round."""
    vector = lambda name, operand, register, half: (name, {operand: register, "rs1": 10, "immediate": 8 * half})
    load, store = (lambda n, half=0: vector("VLOAD", "destination", n, half)), (lambda n, half=0: vector("VSTORE", "source", n, half))
    words = [*fills(3, 255, 14), *constant(9, SIZE), ("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0)), *constant(7, BASE),
             *constant(4, 0x30000), LOAD, WAIT]
    for at, *rows in ((0x30000, load(0), load(1, 1)), (0x31000, store(0)), (0x21000, store(1)), (0x31000, load(2)),
                      (0x21000, load(3)), (0x20000, store(3), store(2, 1))):
        words += [*constant(10, at), *(word for row in rows for word in (row, *[NOP] * 40))]
    words += [*constant(7, BASE + SLOT_BYTES), *constant(4, 0x20000), ("DMA_STORE_ANY", dict(LOAD[1], channel=1)), WAIT_STORE,
              *late, ("ADDI", dict(rd=1, rs1=0, immediate=1)), *COMPLETION]
    ports = [dict(index=0, address=BASE + i * SLOT_BYTES, bytes=SIZE, dtype="bf16", layout="bf16_column_halves") for i in (0, 1)]
    code = struct.pack(f"<{len(words)}I", *(isa.encode(design.isa["instructions"], *word) for word in words))
    return Image(code, dict(geometry=dict(input_base=BASE), inputs=ports[:1], outputs=ports[1:]))


def low_plan(design, rows, returns, late=()):
    """Fill the launches of ROWS, where only bank 3 has room for a tile that waits past image busy."""
    busy = program(design, 1, late=[*fills(0, 768, 14), *fills(4, 512, 14)])
    (calls,), images = launches_of(rows, returns, one=program(design, 1), two=program(design, 2), busy=busy,
                                   spilled=spilled(design, late), early=spilled(design))
    images = {symbol(call): images[symbol(call)] for call in calls}
    return calls, images, *plan_launches(calls, images, 1 << 17, design, moves := {}), moves


RIGHT = [[X[1024:] + X[:1024], Y[1024:] + Y[:1024], X]]
WAITS = ["%r = early(%x)", "%a = one(%x)", "%b = spilled(%y)", "%s = busy(%b)", "%c = two(%s, %a)"]


def test_a_loop_leaves_bank_3_to_a_tile_that_waits(design):
    """Both loops of bank 3 take bank 1, and the tile takes the place of the one that runs while it waits."""
    calls, images, groups, ready, moves = low_plan(design, WAITS, ["%r", "%s", "%c"])
    assert groups == [calls] and {name for name in ready if ready[name] != images[name]} == {"early", "spilled"}
    assert moves["early"][1] == moves["spilled"][1] == [(BANK, 2 * BANK - 1024), (0x80000, 0x80800), (0x84000, 0x84400)]
    table, _ = place_launches(groups, ready, moves)
    check_kept(groups, ready, table, moves)
    (at, source) = table[calls[1], 1]
    assert 3 * BANK <= at - WINDOW.base < 4 * BANK and source == launch_link.KEPT
    launch = link_launch(calls, ready, design, table)
    assert launch.record["lowered"] == [True, False, True, False, False]
    assert run_launches([launch], X, Y) == RIGHT
    members = [(name, *(lambda image: (image.code, image.abi))(launch_link.lowered(images[name][0], design) if low else images[name][0]))
               for name, low in zip(launch.record["images"], launch.record["lowered"], strict=True)]
    assert join_images(members, launch.record["addresses"], design) == launch.code


@pytest.mark.parametrize("fault", ["tile", "frame", *range(5)])
def test_the_run_finds_a_loop_that_left_bank_3_wrongly(design, fault):
    """The tile waits in bank 1, the loop lands on its own bytes in bank 2, or one of its five LUIs still leads to bank 3. The
    second of them is for the DMA. The check that names the bytes of each image is not asked."""
    calls, images, groups, ready, moves = low_plan(design, WAITS, ["%r", "%s", "%c"])
    table, _ = place_launches(groups, ready, moves)
    old, new = ([word for word, in struct.iter_unpack("<I", plan["spilled"][0].code)] for plan in (images, ready))
    moved = [i for i, pair in enumerate(zip(old, new)) if len({*pair}) > 1]
    assert len(moved) == 5
    if fault == "tile":
        table |= dict.fromkeys([(calls[1], 1), (calls[4], 1)], (WINDOW.base + BANK, launch_link.KEPT))
    for i in moved if fault == "frame" else [moved[fault]] if fault in range(5) else []:
        new[i] = new[i] + (BANK // 4) if fault == "frame" else old[i]
    wrong = replace(ready["spilled"][0], code=struct.pack(f"<{len(new)}I", *new))
    row = launch_link._can_move("spilled", wrong, design)
    assert (row[1] == moves["spilled"][1]) == (fault == "tile")
    planted = ready | {"spilled": (wrong, None)}
    assert run_launches([link_launch(calls, planted, design, table)], X, Y) != RIGHT
    if fault in ("tile", 0):  # The other LUIs lead to other bytes of bank 3.
        with pytest.raises(ValueError, match="image spilled runs over a tile that waits in VMEM"):
            check_kept(groups, planted, table, moves | {"spilled": row})


def slow(*words):
    return [word for row in words for word in (row, *[NOP] * 40)]


def loaded(address, *tiles):
    return slow(*constant(10, address), *(("VLOAD", dict(destination=0, rs1=10, immediate=tile & 0xFFF)) for tile in tiles))


# A word store takes the constant of bank 3 as its data.
DATA = [*constant(15, 0x30000), *constant(16, 0x80000), *slow(("SW", dict(rs1=16, rs2=15, immediate_low=0, immediate_high=0)))]


def test_the_link_refuses_a_loop_that_moved_with_its_data(design):
    """Planted, since the plan leaves this loop in bank 3."""
    calls, images, groups, ready, moves = low_plan(design, WAITS, ["%r", "%s", "%c"])
    table, _ = place_launches(groups, ready, moves)
    words = [("LUI", dict(row, upper_immediate=0x10)) if name == "LUI" and row["upper_immediate"] == 0x30 else (name, row)
             for name, row in decoded(design, spilled(design, DATA).code)]
    code = struct.pack(f"<{len(words)}I", *(isa.encode(design.isa["instructions"], *word) for word in words))
    planted = ready | {"spilled": (replace(ready["spilled"][0], code=code), None)}
    with pytest.raises(ValueError, match="SW reads a VMEM address"):
        link_launch(calls, planted, design, table)


@pytest.mark.parametrize("rows, returns, late", [
    # No tile waits, so bank 1 would save nothing.
    (["%a = spilled(%x)", "%b = busy(%a)"], ["%a", "%b"], []),
    # One LUI leads to bank 3 and to the last tile of bank 2, or an ADDI leads from bank 4 back to bank 3.
    (WAITS, ["%r", "%s", "%c"], loaded(0x30000, 0, -8)), (WAITS, ["%r", "%s", "%c"], loaded(0x3FF00, -8)),
    # The loop uses the same bytes after the move, but this LUI states bytes of bank 0, or a tile of bank 2.
    (WAITS, ["%r", "%s", "%c"], [*fills(0, 224, 14), *slow(*constant(10, 0x30000), ("LW", dict(rd=15, rs1=10, immediate=4)))]),
    (WAITS, ["%r", "%s", "%c"], [*fills(0, 255, 14), *loaded(0x2F700, 56), *loaded(0x30000, -16)]),
    # A constant of bank 3, or one that the loop has for bank 1 already, is data.
    (WAITS, ["%r", "%s", "%c"], DATA),
    (WAITS, ["%r", "%s", "%c"], [*constant(15, 0x1F000), *constant(16, 0x80000), DATA[-41]]),
    # The loop already uses bank 1, or goes on into bank 4.
    (WAITS, ["%r", "%s", "%c"], loaded(0x10000, 0)), (WAITS, ["%r", "%s", "%c"], loaded(0x40000, 0))])
def test_a_loop_stays_in_bank_3_if_it_saves_nothing_or_cannot_move_whole(design, rows, returns, late):
    calls, images, groups, ready, moves = low_plan(design, rows, returns, late)
    assert ready == images and "lowered" not in "".join(map(str, (image.abi for image, _ in ready.values())))
    launches = [link_launch(group, ready, design, place_launches(groups, ready, moves)[0]) for group in groups]
    assert not any("lowered" in launch.record for launch in launches)


@pytest.mark.parametrize("words", [2046, 2047])
def test_a_branch_at_its_limit_leaves_no_room_for_an_addi(design, words):
    """A loop needs two results of image two in one slot, where a branch passes the LUI of the result. It reaches 2,047 words
    forward."""
    image = program(design, 2, first=[("BNE", dict(branch(words)[1], rs2=0)), NOP], late=[NOP] * 2048)
    (calls,), images = launches_of(
        ["%r = two(%x, %y)", "%a = two(%x, %y)", "%b = two(%y, %x)", "%c, %d = loop(%a, %b)"], ["%r", "%c", "%d"],
        two=image, loop=looped(design, apart=SIZE))
    groups, ready = plan_launches(calls, images, 1 << 17, design, moves := {})
    assert ready["loop"] == images["loop"] and (ready["two"] == images["two"]) == (words == 2047)
    table, _ = place_launches(groups, ready, moves)
    check_kept(groups, ready, table, moves)
    # Without the ADDI the loop finds its two tiles in DRAM, and the launches link all the same.
    assert [bool(link_launch(group, ready, design, table).kept) for group in groups] == ([True] if words == 2046 else [False, False])


def test_a_tile_whose_addi_has_no_place_does_not_hide_a_loop_that_gains(design):
    """The last 2,048 bytes of bank 3 are free for the tile, and a branch of the image that makes it leaves no room for the ADDI."""
    (calls,), images = launches_of(
        ["%r = early(%x)", "%a = wide(%x, %y)", "%b = spilled(%y)", "%s = busy(%b)",
         "%c = two(%a, %s)"], ['%r', '%b', '%s', '%c'],
        early=program(design, 1), two=program(design, 2), spilled=program(design, 1, late=fills(3, 254, 14)),
         wide=program(design, 2, first=[('BNE', dict(branch(2047)[1], rs2=0)), NOP], late=[NOP] * 2048),
         busy=program(design, 1, late=[*fills(0, 768, 14), *fills(4, 512, 14)]))
    _, ready = plan_launches(calls, images, 1 << 17, design, {})
    assert [name for name in images if ready[name] != images[name]] == ["spilled"]


def test_loops_stay_in_bank_3_if_other_tiles_leave_vmem_for_it(design):
    """While image first runs, only bank 1 has room for %a, and while image second runs, only bank 3 has room for %b."""
    (calls,), images = launches_of(
        ["%a = one(%x)", "%m = spilled(%y)", "%c = first(%m, %a)", "%b = one(%y)",
         "%n = spilled(%x)", "%d = second(%n, %b)"], ['%m', '%c', '%n', '%d'],
        one=program(design, 1), spilled=spilled(design),
         first=program(design, 2, late=[*fills(0, 256, 14), *fills(2, 1024, 14)]),
         second=program(design, 2, late=[*fills(0, 768, 14), *fills(4, 512, 14)]))
    _, ready = plan_launches(calls, images, 1 << 17, design, {})
    assert ready == images


def test_a_loop_that_moves_can_join_two_launches(design):
    """The last loop has %b in another range than the first one. If %b and %t stay in VMEM, the first launch has no result in
    DRAM, and so they do only if the last loop joins it."""
    (calls,), images = launches_of(
        ["%a, %b = loop(%x, %y)", "%c = one(%a)", "%s = spilled(%c)", "%t = busy(%s)",
         "%d, %e = loop(%b, %t)"], ['%d', '%e'],
        one=program(design, 1), spilled=program(design, 1, late=fills(3, 254, 14)), loop=looped(design),
         busy=program(design, 1, late=[*fills(0, 768, 14), *fills(4, 512, 14)]))
    assert fill_launches(calls, images, 1 << 17, design, {}) == [calls[:4], calls[4:]]
    groups, ready = plan_launches(calls, images, 1 << 17, design, moves := {})
    assert groups == [calls] and [name for name in images if "lowered" in ready[name][0].abi] == ["spilled"]
    table, _ = place_launches(groups, ready, moves)
    check_kept(groups, ready, table, moves)


@pytest.mark.parametrize("room, launches", [(16, [9, 4]), (24, [13])])
def test_a_loop_that_moves_keeps_two_launches_if_one_does_not_fit(design, room, launches):
    """The program returns ten tiles. Two launches can reuse places in DRAM, but one needs a place for each tile."""
    p, q = ([f"%{name}{i}" for i in range(4)] for name in "pq")
    (calls,), images = launches_of(
        ["%a, %b = loop(%x, %y)", *(f"{name} = one(%x)" for name in p), "%c = one(%a)",
         "%s = spilled(%c)", "%t = busy(%s)", "%d, %e = loop(%b, %t)",
         *(f"{name} = one(%y)" for name in q)], ['%d', '%e', *p, *q],
        one=program(design, 1), spilled=program(design, 1, late=fills(3, 254, 14)), loop=looped(design),
         busy=program(design, 1, late=[*fills(0, 768, 14), *fills(4, 512, 14)]))
    end = BASE + room * SIZE
    groups, ready = plan_launches(calls, images, 1 << 17, design, moves := {}, end=end)
    assert [len(group) for group in groups] == launches
    assert "lowered" in ready["spilled"][0].abi
    table, _ = place_launches(groups, ready, moves, end=end)
    check_kept(groups, ready, table, moves)


@pytest.mark.parametrize("reader, words", [
    # It is an offset in DRAM, a number to shift, or the end of a loop.
    ("ADD", [*constant(7, BASE), ("ADD", dict(rd=7, rs1=7, rs2=8)), LOAD_OWN, ("DMA_WAIT_ANY", dict(channel=2))]),
    ("SLLI", [("SLLI", dict(rd=7, rs1=8, shift=1))]),
    ("BNE", [("BNE", dict(branch(2)[1], rs1=8, rs2=8)), NOP]),
])
def test_a_lui_that_is_no_address_in_vmem_does_not_move(design, reader, words):
    image = program(design, 1, late=[("LUI", dict(rd=8, upper_immediate=0x30)), *words])
    with pytest.raises(ValueError, match=f"{reader} reads a VMEM address"):
        launch_link.lowered(image, design)


@pytest.mark.parametrize("capacity", [610, 1 << 17])
def test_a_loop_that_moves_for_no_tile_gets_its_addis_and_links(design, capacity):
    """Image producer leaves bank 3 with image spilled, though no tile needs its place, and a later loop has its result in a range."""
    rows = [*WAITS, "%h = host(%x)", "%p = producer(%y, %x)", "%v, %w = loop(%x, %p)", "%z = tail(%x)"]
    (calls,), images = launches_of(
        rows, ['%r', '%s', '%c', '%p', '%v', '%w', '%z'],
        hosts=dict(host=(1, 1)), one=program(design, 1), two=program(design, 2), early=program(design, 1),
         loop=looped(design), spilled=program(design, 1, late=fills(3, 255, 14)),
         tail=program(design, 1, late=[NOP] * 94),
         busy=program(design, 1, late=[*fills(0, 768, 14), *fills(4, 512, 14)]),
         producer=program(design, 2, late=[*fills(3, 2, 14), *[NOP] * 50]))
    groups, ready = plan_launches(calls, images, capacity, design, moves := {})
    assert {name for name in ready if "lowered" in ready[name][0].abi} == {"spilled", "producer"}
    table, _ = place_launches(groups, ready, moves)
    check_kept(groups, ready, table, moves)
    check_stored(groups, ready, table)
    for group in groups:
        if symbol(group[0]) in images:
            link_launch(group, ready, design, table)


def test_launches_stay_apart_if_no_loop_moves(design, monkeypatch):
    """Without the rule of the last store in DRAM they would join, also beside a loop that could leave bank 3. The range of the
    first loop could join them too, so none comes first here."""
    monkeypatch.setattr(launch_link, "_own_ranges", lambda rows: {})
    (calls,), images = launches_of(
        ["%a = one(%x)", "%b = one(%y)", "%c, %d = loop(%a, %b)", "%r = spilled(%x)"], ['%c', '%d', '%r'],
        one=program(design, 1), loop=looped(design, apart=SIZE), spilled=spilled(design))
    plain = fill_launches(calls, images, 1 << 17, design, {})
    assert (plain, images) == plan_launches(calls, images, 1 << 17, design, {})


def test_a_tile_that_stays_in_vmem_ends_no_launch(design, monkeypatch):
    """The loop reads two tiles as one range, which two images stored each in a slot of its own."""
    (calls,), images = launches_of(["%r = one(%y)", "%a = one(%x)", "%b = one(%y)", "%c, %d = loop(%a, %b)"], ["%r", "%c", "%d"],
                                   one=program(design, 1), loop=looped(design, apart=SIZE))
    moves = {}
    groups = launch_groups(calls, images, 1 << 17, design, moves)
    assert groups == [calls[:3], calls[3:]]
    assert fill_launches(calls, images, 1 << 17, design, moves) == [calls]
    # Planted, the joined launch keeps no tile, so it would not come out again.
    monkeypatch.setattr(launch_link, "kept_tiles", lambda groups, *rest: kept_tiles(groups, *rest) if len(groups) > 1 else {})
    assert fill_launches(calls, images, 1 << 17, design, moves) == [calls[:3], calls[3:]]
    monkeypatch.undo()
    table, _ = place_launches([calls], images, moves)
    check_kept([calls], images, table, moves)
    launch = link_launch(calls, images, design, table)
    first, second = (table[call, 1] for call in calls[1:3])
    assert second == (first[0] + SIZE, launch_link.KEPT) and len(launch.kept) == 2


@pytest.mark.parametrize("launches, layout, reached, kept", [
    # %c would lie on %a and %d on %b, while the first two still wait for their readers.
    (["%a, %b = loop(%x, %y)", "%c, %d = loop(%x, %y)", "", "%e, %f = loop(%c, %b)", "%s = two(%a, %d)"], None, False, False),
    (["%a, %b = loop(%x, %y)", "%c, %d = loop(%x, %y)", "", "%e, %f = loop(%c, %d)", "%s = two(%a, %b)"], None, False, True),
    # %b stands 2,048 bytes behind %a, where its reader needs an ADDI.
    (["%a, %b = loop(%x, %y)", "", "%s = one(%b)"], None, False, False),
    (["%a, %b = loop(%x, %y)", "", "%s = one(%b)"], None, True, True),
    # The last image reads its tile in another layout than the first one stores.
    (["%a = one(%y)", "", "%s = last(%a)"], "rows", False, False),
    (["%a = one(%y)", "", "%s = last(%a)"], None, False, True)])
def test_tiles_stay_in_vmem_only_where_one_place_fits_all_their_ports(design, launches, layout, reached, kept):
    """An empty row starts the second launch. An image in front of both stores a result, since each launch has one in DRAM."""
    launches = ["%r = one(%z)", *launches]
    (first, second), images = launches_of(
        launches, ["%r", "%s"], arguments="xyz", one=program(design, 1), last=program(design, 1),
        two=program(design, 2), loop=looped(design, apart=SIZE))
    if reached:
        images["one"] = in_place(images["one"][0], {0: 0}, design), None
    if layout:
        images["last"][0].abi["inputs"][0]["layout"] = layout
    moves = {name: launch_link._can_move(name, image, design) for name, (image, _) in images.items()}
    table, _ = place_launches([first, second], images, moves_of(images, design))
    assert {table[call, len(call.arguments) + i][1] == launch_link.KEPT for call in first
            for i, value in enumerate(call.results) if any(use.operation in second for use in value.uses)} == {kept}


def test_two_cuts_of_the_same_rows_keep_both_ports(design):
    """The second result stays in VMEM, so the second cut reserves the last port before the public input."""
    made = program(design, 1)
    made.abi["inputs"][0]["layout"] = "row_major"
    groups, images = launches_of(["%a = one(%x)", "%b = one(%y)", "", "%c = last(%b)"], ["%a", "%c"],
                                 one=in_place(made, {0: 64}, design), last=program(design, 1))
    moves = {name: launch_link._can_move(name, image, design) for name, (image, _) in images.items()}
    table, _ = place_launches(groups, images, moves)
    first, _ = groups
    before = link_launch(first, images, design, table)
    assert before.kept and len(before.inputs) == 2
    at = BASE + 2 * SLOT_BYTES + SIZE
    after = link_launch(first, images, design, table, dict.fromkeys(first[0].parent.args, at))
    assert [(port["address"], port["reserved"]) for _, port in after.inputs] == [
        (at, port["address"]) for _, port in before.inputs]


def test_a_buffer_keeps_the_place_that_the_host_gave_it(design, linked):
    """An address of one LUI gets its second word before the launches are filled, so no place changes how many images fit."""
    calls, images, _ = linked
    for inputs, name in enumerate("ab", 1):
        made = program(design, inputs, first=[("BLT", dict(branch(8)[1], rs2=0)), NOP] if name == "b" else [])
        made.abi["inputs"][0]["layout"] = "row_major"
        images[name] = made, None
    full = sum(len(images[name][0].code) for name in "ab")
    assert launch_groups(calls, images, full, design)[0] == calls[:2]
    ready = {name: (in_place(image, {0: 64}, design), None) for name, (image, _) in images.items()}
    assert [len(ready[name][0].code) - len(images[name][0].code) for name in "ab"] == [4, 4]
    # A branch over the new word still reaches the same one.
    assert launch_link._tool("transfer_calls").distance(struct.unpack_from("<I", ready["b"][0].code)[0]) == 9
    assert launch_groups(calls, ready, full, design)[0] == calls[:1]
    assert launch_groups(calls, ready, full + 8, design)[0] == calls[:2]
    x, place = calls[0].arguments[0], BASE + 0x12340
    launch = link(calls[:2], ready, design, buffers={x: place})
    slot, load, store = [BASE + SLOT_BYTES * i for i in range(3)], "DMA_LOAD_ANY", "DMA_STORE_ANY"
    assert transfers(design, launch.code) == [(load, place), (store, slot[1]), (load, place), (load, slot[1]), (store, slot[2])]
    assert launch.record["reached"] == [[[0, 64]], [[0, 64]]]
    assert [(port["address"], port["reserved"]) for _, port in launch.inputs] == [(place, slot[0])]
    # Without the second word the place is out of reach, and no buffer may lie on a port.
    short = {name: (Image(images[name][0].code, ready[name][0].abi), None) for name in "ab"}
    with pytest.raises(ValueError, match="does not use its slot"):
        link(calls[:2], short, design, buffers={x: place})
    with pytest.raises(ValueError, match="two tensors of a launch overlap"):
        link(calls[:2], ready, design, buffers={x: slot[1] - 1984})
    # The tile between the two images can stay in VMEM, and no row of the buffer may lie on it there either.
    table, _ = place_launches([calls[:2]], ready, moves_of(ready, design))
    tile = table[calls[0], 1]
    assert tile == (WINDOW.base, launch_link.KEPT) and link_launch(calls[:2], ready, design, table, {x: place}).kept
    for wrong in tile[0] - 1984, tile[0] + 1984:
        with pytest.raises(ValueError, match="two tensors of a launch overlap"):
            link_launch(calls[:2], ready, design, table, {x: wrong})
