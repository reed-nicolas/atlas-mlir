"""Join images made of a few real instruction words, and refuse the joins that would run wrong."""
from dataclasses import replace
import os
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest
from merlin.compiler.frontend import ir
from merlin.contracts import isa, load_design

from atlas_mlir_native import launch_link
from atlas_mlir_native.launch_link import SLOT_BYTES, join_images, launch_groups, launch_tensors, link_launch, moved_transfers

BASE = 0x90000000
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


def program(design, inputs, *, wait=True, wait_store=True, first=(), early=(), late=(), end=COMPLETION):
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
        if wait and (wait_store or not store):
            words.append(("DMA_WAIT_ANY", dict(channel=index)))
        ports.append(dict(index=0 if store else index, address=address, bytes=2048, dtype="bf16", layout="bf16_column_halves"))
    words += late
    words += [("ADDI", dict(rd=1, rs1=0, immediate=1)), *end]
    code = struct.pack(f"<{len(words)}I", *(isa.encode(modes, name, operands) for name, operands in words))
    abi = dict(geometry=dict(input_base=BASE), inputs=ports[:-1], outputs=ports[-1:])
    return SimpleNamespace(code=code, abi=abi)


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
    launch = link_launch(groups[0], images, design)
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


def test_a_tensor_between_two_images_comes_from_the_store(design, linked):
    calls, images, _ = linked
    launch = link_launch(calls[:2], images, design)
    x, y, z = b"\1" * 2048, b"\2" * 2048, b"\3" * 2048
    runs = [(images["a"][0].abi, [(BASE, x)], [(BASE + 2048, y)], []),
            (images["b"][0].abi, [(BASE, x), (BASE + 2048, y)], [(BASE + 4096, z)], [])]
    slot = [BASE + SLOT_BYTES * i for i in range(4)]
    assert launch_tensors(launch, runs) == ({slot[0]: x, slot[1]: b"\xfd" * 2048, slot[2]: b"\xfc" * 2048},
                                            {slot[1]: y, slot[2]: z}, [])
    # The slot of the host's tensor, one that is stored later, and one that nothing writes.
    for wrong in (slot[0], *slot[2:]):
        ports = launch.ports[1]["inputs"]
        moved = dict(launch.ports[1], inputs=[ports[0], dict(ports[1], address=wrong)])
        with pytest.raises(ValueError, match=f"image b reads {wrong:#x}, which does not hold its input"):
            launch_tensors(replace(launch, ports=(launch.ports[0], moved)), runs)


def test_a_launch_of_one_image_keeps_its_words(design, linked):
    calls, images, _ = linked
    launch = link_launch(calls[3:], images, design)
    assert launch.code == images["a"][0].code and launch.ports[0] == {
        role: images["a"][0].abi[role] for role in ("inputs", "outputs")}


def test_instruction_memory_ends_a_launch(design, linked):
    calls, images, _ = linked
    size = len(images["a"][0].code) + len(images["b"][0].code)
    assert launch_groups(calls, images, size, design)[0] == calls[:2]
    assert launch_groups(calls, images, size - 4, design)[:2] == [calls[:1], calls[1:2]]
    assert launch_groups(calls, images, 0, design) == [[call] for call in calls]


def test_a_transfer_in_flight_at_a_seam_is_refused(design, linked):
    calls, images, _ = linked
    images["a"] = program(design, 1, wait=False), None
    with pytest.raises(ValueError, match="DMA order check failed"):
        link_launch(calls[:2], images, design)


def test_a_transfer_outside_the_ports_is_refused(design, linked):
    calls, images, _ = linked
    images["a"][0].abi["outputs"][0]["address"] += 8192
    with pytest.raises(ValueError, match="leaves the image's ports"):
        link_launch(calls[:2], images, design)


NOP = "ADDI", dict(rd=0, rs1=0, immediate=0)


def branch(words):
    offset = words & 0xFFF
    return "BLT", dict(rs1=0, rs2=9, immediate_4_1=offset & 15, immediate_10_5=offset >> 4 & 63,
                       immediate_11=offset >> 10 & 1, immediate_12=offset >> 11)


@pytest.mark.parametrize("early, late, message", [
    # The branch skips a second LUI, so two different words can set the address of the store.
    ([branch(3), NOP, ("LUI", dict(rd=7, upper_immediate=0x90001))], [], "address is not a constant"),
    # The first DMA took the address of the LUI, and a rounded LUI would change it.
    ([], [("ADDI", dict(rd=7, rs1=7, immediate=8))], "ADDI reads register 7, which holds a DMA address"),
    ([], [("ADDI", dict(rd=5, rs1=7, immediate=0))], "ADDI reads register 7, which holds a DMA address"),
    ([("ADDI", dict(rd=5, rs1=7, immediate=0))], [], "address is not a constant"),
    ([], [branch(2), NOP, ("SW", dict(rs1=0, rs2=7, immediate_low=0, immediate_high=0))], "SW reads register 7"),
    ([("ADDI", dict(rd=7, rs1=7, immediate=0))], [], "does not fit its words"),
    ([], [("EBREAK", {}), NOP], "EBREAK halts before the last word"),
    ([], [("ECALL", {}), NOP], "ECALL halts before the last word"),
    ([], [branch(4), NOP, NOP], "a branch reaches the words that publish completion"),
    ([], [("JALR", dict(rd=0, rs1=5, immediate=0))], "a jump"),
    ([], [("DMA_CONFIG_ANY", dict(channel=0, host_base_register=5))], "a DMA base other than zero"),
])
def test_words_that_a_move_could_break_are_refused(design, linked, early, late, message):
    calls, images, _ = linked
    images["a"] = program(design, 1, early=early, late=late), None
    with pytest.raises(ValueError, match=message):
        link_launch(calls[:2], images, design)


def test_a_port_that_is_not_aligned_is_refused(design, linked):
    calls, images, _ = linked
    images["a"][0].abi["outputs"][0]["address"] += 1024
    with pytest.raises(ValueError, match="port at 0x90000c00 that does not fit a slot"):
        link_launch(calls[:2], images, design)


def test_the_record_rebuilds_the_launch(design, linked):
    calls, images, _ = linked
    launch = link_launch(calls[:2], images, design)
    members = [(name, images[name][0].code, images[name][0].abi) for name in launch.record["images"]]
    assert join_images(members, launch.record["addresses"], design) == launch.code
    assert join_images(members[::-1], launch.record["addresses"][::-1], design) != launch.code


def test_a_word_that_did_not_move_is_found_in_the_joined_program(design, linked, monkeypatch):
    calls, images, _ = linked
    move = launch_link.move_ports
    monkeypatch.setattr(launch_link, "move_ports", lambda words, *rest: (words, move(words, *rest)[1]))
    with pytest.raises(ValueError, match="does not use its slot"):
        link_launch(calls[:2], images, design)


def test_a_layout_change_between_images_ends_the_launch(design, linked):
    calls, images, _ = linked
    images["b"][0].abi["inputs"][1]["layout"] = "row_major"
    assert launch_groups(calls, images, 1 << 17, design) == [[call] for call in calls]


def test_an_image_that_reads_one_tensor_twice_gets_both_ports(design):
    module = ir.parse(GRAPH.replace("@b(%x, %0)", "@b(%0, %0)"))
    calls = list(ir.entry_function(module).body.block.ops)[:-1]
    images = {"a": (program(design, 1), None), "b": (program(design, 2), None)}
    assert [port["address"] for _, port in link_launch(calls[1:2], images, design).inputs] == [BASE, BASE + 2048]
    joined = link_launch(calls[:2], images, design)
    assert [address for _, address in transfers(design, joined.code)][2:4] == [BASE + SLOT_BYTES] * 2


def test_a_reader_at_the_head_of_a_loop_is_refused(design, linked):
    calls, images, _ = linked
    store = "SW", dict(rs1=0, rs2=7, immediate_low=0, immediate_high=0)
    length = len(program(design, 1).code) // 4 - 3
    images["a"] = program(design, 1, first=[store], late=[branch(-1 - length), NOP]), None
    with pytest.raises(ValueError, match="SW reads register 7, which holds a DMA address"):
        link_launch(calls[:2], images, design)


@pytest.mark.parametrize("end, message", [
    ((branch(-3), *COMPLETION), "a branch reaches the words that publish completion"),
    ((("CSRRW", dict(rd=0, rs1=1, csr=0xC11)), ("ECALL", {})), "does not end by publishing its completion"),
])
def test_an_image_must_end_with_its_completion(design, linked, end, message):
    calls, images, _ = linked
    images["a"] = program(design, 1, end=end), None
    with pytest.raises(ValueError, match=message):
        link_launch(calls[:2], images, design)


def test_a_store_in_flight_at_a_seam_is_refused(design, linked):
    """The next image waits for the channel at its end, so the joined words alone pass the check."""
    calls, images, _ = linked
    images["a"] = program(design, 1, wait_store=False), None
    images["b"] = program(design, 2, late=[("DMA_WAIT_ANY", dict(channel=1))]), None
    with pytest.raises(ValueError, match="image a, DMA order check failed"):
        link_launch(calls[:2], images, design)


def test_a_result_that_is_read_too_soon_at_a_seam_is_refused(design, linked):
    calls, images, _ = linked
    images["a"] = program(design, 1, late=[("LW", dict(rd=5, rs1=0, immediate=0))]), None
    images["b"] = program(design, 2, first=[("ADDI", dict(rd=6, rs1=5, immediate=0))]), None
    with pytest.raises(ValueError, match="floor violation in the launch of a, b: "):
        link_launch(calls[:2], images, design)


def test_a_port_over_one_slot_is_refused(design, linked):
    calls, images, _ = linked
    images["a"][0].abi["inputs"][0]["bytes"] = 2 * SLOT_BYTES
    with pytest.raises(ValueError, match="does not fit a slot"):
        link_launch(calls[:2], images, design)


def test_an_image_that_reads_one_tensor_in_two_layouts_runs_alone(design):
    module = ir.parse(GRAPH.replace("@b(%x, %0)", "@b(%0, %0)"))
    calls = list(ir.entry_function(module).body.block.ops)[:-1]
    images = {"a": (program(design, 1), None), "b": (program(design, 2), None)}
    images["b"][0].abi["inputs"][1]["layout"] = "row_major"
    assert launch_groups([calls[1], calls[3]], images, 1 << 17, design) == [[calls[1]], [calls[3]]]


def test_a_transfer_longer_than_its_port_is_refused():
    moves = [(BASE, 2048, BASE + SLOT_BYTES), (BASE + 2048, 2048, BASE)]
    row = dict(op="load", addr=BASE + 1024, vmem=64, bytes=1024)
    assert moved_transfers([row], moves) == [("load", BASE + SLOT_BYTES + 1024, 64, 1024)]
    with pytest.raises(ValueError, match="a DMA of 2048 bytes at 0x90000400 leaves its port"):
        moved_transfers([dict(row, bytes=2048)], moves)


def jump(words, rd=0):
    offset = words & 0xFFFFF
    return "JAL", dict(rd=rd, immediate_10_1=offset & 0x3FF, immediate_11=offset >> 10 & 1,
                       immediate_19_12=offset >> 11 & 0xFF, immediate_20=offset >> 19)


STEP = "ADDI", dict(rd=7, rs1=7, immediate=1024)


@pytest.mark.parametrize("late, reason", [
    ([STEP, branch(-3), NOP], "a DMA address is not a constant"),  # A loop that steps the address of its store.
    ([STEP, jump(-3), NOP], "a DMA address is not a constant"),
    ([jump(2, rd=5), NOP], "a jump to an address in a register, or a call"),
    ([("ECALL", {}), NOP], "ECALL halts before the last word"),
    ([("ADDI", dict(rd=5, rs1=7, immediate=0))], "ADDI reads register 7, which holds a DMA address"),
    ([("DMA_CONFIG_ANY", dict(channel=0, host_base_register=5))], "a DMA base other than zero"),
    ([branch(4), NOP, NOP], "a branch reaches the words that publish completion"),
])
def test_an_image_whose_addresses_cannot_be_followed_runs_alone(design, linked, capsys, late, reason):
    calls, images, _ = linked
    images["b"] = program(design, 2, late=late), None
    calls = [calls[0], calls[1], calls[3], calls[3]]
    groups = launch_groups(calls, images, 1 << 17, design)
    assert groups == [[calls[0]], [calls[1]], calls[2:]]
    line, = capsys.readouterr().out.splitlines()
    assert line.startswith("image b runs alone, word ") and line.endswith(reason)
    alone = link_launch(groups[1], images, design)
    assert alone.code == images["b"][0].code and [port["address"] for _, port in alone.inputs] == [BASE, BASE + 2048]
    with pytest.raises(ValueError, match="image b, word"):
        link_launch(calls[:2], images, design)


def test_a_jump_forward_joins(design, linked):
    calls, images, _ = linked
    images["a"] = program(design, 1, late=[jump(2), NOP]), None
    assert launch_groups(calls, images, 1 << 17, design)[0] == calls[:2]
    assert transfers(design, link_launch(calls[:2], images, design).code)[1] == ("DMA_STORE_ANY", BASE + SLOT_BYTES)


def test_a_store_that_a_jump_back_reaches_moves(design, linked):
    calls, images, _ = linked
    store = [("LUI", dict(rd=7, upper_immediate=0x90001)), ("ADDI", dict(rd=7, rs1=7, immediate=0x800)),
             ("DMA_STORE_ANY", dict(channel=1, host_address_register=7, local_address_register=4, size_register=9)),
             ("DMA_WAIT_ANY", dict(channel=1))]
    # The first jump goes to the last one, which goes back to the store, and the second jump leaves.
    images["a"] = program(design, 1, late=[jump(8), NOP, *store, jump(4), NOP, jump(-6), NOP]), None
    assert launch_groups(calls, images, 1 << 17, design)[0] == calls[:2]
    code = link_launch(calls[:2], images, design).code
    assert transfers(design, code)[1:3] == [("DMA_STORE_ANY", BASE + SLOT_BYTES)] * 2


@pytest.mark.parametrize("words", [3, 1024 + 3, 2048 + 3])
def test_a_jump_over_an_address_is_refused(design, linked, words):
    calls, images, _ = linked
    skipped = [*[NOP] * (words - 2), ("LUI", dict(rd=7, upper_immediate=0x90001))]
    images["a"] = program(design, 1, early=[jump(words), *skipped]), None
    with pytest.raises(ValueError, match="address is not a constant"):
        link_launch(calls[:2], images, design)
