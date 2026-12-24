"""Exercise issue distances using real Atlas encodings."""
import os
from pathlib import Path
import runpy
import struct
import sys

import pytest
from merlin.contracts import isa, load_design
import tools

tools.__path__ = [str(Path(__file__).resolve().parents[1] / "tools")]  # Merlin has a folder of this name too.
from tools import transfer_calls
from tools.atlas_issue_rules_table import OUTPUT, RELEASES, check_releases, read_table, render, verify
from tools.check_delay_floors import check_floors, floors


@pytest.fixture(scope="module")
def design():
    return load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))


def image(design, *commands):
    modes = design.isa["instructions"]
    rows = {row["id"]: row for row in modes}
    code = bytearray()
    for name, fields in commands:
        args = {item["name"]: 0 for item in rows[name]["operands"]}
        code.extend(struct.pack("<I", isa.encode(modes, name, args | fields)))
    return bytes(code)


def pair(design, producer, reader, gap):
    delay = [("DELAY", {"cycles": gap - 2})] if gap > 1 else []
    return image(design, producer, *delay, reader, ("DELAY", {"cycles": 256}), ("ADDI", {}), ("ECALL", {}))


def boundary(design, producer, reader, distance):
    assert not check_floors(design, pair(design, producer, reader, distance))
    if distance > 1:
        early = pair(design, producer, reader, distance - 1)
        assert check_floors(design, early) == [dict(word=0, producer=producer[0], reader=reader[0],
                                                   reader_word=2 if distance > 2 else 1,
                                                   distance=distance - 1, floor=distance)]


TABLE = read_table()
MXU = TABLE["kMxuTiming"]
DMA = ("DMA_STORE_ANY", {"size_register": 1})
MOVE = ("VMOV", {"source": 2, "destination": 4})


def test_the_words_of_a_transfer_call_are_those_of_the_design(design):
    """A call waits in its delay slot until a scalar load right before it has written its register."""
    *_, (_, written) = TABLE["kScalarLsuTiming"]
    commands = {"NOP": ("ADDI", {}), "SLOT": ("DELAY", {"cycles": written}), "LOAD": ("DMA_LOAD_ANY", {}),
                "STORE": ("DMA_STORE_ANY", {}), "_WAIT": ("DMA_WAIT_ANY", {}), "_JAL": ("JAL", {}), "_JALR": ("JALR", {}),
                "_BRANCH": ("BEQ", {}), "_BNE": ("BNE", {})}
    for name, command in commands.items():
        assert image(design, command) == getattr(transfer_calls, name).to_bytes(4, "little"), name
    assert image(design, ("ECALL", {}), ("EBREAK", {})) == struct.pack("<2I", *transfer_calls._HALTS)


def test_new_instruction_needs_an_issue_rule(design, monkeypatch):
    code = image(design, MOVE, ("ECALL", {}))
    move = next(row for row in design.isa["instructions"] if row["id"] == "VMOV")
    monkeypatch.setitem(move, "id", "NEW_VECTOR_OP")
    with pytest.raises(ValueError, match="word 0: no issue floor for NEW_VECTOR_OP"):
        check_floors(design, code)


@pytest.mark.parametrize("name", [
    "LB", "LH", "LW", "LBU", "LHU", "SELD", "VLOAD", "VSTORE", "VTRPOSE_XLU",
    "VFP8PACK", "VFP8UNPACK", "VREDSUM_ROW_BF16", "VREDMIN_ROW_BF16", "VREDMAX_ROW_BF16",
    "VREDSUM_BF16", "VREDMIN_BF16", "VREDMAX_BF16", "VLI_ALL", "VLI_ROW", "VLI_COL", "VLI_ONE",
    "VADD_BF16", "VSUB_BF16", "VMUL_BF16", "VMIN_BF16", "VMAX_BF16", "VMOV", "VRECIP_BF16", "VEXP",
    "VEXP2", "VSQUARE_BF16", "VCUBE_BF16", "VRELU", "VSIN", "VCOS", "VTANH", "VLOG2", "VSQRT",
])
def test_data_dependency(design, name):
    if name == "VSTORE":
        producer, reader = (name, {}), DMA
    elif name == "SELD":
        producer, reader = (name, {"scale_register": 1}), ("VFP8PACK", {"scale_register": 1})
    elif name.startswith("L"):
        producer, reader = (name, {"rd": 1}), ("ADDI", {"rs1": 1})
    else:
        producer, reader = (name, {"destination": 2}), MOVE
    boundary(design, producer, reader, floors(TABLE, design).uses[name])


@pytest.mark.parametrize("unit", [0, 1])
@pytest.mark.parametrize("producer, reader, resource", [
    ("MUL", "POP_BF16", "row"), ("MUL", "PUSH_ABF16", "write"), ("MUL_ACC", "PUSH_AFP8", "write"),
    ("MUL_ACC", "POP_BF16", "read"), ("MUL", "MUL", "different"), ("MUL", "MUL_ACC", "same"),
    ("PUSH_W", "MUL", "weight"), ("PUSH_ABF16", "POP_BF16", "push"), ("PUSH_AFP8", "POP_FP8", "push"),
    ("PUSH_W", "PUSH_W", "stream"), ("PUSH_AFP8", "PUSH_AFP8", "stream"),
    ("PUSH_ABF16", "PUSH_W", "source"), ("PUSH_W", "PUSH_ABF16", "source"),
])
def test_mxu_ports_and_slots(design, unit, producer, reader, resource):
    (row, _), age, _, _, _, (ports, _, stream, read) = MXU[unit]
    push = TABLE["kMxuPushResultAge"]
    distance = dict(row=row, write=row + design.software["configuration"]["tile"] - 1 - push,
                    different=ports[1] + 1, same=max(row, ports[1] + 1), source=ports[1] + 1,
                    read=max(row, read[1] + 1), stream=stream[1] - stream[0] + 1, push=push + 1,
                    weight=TABLE["kMxu1WeightUseAfterPush"] if unit else max(1, push + 1 - age))
    args = {"accumulator": 1} if resource == "different" else {"activation": 2} if resource == "weight" else {}
    if resource == "stream" and producer == "PUSH_AFP8":
        args["accumulator"] = 1
    if reader.startswith("POP"):
        args["destination"] = 4
    boundary(design, (f"VMAT{producer}_MXU{unit}", {}), (f"VMAT{reader}_MXU{unit}", args), distance[resource])


@pytest.mark.parametrize("unit", [0, 1])
def test_mreg(design, unit):
    boundary(design, (f"VMATMUL_MXU{unit}", {}), ("VMOV", {"source": 2}), MXU[unit][2] + 1)
    for form in ("BF16", "FP8"):
        boundary(design, (f"VMATPOP_{form}_MXU{unit}", {"destination": 2}), MOVE, MXU[unit][0][1])


@pytest.mark.parametrize("reader, distance", [("VSTORE", 35), ("VTRPOSE_XLU", 34), ("VMOV", 64), ("VFP8UNPACK", 32)])
@pytest.mark.parametrize("writer", ["VMATPOP_BF16_MXU1", "VADD_BF16", "VREDMIN_BF16", "VFP8PACK", "VFP8UNPACK", "VLI_ALL", "VLI_ONE"])
def test_a_register_is_not_written_while_the_rtl_reports_it_as_read(design, reader, distance, writer):
    """The distances are plain numbers from the RTL lines that RELEASES names, and not from the table."""
    destination = {} if reader == "VSTORE" else {"destination": 8}
    boundary(design, (reader, {"source": 2} | destination), (writer, {"destination": 2}), distance)
    assert not check_floors(design, pair(design, (reader, {"source": 2} | destination), (writer, {"destination": 4}), 1))


@pytest.mark.parametrize("first, distance", [("VLOAD", 35), ("VTRPOSE_XLU", 66), ("VMOV", 66), ("VFP8UNPACK", 67),
                                             ("VREDMIN_BF16", 130), ("VLI_ONE", 33), ("VMATPOP_BF16_MXU1", 33)])
@pytest.mark.parametrize("second", ["VLOAD", "VMATPOP_FP8_MXU0", "VFP8PACK", "VLI_ALL"])
def test_a_register_is_not_written_twice_at_once(design, first, distance, second):
    boundary(design, (first, {"destination": 2}), (second, {"destination": 2}), distance)
    # Two loads share the path to memory, so they cannot be close together in any case.
    other = pair(design, (first, {"destination": 2}), (second, {"destination": 4}), 1)
    assert first == second or not check_floors(design, other)


def test_a_load_may_replace_a_register_that_is_still_read(design):
    boundary(design, ("VTRPOSE_XLU", {"source": 2, "destination": 8}), ("VLOAD", {"destination": 2}), 1)


def test_a_scalar_register_may_be_written_again_at_once(design):
    boundary(design, ("LW", {"rd": 1}), ("ADDI", {"rd": 1}), 1)


def test_every_release_is_the_one_of_the_rtl():
    check_releases(TABLE)
    for name, ages in RELEASES.items():
        for at in range(2, 2 + len(ages)):
            wrong = (*TABLE[name][:at], TABLE[name][at] - 1, *TABLE[name][at + 1:])
            with pytest.raises(SystemExit, match=name):
                verify(TABLE | {name: wrong})
    (first, popped), age, release, *rest = MXU[1]
    for wrong in (((first, popped - 1), age, release, *rest), ((first, popped), age, release - 1, *rest)):
        with pytest.raises(SystemExit, match="kMxuTiming.1."):
            check_releases(TABLE | {"kMxuTiming": (MXU[0], wrong)})


def test_a_refused_image_is_named(monkeypatch, tmp_path):
    source = tmp_path / "atlas_image_3/slice.mlir"
    monkeypatch.syspath_prepend(str(OUTPUT.parents[1] / "tools"))
    monkeypatch.setattr(sys, "argv", ["compile.py", str(source), "--context", str(source), "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit, match=f"Atlas compile error in {source}: "):
        runpy.run_path(str(OUTPUT.parents[1] / "tools/compile.py"), run_name="__main__")


@pytest.mark.parametrize("unit, distance", [(0, 63), (1, 32)])
@pytest.mark.parametrize("product", ["VMATMUL", "VMATMUL_ACC"])
def test_a_weight_slot_is_not_replaced_while_a_product_reads_it(design, product, unit, distance):
    product, push = (f"{product}_MXU{unit}", {}), f"VMATPUSH_W_MXU{unit}"
    boundary(design, product, (push, {}), distance)
    assert not check_floors(design, pair(design, product, (push, {"weight_slot": 1}), 1))


def test_mxu_specific_hazards(design):
    ports, results, _, read = MXU[0][-1]
    boundary(design, ("VMATPUSH_W_MXU0", {}), ("VMATMUL_MXU0", {}), ports[1] + 1)
    pop = ("VMATPOP_BF16_MXU0", {"destination": 4})
    boundary(design, pop, ("VMATPOP_BF16_MXU0", {"destination": 6}), results[1] - results[0] + 1)
    boundary(design, pop, ("VMATMUL_ACC_MXU0", {}), read[1] + 1)
    boundary(design, ("VMATPUSH_AFP8_MXU1", {}), ("VMATMUL_MXU1", {}), TABLE["kMxu1AccumulatorUseAfterPush"])


@pytest.mark.parametrize("name", ["VLOAD", "VSTORE"])
def test_bank_and_disjoint_bank(design, name):
    gap = floors(TABLE, design).banks[name]
    boundary(design, (name, {}), ("LW", {}), gap)
    bank = design.software["configuration"]["vmem_bank_bytes"]
    program = image(design, ("LUI", {"rd": 1, "upper_immediate": bank >> 12}), (name, {}),
                    ("LW", {"rs1": 1}), ("DELAY", {"cycles": gap}), ("ADDI", {}), ("ECALL", {}))
    assert not check_floors(design, program)
    # The offset of a vector access takes it from the start of the second bank to the start of the first.
    for immediate, early in ((0, 0), (2048, 1)):
        program = image(design, ("LUI", {"rd": 1, "upper_immediate": bank // 4 >> 12}), (name, {"rs1": 1, "immediate": immediate}),
                        ("LW", {}), ("DELAY", {"cycles": gap}), ("ADDI", {}), ("ECALL", {}))
        assert len(check_floors(design, program)) == early


@pytest.mark.parametrize("name", ["VLOAD", "VSTORE"])
@pytest.mark.parametrize("dma", ["DMA_LOAD_ANY", "DMA_STORE_ANY"])
def test_a_dma_beside_a_vector_access_waits_only_for_its_own_bytes(design, name, dma):
    """The access has bytes 1024 to 2048. A transfer of 1024 bytes meets it when they share a line, or may share one."""
    for start, early in ((0, 0), (32, 1), (1024, 1), (2016, 1), (2048, 0), (None, 1)):
        address = ("ADDI", {"rd": 2, "immediate": start // 4}) if start is not None else ("LW", {"rd": 2})
        for size in (1, 3):  # Nothing sets register 3, so the size is unknown.
            code = image(design, ("ADDI", {"rd": 1, "immediate": 1024}), address, ("DELAY", {"cycles": 8}),
                         (name, {"immediate": 8}), (dma, {"local_address_register": 2, "size_register": size}),
                         ("DELAY", {"cycles": 256}), ("ADDI", {}), ("ECALL", {}))
            assert len(check_floors(design, code)) == (early if size == 1 else 1)


@pytest.mark.parametrize("dma", ["DMA_LOAD_ANY", "DMA_STORE_ANY"])
def test_a_dma_stays_in_the_vmem(design, dma):
    cfg = design.software["configuration"]
    end = cfg["vmem_banks"] * cfg["vmem_bank_bytes"] // 4
    for start in (end - 256, end - 248):  # One line more leaves the VMEM.
        code = image(design, ("ADDI", {"rd": 1, "immediate": 1024}), ("LUI", {"rd": 2, "upper_immediate": end >> 12}),
                     ("ADDI", {"rd": 2, "rs1": 2, "immediate": start - end & 4095}),
                     (dma, {"local_address_register": 2, "size_register": 1}), ("ADDI", {}), ("ECALL", {}))
        if start + 256 <= end:
            assert not check_floors(design, code)
        else:
            with pytest.raises(ValueError, match=f"word 3: {dma} leaves the VMEM"):
                check_floors(design, code)
    # The size is set before a jump, so the block of the transfer states only where it starts.
    for start in (end - 8, end):
        code = image(design, ("ADDI", {"rd": 1, "immediate": 32}), ("JAL", {"immediate_10_1": 2}), ("ADDI", {}),
                     ("LUI", {"rd": 2, "upper_immediate": end >> 12}), ("ADDI", {"rd": 2, "rs1": 2, "immediate": start - end & 4095}),
                     (dma, {"local_address_register": 2, "size_register": 1}), ("ADDI", {}), ("ECALL", {}))
        if start < end:
            assert not check_floors(design, code)
        else:
            with pytest.raises(ValueError, match=f"word 5: {dma} leaves the VMEM"):
                check_floors(design, code)


def test_a_store_waits_until_a_load_leaves_its_bank(design):
    store = ("VSTORE", {"source": 4, "immediate": 8})
    boundary(design, ("VLOAD", {"destination": 2}), store, 30)
    # Offset 2048 is -2048, so the store goes to the bank before the one that the load reads.
    bank = design.software["configuration"]["vmem_bank_bytes"]
    program = image(design, ("LUI", {"rd": 1, "upper_immediate": bank // 4 >> 12}), ("VLOAD", {"rs1": 1, "destination": 2}),
                    ("VSTORE", {"rs1": 1, "source": 4, "immediate": 2048}), ("DELAY", {"cycles": 256}), ("ADDI", {}), ("ECALL", {}))
    assert not check_floors(design, program)


@pytest.mark.parametrize("name", ["VLOAD", "VSTORE", "VTRPOSE_XLU", "VREDSUM_BF16", "VREDMAX_BF16", "VREDMIN_BF16"])
def test_path(design, name):
    destination = {} if name == "VSTORE" else {"destination": 4}
    boundary(design, (name, destination), (name, {}), floors(TABLE, design).paths[name])


@pytest.mark.parametrize("name", ["VREDSUM_BF16", "VREDMAX_BF16", "VREDMIN_BF16"])
def test_a_reader_behind_a_jump_waits_for_the_result(design, name):
    floor = floors(TABLE, design).uses[name]
    for distance in (floor, floor - 1):
        code = image(design, (name, {"destination": 2}), ("DELAY", {"cycles": distance - 4}),
                     ("JAL", {"immediate_10_1": 4}), ("ADDI", {}), MOVE, ("DELAY", {"cycles": 256}), ("ADDI", {}), ("ECALL", {}))
        assert check_floors(design, code) == ([] if distance == floor else [
            dict(word=0, producer=name, block_end=4, distance=distance, floor=floor)])


def test_dma_after_scalar_store(design):
    boundary(design, ("SW", {}), DMA, TABLE["kScalarLsuTiming"][1] + 1)


def test_halt(design):
    finish = MXU[0][0][0] + design.software["configuration"]["tile"] - 1
    for gap in (finish, finish - 1):
        before = [("VMATMUL_MXU0", {}), ("DELAY", {"cycles": gap - 3})]
        violations = check_floors(design, image(design, *before, ("ADDI", {}), ("ECALL", {})))
        assert violations == ([] if gap == finish else [
            dict(word=0, producer="VMATMUL_MXU0", block_end=3, distance=gap, floor=finish)])
    assert "preceding DELAY" in check_floors(design, image(design, *before, ("ECALL", {})))[0]["reason"]


def test_table_round_trip_and_mutation(design, tmp_path):
    text = render(TABLE, TABLE["digest"], TABLE["revision"])
    assert text == OUTPUT.read_text()
    path = tmp_path / OUTPUT.name
    row = TABLE["kVpuRowMinMaxTiming"][-1]
    first = MXU[0][0][0]
    for step in (1, -1):
        path.write_text(text.replace(f"31, {row}}};", f"31, {row+step}}};")
                        .replace(f"{{{{{first},", f"{{{{{first+step},"))
        for producer, reader, gap in [(("VREDMAX_ROW_BF16", {"destination": 2}), MOVE, row),
                                      (("VMATMUL_MXU0", {}), ("VMATPOP_BF16_MXU0", {}), first)]:
            program = pair(design, producer, reader, min(gap, gap + step))
            assert bool(check_floors(design, program)) == (step < 0)
            assert bool(check_floors(design, program, table=path)) == (step > 0)
    for bad in [text.replace("31, 34};", "34};"), text + "extra\n", text.replace("31, 34};", "31, 34, 1};")]:
        path.write_text(bad)
        with pytest.raises(ValueError):
            read_table(path)


def test_redirect_slot_and_branch_target(design):
    branch = ("BEQ", {"immediate_4_1": 4})
    with pytest.raises(ValueError, match="illegal redirect delay slot"):
        check_floors(design, image(design, branch, ("ECALL", {}), ("ECALL", {})))
    code = image(design, ("VREDMAX_ROW_BF16", {"destination": 2}), branch, ("ADDI", {}), MOVE, ("DELAY", {"cycles": 256}), ("ADDI", {}), ("ECALL", {}))
    failure, = check_floors(design, code)
    assert failure["block_end"] == 3 and failure["floor"] == TABLE["kVpuRowMinMaxTiming"][-1]


@pytest.mark.parametrize("producer, reader, gap", [
    (("VMATMUL_MXU0", {}), ("VMATPOP_BF16_MXU0", {"destination": 2}), MXU[0][0][0]),
    (("VMATMUL_MXU1", {}), ("VMATPUSH_AFP8_MXU1", {"source": 2}),
     MXU[1][0][0] + MXU[1][-1][2][1] - 1 - TABLE["kMxuPushResultAge"]),
    (("VMATMUL_MXU1", {}), ("VMATMUL_MXU1", {"activation": 2, "accumulator": 1}), MXU[1][-1][0][1] + 1),
])
def test_strict_penguin_pair(design, producer, reader, gap):
    from atlas_mlir.exactness.penguin_model import run_program

    run = run_program(pair(design, producer, reader, gap), interlocked=False, max_cycles=4096)
    assert run.halted and run.halt == "ecall" and run.error is None
    with pytest.raises(RuntimeError, match="schedule error: #2 "):
        run_program(pair(design, producer, reader, gap - 1), interlocked=False, max_cycles=4096)
