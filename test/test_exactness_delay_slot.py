"""Atlas's architectural delay slot, executed by penguin-perfmodel (the reference that replaced npu_model).

Requires ATLAS_PENGUIN_ROOT (see python/atlas_mlir/exactness/penguin_model.py). penguin-perfmodel exposes no register
dump, so each program stores the registers it checks into VMEM with sw (scalar stores land in VMEM) and the test reads
them back with --dump-vmem. Branch and jump immediates are in npu_model's units (2 per instruction), and links and the
reported PC are instruction indices, as in npu_model.

The LEGACY tests at the end run the same programs on npu_model's PhysicalFunctionalInterpreter as an independent
oracle; they skip when npu_model is not importable.
"""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/atlas_mlir/exactness"))
import penguin_model  # noqa: E402

needs_penguin = pytest.mark.skipif(not os.environ.get("ATLAS_PENGUIN_ROOT"), reason="ATLAS_PENGUIN_ROOT is unset")
ECALL, EBREAK = 0x00000073, 0x00100073
FILL = penguin_model.VMEM_FILL * 0x01010101


def addi(rd, rs1, imm):
    return (imm & 0xFFF) << 20 | rs1 << 15 | rd << 7 | 0x13


def sw(rs2, rs1, imm):
    return (imm >> 5 & 0x7F) << 25 | rs2 << 20 | rs1 << 15 | 2 << 12 | (imm & 0x1F) << 7 | 0x23


def branch(funct3, rs1, rs2, imm):
    return ((imm >> 12 & 1) << 31 | (imm >> 5 & 0x3F) << 25 | rs2 << 20 | rs1 << 15 | funct3 << 12
            | (imm >> 1 & 0xF) << 8 | (imm >> 11 & 1) << 7 | 0x63)


def beq(rs1, rs2, imm):
    return branch(0, rs1, rs2, imm)


def bne(rs1, rs2, imm):
    return branch(1, rs1, rs2, imm)


def jal(rd, imm):
    return (imm >> 20 & 1) << 31 | (imm >> 1 & 0x3FF) << 21 | (imm >> 11 & 1) << 20 | (imm >> 12 & 0xFF) << 12 | rd << 7 | 0x6F


def jalr(rd, rs1, imm):
    return (imm & 0xFFF) << 20 | rs1 << 15 | rd << 7 | 0x67


def run(*words, registers=0):
    """Run words; registers > 0 reads back VMEM words 0..registers-1 that the program stored."""
    run = penguin_model.run_program(b"".join(word.to_bytes(4, "little") for word in words),
                                    dump_vmem=[(0, 4 * registers)] if registers else (), interlocked=True)
    values = [int.from_bytes(run.vmem[0][i:i + 4], "little") for i in range(0, 4 * registers, 4)] if registers else []
    return run, values


@needs_penguin
def test_redirects_execute_one_delay_slot_and_link_to_it():
    stores = [sw(register, 0, 4 * (register - 1)) for register in range(1, 10)]
    result, registers = run(
        beq(0, 0, 6),      # 0: taken, target 3
        addi(1, 0, 7),     # 1: delay slot
        addi(2, 0, 9),     # 2: skipped
        bne(0, 0, 6),      # 3: not taken, so the JAL is legal
        jal(3, 6),         # 4: target 7, link 5
        addi(4, 0, 11),    # 5: delay slot
        addi(5, 0, 13),    # 6: skipped
        addi(6, 0, 11),    # 7: JALR target
        jalr(7, 6, 0),     # 8: target 11, link 9
        addi(8, 0, 17),    # 9: delay slot
        addi(9, 0, 19),    # 10: skipped
        *stores,           # 11..19: x1..x9 to VMEM words 0..8
        ECALL,             # 20
        registers=9)
    assert registers == [7, 0, 5, 11, 0, 11, 9, 17, 0]
    assert (result.stop, result.halt, result.error, result.pc) == ("halt", "ecall", None, 21)


@needs_penguin
@pytest.mark.parametrize("name,halt", [("ecall", ECALL), ("ebreak", EBREAK)])
def test_halt_in_delay_slot_stops_before_the_target(name, halt):
    # Target 2 would set x1 and store it; VMEM word 0 keeps the 0xCD fill, so the target never ran.
    result, registers = run(jal(0, 4), halt, addi(1, 0, 1), sw(1, 0, 0), EBREAK, registers=1)
    assert (result.stop, result.halt, result.error, result.pc) == ("halt", name, None, 2)
    assert registers == [FILL]


@needs_penguin
@pytest.mark.parametrize("name,slot", [("bne x0, x0, 4", bne(0, 0, 4)), ("jal x0, 4", jal(0, 4)),
                                       ("jalr x0, x0, 3", jalr(0, 0, 3))])
def test_control_flow_in_delay_slot_is_illegal(name, slot):
    result, _ = run(jal(0, 4), slot, ECALL, ECALL)
    assert result.stop == "error" and result.halt is None
    assert result.error == f"#1 {name}: control flow in a delay slot"
    assert result.instructions == 1


# LEGACY: npu_model b97b2f5's PhysicalFunctionalInterpreter as an independent oracle for the same programs.
legacy = pytest.mark.skipif(importlib.util.find_spec("npu_model") is None, reason="LEGACY: npu_model is not importable")


def model_isa():
    from npu_model.configs import isa_definition
    return isa_definition


def legacy_run(*instructions, **kwargs):
    from npu_model.functional.program import FunctionalInstruction, FunctionalProgram
    from functional_runtime import PhysicalFunctionalInterpreter

    program = FunctionalProgram([FunctionalInstruction(index, instruction, index + 1, str(instruction))
                                 for index, instruction in enumerate(instructions)])
    return PhysicalFunctionalInterpreter().run(program, **kwargs)


@legacy
def test_legacy_redirects_execute_one_delay_slot_and_link_to_it():
    isa = model_isa()
    result = legacy_run(
        isa.BEQ(rs1=0, rs2=0, imm=6), isa.ADDI(rd=1, rs1=0, imm=7), isa.ADDI(rd=2, rs1=0, imm=9),
        isa.BNE(rs1=0, rs2=0, imm=6), isa.JAL(rd=3, imm=6), isa.ADDI(rd=4, rs1=0, imm=11),
        isa.ADDI(rd=5, rs1=0, imm=13), isa.ADDI(rd=6, rs1=0, imm=11), isa.JALR(rd=7, rs1=6, imm=0),
        isa.ADDI(rd=8, rs1=0, imm=17), isa.ADDI(rd=9, rs1=0, imm=19), isa.ECALL())
    assert [result.state.read_xrf(index) for index in range(1, 10)] == [7, 0, 5, 11, 0, 11, 9, 17, 0]
    assert (result.instructions_executed, result.final_pc, result.halt_reason) == (9, 12, "ecall")


@legacy
@pytest.mark.parametrize("name", ["ECALL", "EBREAK"])
def test_legacy_halt_in_delay_slot_stops_before_the_target(name):
    isa = model_isa()
    halt = getattr(isa, name)()
    result = legacy_run(isa.JAL(rd=0, imm=4), halt, isa.ADDI(rd=1, rs1=0, imm=1), max_instructions=2)
    assert (result.instructions_executed, result.final_pc, result.halt_reason) == (2, 2, halt.mnemonic)
    assert result.state.read_xrf(1) == 0


@legacy
@pytest.mark.parametrize("name,fields", [("BNE", dict(rs1=0, rs2=0, imm=4)), ("JAL", dict(rd=0, imm=4)),
                                         ("JALR", dict(rd=0, rs1=0, imm=3))])
def test_legacy_control_flow_in_delay_slot_is_illegal(name, fields, monkeypatch):
    isa = model_isa()
    slot = getattr(isa, name)(**fields)
    executed = []
    monkeypatch.setattr(slot, "exec", executed.append)
    with pytest.raises(RuntimeError, match=f"illegal control flow '{slot.mnemonic}' in the delay slot at PC 1"):
        legacy_run(isa.JAL(rd=0, imm=4), slot, isa.ECALL(), isa.ECALL())
    assert not executed
