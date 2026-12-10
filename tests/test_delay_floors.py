"""tools/check_delay_floors.py: producers reach their RTL floor before the first reader."""

import os
from pathlib import Path
import struct
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_delay_floors  # noqa: E402


@pytest.fixture(scope="module")
def design():
    from merlin.contracts import load_design

    path = os.environ.get("MERLIN_OOT_DESIGN")
    assert path, "set MERLIN_OOT_DESIGN to the Atlas design"
    return load_design(Path(path))


def image(design, program):
    from merlin.contracts import isa

    modes = design.isa["instructions"]
    return b"".join(struct.pack("<I", isa.encode(modes, name, operands)) for name, operands in program)


def check(design, program):
    return check_delay_floors.check_image(design, image(design, program))


def push_then_pop(load_delay, push_delay, matmul_delay):
    return [
        ("VLOAD", dict(destination=0, rs1=0, immediate=0)),
        ("VLOAD", dict(destination=1, rs1=0, immediate=8)),
        ("DELAY", dict(cycles=load_delay)),
        ("VMATPUSH_W_MXU1", dict(source=1, weight_slot=0)),
        ("DELAY", dict(cycles=push_delay)),
        ("VMATMUL_MXU1", dict(activation=0, accumulator=0, weight_slot=0)),
        ("DELAY", dict(cycles=matmul_delay)),
        ("VMATPOP_BF16_MXU1", dict(destination=32, accumulator=0)),
        ("ECALL", {}),
    ]


def test_floors_met_pass(design):
    # Each gap is the producer's word, the DELAY word, and the DELAY count: vload 33, push 31, matmul to pop 4.
    assert check(design, push_then_pop(31, 29, 2)) == []


@pytest.mark.parametrize("delays, producer, floor", [
    ((30, 29, 2), "VLOAD", 33),
    ((31, 28, 2), "VMATPUSH_W_MXU1", 31),
    ((31, 29, 1), "VMATMUL_MXU1", 4),
])
def test_one_short_delay_fails(design, delays, producer, floor):
    violations = check(design, push_then_pop(*delays))
    assert [(row["producer"], row["floor"], row["distance"]) for row in violations] == [(producer, floor, floor - 1)]


@pytest.mark.parametrize("delay, violations", [(30, []), (29, [("VMATMUL_ACC_MXU1", 31, 32)])])
def test_pop_after_accumulating_matmul_needs_32(design, delay, violations):
    program = push_then_pop(31, 29, delay)
    program[5] = ("VMATMUL_ACC_MXU1", dict(activation=0, accumulator=0, weight_slot=0))
    assert [(row["producer"], row["distance"], row["floor"]) for row in check(design, program)] == violations


@pytest.mark.parametrize("delay, violations", [(30, []), (29, [("VMATMUL_MXU1", "VMATMUL_ACC_MXU1", 31, 32)])])
def test_matmul_after_matmul_on_one_accumulator_needs_32(design, delay, violations):
    program = [
        ("VMATMUL_MXU1", dict(activation=0, accumulator=1, weight_slot=0)),
        ("DELAY", dict(cycles=delay)),
        ("VMATMUL_ACC_MXU1", dict(activation=2, accumulator=1, weight_slot=1)),
        ("ECALL", {}),
    ]
    found = [(row["producer"], row["reader"], row["distance"], row["floor"]) for row in check(design, program)]
    assert found == violations


def test_accumulating_matmul_reads_a_pushed_accumulator(design):
    program = [
        ("VMATPUSH_ABF16_MXU1", dict(source=2, accumulator=1)),
        ("DELAY", dict(cycles=0)),
        ("VMATMUL_ACC_MXU1", dict(activation=0, accumulator=1, weight_slot=0)),
        ("ECALL", {}),
    ]
    violations = check(design, program)
    assert [(row["producer"], row["reader"], row["distance"]) for row in violations] == [
        ("VMATPUSH_ABF16_MXU1", "VMATMUL_ACC_MXU1", 2)]


def test_vpu_and_vstore_floors(design):
    program = [
        ("VLI_ALL", dict(destination=2, immediate=0x3F80)),
        ("DELAY", dict(cycles=61)),
        ("VEXP", dict(destination=4, source=2)),
        ("DELAY", dict(cycles=62)),
        ("VSTORE", dict(source=4, rs1=0, immediate=0)),
        ("DELAY", dict(cycles=30)),
        ("DMA_STORE_ANY", dict(host_address_register=1, channel=1, local_address_register=0, size_register=2)),
        ("ECALL", {}),
    ]
    assert [(row["producer"], row["distance"], row["floor"]) for row in check(design, program)] == [("VSTORE", 32, 33)]


def test_overwritten_result_has_no_reader(design):
    program = [
        ("VLOAD", dict(destination=0, rs1=0, immediate=0)),
        ("VLI_COL", dict(destination=0, immediate=0)),
        ("DELAY", dict(cycles=40)),
        ("VMOV", dict(destination=2, source=0)),
        ("ECALL", {}),
    ]
    assert check(design, program) == []


def test_control_flow_is_refused(design):
    program = [("BNE", dict(rs1=1, rs2=2, immediate_4_1=2, immediate_10_5=0, immediate_11=0, immediate_12=0)),
               ("ECALL", {})]
    with pytest.raises(ValueError, match="straight-line"):
        check(design, program)


def test_vstore_address_uses_signed_immediates(design):
    # The decoder returns raw 12-bit fields. vstore at x8 + (-8 * 32) and the DMA at x8 + (-256)
    # name the same VMEM word only when both immediates are sign-extended.
    program = [
        ("LUI", dict(rd=8, upper_immediate=16)),
        ("ADDI", dict(rd=9, rs1=8, immediate=0xF00)),
        ("ADDI", dict(rd=2, rs1=0, immediate=1024)),
        ("VSTORE", dict(source=4, rs1=8, immediate=0xFF8)),
        ("DELAY", dict(cycles=20)),
        ("DMA_STORE_ANY", dict(host_address_register=1, channel=1, local_address_register=9, size_register=2)),
        ("ECALL", {}),
    ]
    assert [(row["word"], row["reader_word"], row["distance"]) for row in check(design, program)] == [(3, 5, 22)]


@pytest.mark.parametrize("dma_start, dma_bytes, hit", [
    (0, 4100, True),
    (0, 4096, False),
    (1280, 4, False),
    (1279, 8, True),
    (0, None, True),
])
def test_vstore_reader_is_any_overlapping_dma(design, dma_start, dma_bytes, hit):
    # vstore covers VMEM words [1024, 1280): one MREG of 32 lines of 8 words.
    program = [
        ("ADDI", dict(rd=8, rs1=0, immediate=1024)),
        ("ADDI", dict(rd=9, rs1=0, immediate=dma_start)),
        *([("LUI", dict(rd=2, upper_immediate=dma_bytes >> 12)),
           ("ADDI", dict(rd=2, rs1=2, immediate=dma_bytes & 0xFFF))] if dma_bytes is not None else []),
        ("VSTORE", dict(source=4, rs1=8, immediate=0)),
        ("DELAY", dict(cycles=0)),
        ("DMA_STORE_ANY", dict(host_address_register=1, channel=1, local_address_register=9, size_register=2)),
        ("ECALL", {}),
    ]
    assert [row["producer"] for row in check(design, program)] == (["VSTORE"] if hit else [])


@pytest.mark.parametrize("matmul_delay, refused", [(2, False), (1, True)])
def test_virtual_to_image_refuses_a_late_reader(design, tmp_path, matmul_delay, refused):
    from types import SimpleNamespace

    from atlas_mlir_native.device_image import virtual_to_image

    words = image(design, push_then_pop(31, 29, matmul_delay))
    emit = tmp_path / "emit"
    emit.write_text("#!/bin/sh\nprintf '%s\\n' " + " ".join(f"{word:08x}" for (word,) in struct.iter_unpack("<I", words)))
    emit.chmod(0o755)
    args = (tmp_path, lambda *_: None, emit, design, [], {}, SimpleNamespace(imem_bytes=131072),
            lambda _: {"status": "PASS"}, check_delay_floors.check_image)
    if refused:
        with pytest.raises(ValueError, match="delay floor check failed"):
            virtual_to_image(*args)
        assert not (tmp_path / "program.bin").exists()
    else:
        assert bytes(virtual_to_image(*args)[0]) == words
