from dataclasses import replace
from hashlib import sha256

import pytest

from atlas_mlir_native.host_fill import gain, kept_pages, remaining_dma, service_source
from atlas_mlir_native.launch_link import KEPT, Launch

BASE = 0x90000000
EVENT = [24, BASE, 0, 16384, 1]
PLAN = dict(mailbox=0x17f000, events=[EVENT, [24, BASE, 0, 16384, 514]])
HALVES = [("load", BASE+k, k, 32) for h in (0, 32) for k in range(h, 16384, 64)]
STORE = ("store", BASE-64, 16384, 32)
STREAM = [STORE, *HALVES, STORE, *HALVES, STORE]


def test_default_launch_record_has_no_service():
    launch = Launch(("image",), bytes(8), (dict(inputs=[], outputs=[]),), (), ())
    assert launch.record == dict(images=["image"], addresses=[[]], steps=[[]], short=[],
                                 sha256=sha256(bytes(8)).hexdigest())
    assert replace(launch, fill=PLAN).record == dict(launch.record, host_fill=PLAN)


def test_reserve_across_launches():
    a = KEPT.start + 4096
    ports = [(0, "left", a - 1024, 2048), (1, "other", BASE, 4096), (2, "left", a - 1024, 2048),
             (4, "right", a, 4096)]
    assert kept_pages(ports) == {0: {0, 1}, 1: {0, 1}, 2: {0, 1}, 4: {1}}
    with pytest.raises(ValueError, match="inconsistent"):
        kept_pages([(0, "x", a, 1024), (2, "x", a + 4096, 1024)])


def test_alternate_avoids_local_banks_and_every_page_of_a_held_port():
    from atlas_mlir_native.host_fill import _alternates
    from atlas_mlir_native.host_fill import BANK
    from atlas_mlir_native.launch_link import SLOT_BYTES, VMEM_BYTES

    # Only the last bank is locally idle. A retained page intersects the tail of the first slot.
    bank = VMEM_BYTES - BANK
    local = set(range(bank // SLOT_BYTES))
    busy = local | {bank // SLOT_BYTES + 4}
    slots = _alternates(local, busy, 1024, 16384)
    assert slots[0] == bank + 2 * 16384 + 1024
    assert all(a % 16384 == 1024 and a + 16384 <= VMEM_BYTES for a in slots)
    assert not _alternates(busy, busy, 1024, 16384)
    assert not _alternates(local, busy, 1024, BANK)


def test_cost_rejects_short_copies():
    assert gain(4096) < 0 < gain(16384) < gain(65536)


def test_repeated_source_uses_ordered_generations():
    assert remaining_dma(STREAM, PLAN) == [STORE] * 3
    service = service_source("fill", PLAN)
    assert "box[16+i] = i+1" in service
    assert "(!host->memory.coherent && !host->memory.sync)" in service
    assert service.index("dst[k] = src[k]") < service.index("atlas_host_fence();", service.index("dst[k]")) < service.index("box[16+i] = i+1")


def test_order_matches_each_replaced_site():
    grouped = [("load", BASE+k, k, 32) for start in range(0, 16384, 256)
               for k in (start, start+64, start+128, start+192, start+32, start+96, start+160, start+224)]
    plan = dict(PLAN, events=[EVENT, [48, BASE, 0, 16384, 514]], grouped_sites=[48])
    stream = [STORE, *HALVES, STORE, *grouped, STORE]
    assert remaining_dma(stream, plan) == [STORE] * 3
    swapped = stream.copy()
    swapped[517], swapped[518] = swapped[518], swapped[517]
    for wrong in (swapped, STREAM, [STORE, *grouped, STORE, *HALVES, STORE]):
        with pytest.raises(ValueError, match="ordered DMA"):
            remaining_dma(wrong, plan)


@pytest.mark.parametrize("change", [
    (0, 1), (1, BASE+64), (2, 64), (3, 32768), (4, 513), (4, 1026),
])
def test_bad_descriptor_or_duplicate_consumption(change):
    field, value = change
    event = PLAN["events"][1].copy()
    event[field] = value
    if field == 0:
        # The program-counter check lives in the execution adapter. A DMA position alone cannot identify the site.
        assert remaining_dma(STREAM, dict(events=[EVENT, event])) == [STORE] * 3
    else:
        with pytest.raises(ValueError, match="ordered DMA"):
            remaining_dma(STREAM, dict(events=[EVENT, event]))


@pytest.mark.parametrize("offset", [1, 255, 257, 512, 514, 1025])
def test_reject_a_changed_beat(offset):
    changed = STREAM.copy()
    changed[offset] = STORE
    with pytest.raises(ValueError, match="ordered DMA"):
        remaining_dma(changed, PLAN)


def test_reader_proof_rejects_partial_or_aliased_slots():
    from atlas_mlir_native.host_fill import _readers

    turn = [(7, "request", None), (100, "VLOAD", (0, 1024)), (101, "VLOAD", (1024, 2048))]
    assert _readers(4 * turn, 0, 2048, 4) == {100: 0, 101: 1024}
    assert not _readers(4 * turn, 0, 2048, 3)
    assert not _readers(4 * turn[:-1], 0, 2048, 4)
    assert not _readers(turn + [(102, "VSTORE", (0, 1024))] + 3 * turn, 0, 2048, 4)
    assert not _readers(turn[1:] + 4 * turn, 0, 2048, 4)
    assert not _readers(turn + [(100, "VLOAD", (4096, 5120))] + 3 * turn, 0, 2048, 4)


def test_live_jobs_never_prefill_across_sites():
    events = [EVENT, EVENT, [48, BASE, 0, 16384, 1025]]
    service = service_source("fill", dict(PLAN, events=events, slots=[0x140000, 0, 0x140000]))
    assert service.count("16384u, 1u}") == 1
    assert service.count("16384u, 0u}") == 2
    assert "vs2r.v v8" in service and "bytes == 32" in service
    assert service.index("if (!jobs[i].ahead)") < service.index("atlas_fill_fed(dst, src")
    assert service.index("if (jobs[i].ahead)") < service.index("box[16+i] = i+1;")


def test_reused_address_has_distinct_writer_lifetimes():
    from atlas_mlir_native.host_fill import retained_pages

    at = KEPT.start + 4096
    read = dict(inputs=[dict(bytes=1024)], outputs=[])
    write = dict(inputs=[], outputs=read["inputs"])
    assert retained_pages([(0, write, [at]), (2, read, [at]), (4, write, [at])]) == {
        0: {1}, 1: {1}, 2: {1}, 4: {1}}


def test_serviced_launch_quarantines_late_completion_until_reset(tmp_path):
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    (tmp_path / "service.inc").write_text(service_source("serve", dict(PLAN, events=[EVENT])))
    subprocess.run(["cc", "-O2", "-Wall", "-Werror", "-I", root / "runtime", "-I", tmp_path,
                    root / "tests/host_fill_recovery.c", "-o", tmp_path / "service"], check=True)
    subprocess.run([tmp_path / "service"], check=True, timeout=10)


def test_repeated_input_before_host_fill():
    from atlas_mlir_native.launch_link import moved_transfers

    rows = [dict(op="load", addr=BASE+k, vmem=k, bytes=32) for k in range(0, 2048, 32)]
    public = BASE + 4096
    moved = moved_transfers(rows, [(BASE, 2048, public)], {BASE: (0, True)})
    plan = dict(events=[[24, BASE, 0, 16384, 2]])
    assert remaining_dma(moved + HALVES, plan) == [
        ("load", public, 0, 32), ("load", public+32, 1024, 32)]
    with pytest.raises(ValueError, match="ordered DMA"):
        remaining_dma(moved + [STORE] + HALVES, plan)
    assert len(moved_transfers(rows, [(BASE, 2048, public)], {BASE: (64, True)})) == 64
