import numpy as np
import pytest

from atlas_mlir.deploy_authored import deployment_design
from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
from atlas_mlir.toolchain import bin_dir
from atlas_mlir_native.authored_images import ImageSelection
from atlas_mlir_native.live_gather_device import live_gather_phase
from atlas_mlir_native.reference_eval.gather_rows import live_gather


@pytest.mark.parametrize("target,shape,dtype,storage", (
    ("aten.embedding.default", (64, 2048), "u8", "u1"),
    ("aten.embedding.default", (1024, 1), "i32", "<i4"),
    ("aten.index.Tensor", (256,), "f32", "<u4"),
))
def test_live_gather_reads_i64_and_refuses_invalid_words(tmp_path, target, shape, dtype, storage):
    indices = np.arange(16, dtype="<i8")
    indices[-1] = -shape[0] if target == "aten.index.Tensor" else shape[0] - 1
    plan = live_gather(target, shape, dtype, indices.shape, (*indices.shape, *shape[1:]))
    selection = ImageSelection(deployment_design(None), bin_dir())
    assert selection.allows(live_gather_phase, plan, "proof")
    tiles = selection.publication(selection.design, selection.binaries, onchip=False, target_memory=None)
    _, [image_id], traffic = live_gather_phase(tiles, plan, "gather", parameter="weights")
    address = selection.geometry.input_base + 2 * plan.table_bytes + 65536
    tiles.bind_parameters(address, {"weights": 0})
    index, image, ([index_port, table], (output, status)), _, _ = next(iter(tiles.values()))
    assert index == image_id and table["address"] == address
    table_data = (np.random.default_rng(42).integers(0, 256, plan.table_bytes, dtype=np.uint8)
                  .view(storage).reshape(shape))
    binary = penguin_identity()["binary"]

    def execute(values):
        run = run_program(image, binary=binary, scratch=tmp_path, interlocked=True,
                          dram=[(table["address"], table_data.tobytes()),
                                (index_port["address"], values.tobytes())],
                          dump_dram=[(output["address"], output["bytes"]), (status["address"], 32)])
        assert run.halted and run.halt == "ecall"
        return run

    positive = execute(indices)
    assert positive.dram == [table_data[indices].tobytes(), bytes(32)]
    changed = indices.copy()
    changed.view("u1")[0] ^= 1
    mutated = execute(changed)
    assert mutated.dram == [table_data[changed].tobytes(), bytes(32)]
    assert positive.dram != mutated.dram
    assert sum(row["bytes"] for row in positive.dma) == traffic
    for bad in (shape[0], (1 << 32) | 1, -(1 << 63),
                -shape[0] - 1 if target == "aten.index.Tensor" else -1):
        changed[-1] = bad
        refused = execute(changed)
        assert int.from_bytes(refused.dram[1][:4], "little") == 1
        assert [(row["op"], row["bytes"]) for row in refused.dma] == [("load", indices.nbytes), ("store", 32)]


@pytest.mark.parametrize("table,count", (((64, 2048), 68), ((256, 1), 131080)))
def test_live_gather_refuses_beyond_proved_envelope(table, count):
    with pytest.raises(ValueError, match="envelope"):
        live_gather("aten.embedding.default", table, "i32" if table[1] == 1 else "u8",
                    (count,), (count, table[1]))


@pytest.mark.parametrize("count,probe_count,expected", [(136, 72, [72, 64]), (248, 128, [64, 64, 64, 56])])
def test_unequal_slices_check_all_indices_before_staging(tmp_path, monkeypatch, count, probe_count, expected):
    import ctypes as ct
    from hashlib import sha256
    import subprocess

    from atlas_mlir.exactness.check_model import bind_sources
    from atlas_mlir.toolchain import data_root
    from atlas_mlir_native import limits
    from atlas_mlir_native.authored_application import _tile_source

    root = data_root()
    bind_sources(root, ("model_runtime", "penguin_model", "penguin_runtime"))
    from penguin_runtime import PenguinFunctionalRuntime

    table = np.arange(256, dtype="<i4")
    indices = np.arange(count, dtype="<i8")
    indices.view("u1")[-4] = 1
    output = np.full(indices.shape, -1, dtype="<i4")
    plan = live_gather("aten.index.Tensor", table.shape, "i32", indices.shape, output.shape)
    selection = ImageSelection(deployment_design(None), bin_dir())
    probe = live_gather("aten.index.Tensor", table.shape, "i32", (probe_count,), (probe_count,))
    assert selection.allows(live_gather_phase, probe, "probe")
    limit, = selection.bounds.values()
    monkeypatch.setattr(limits, "DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT", limit)
    selection = ImageSelection(selection.design, selection.binaries)
    tiles = selection.candidates
    source, launches, _ = live_gather_phase(tiles, plan, "gather")
    assert len(launches) == len(expected) and max(tiles.bounds.values()) <= limit
    assert source.count("atlas_host_wait_for_completion(") == len(launches)
    _, images, ports, vpu, residency = zip(*tiles.values(), strict=True)
    assert [inputs[0]["bytes"] // 8 for inputs, _ in ports] == expected
    plans = {
        sha256(image).hexdigest(): dict(
            input_addresses=[port["address"] for port in inputs],
            input_payload_bytes=[port["bytes"] for port in inputs],
            output_addresses=[result["address"]],
            output_bytes=status["address"] + status["bytes"] - result["address"],
        )
        for image, (inputs, (result, status)) in zip(images, ports, strict=True)
    }
    base = selection.geometry.input_base
    last_status = ports[-1][1][1]
    memory_bytes = last_status["address"] + last_status["bytes"] - base

    driver = tmp_path / "gather.c"
    driver.write_text('#include "atlas_host.h"\n#include <string.h>\n'
                      + _tile_source(selection.geometry, images, ports, vpu, residency, tiles)
                      + source + """
int run(atlas_host_read32 read32, atlas_host_write32 write32, atlas_tile_write write,
        atlas_tile_read read, const void *const *inputs, void *const *outputs) {
  atlas_host host;
  atlas_host_map map = {0x20000, 0x40000, 0x20000};
  atlas_host_mmio mmio = {read32, write32, 0};
  atlas_host_memory memory = {1, 0, 0};
  atlas_authored_context ctx = {.host = &host, .io = {write, read, 0}, .polls = 16};
  int status = atlas_host_init(&host, map, mmio, memory);
  return status ? status : gather(&ctx, inputs, outputs);
}
""")
    library = driver.with_suffix(".so")
    subprocess.run(["cc", "-shared", "-fPIC", "-I", root / "runtime", driver,
                    root / "runtime/atlas_host.c", "-o", library], check=True)
    run = ct.CDLL(str(library)).run
    runtime = PenguinFunctionalRuntime(root, None, images, tmp_path / "execution",
                                       memory_base=base, memory_bytes=memory_bytes, image_plans=plans,
                                       dma_memory="dram", trace_payloads=False)
    run.argtypes = [*map(type, runtime.callbacks), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
    inputs = (ct.c_void_p * 2)(indices.ctypes.data, table.ctypes.data)
    outputs = (ct.c_void_p * 1)(output.ctypes.data)
    assert run(*runtime.callbacks, inputs, outputs) == -1
    assert not runtime.transfers and runtime.starts == 0 and not runtime.errors
    assert runtime.dma_record()["transfers"] == 0
    assert np.all(output == -1)
    indices[-1] = -1
    assert run(*runtime.callbacks, inputs, outputs) == 0, runtime.errors
    assert runtime.starts == len(launches) and not runtime.errors
    np.testing.assert_array_equal(output, table[indices])


def test_late_proof_refusal_retries_without_publishing_partial_images(monkeypatch):
    plan = live_gather("aten.index.Tensor", (256,), "i32", (40,), (40,))
    selection = ImageSelection(deployment_design(None), bin_dir())
    prove = selection._prove
    refused = set()

    def gate(key, build):
        first, count = key[-2:]
        if count > 24 or (first, count) == (24, 16):
            refused.add((first, count))
            raise ValueError("refused slice")
        return prove(key, build)

    monkeypatch.setattr(selection, "_prove", gate)
    assert selection.allows(live_gather_phase, plan, "proof")
    assert (24, 16) in refused
    tiles = selection.publication(selection.design, selection.binaries, onchip=False, target_memory=None)
    _, launches, _ = live_gather_phase(tiles, plan, "gather", parameter="weights")
    assert launches == [0, 1, 2]
    assert [key[2:4] for key in tiles] == [(0, 16), (16, 16), (32, 8)]
    monkeypatch.setattr(selection, "_prove", prove)
    for offset in (0, 2048):
        base = selection.geometry.input_base + 4096
        tiles.bind_parameters(base, {"weights": offset})
        for key, (_, _, (inputs, _), _, _) in tiles.items():
            assert inputs[1] == {"address": base + offset, "bytes": plan.table_bytes}
            assert tiles.bounds[key] == selection.bounds[(*key[:-1], base + offset)]
    for invalid in (base + 1, selection.geometry.input_base):
        with pytest.raises(ValueError, match="aligned and outside staging"):
            tiles.bind_parameters(invalid, {"weights": 0})

    def refuse_tail(key, build):
        if sum(key[-2:]) == plan.count:
            raise ValueError("no legal final slice")
        return prove(key, build)

    monkeypatch.setattr(selection, "_prove", refuse_tail)
    assert not selection.allows(live_gather_phase, plan, "proof")


def test_merlin_selects_only_authenticated_live_windows(tmp_path, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace
    import torch
    from m2m.api import _convert_exported_program
    from m2m.ir.text import module_to_text
    from merlin.compiler.placement import automatic
    from atlas_mlir_native.authored_gather import gather_sites
    from atlas_mlir_native.mixed_authored import AuthoredSource

    class Rows(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("table", torch.ones(16, 32))
            self.register_buffer("other", torch.zeros(16, 32))

        def forward(self, indices):
            return torch.embedding(self.table, indices), self.other

    args = (torch.arange(8),)
    saved = torch.export.export(Rows(), args)
    claims = gather_sites(saved.graph, {}, live=True)
    (site, claim), = claims.items()
    imported = _convert_exported_program(saved, args, conv_lowering=None, decompositions=None,
                                         source_results=[(name, 0) for name in (site, "b_table", "b_other", "indices")])
    path = tmp_path / "rows.mlir"
    path.write_text(module_to_text(imported.module))

    def place(allowed=True, arguments=imported.arguments):
        design = SimpleNamespace(name="unit", sha256="a" * 64)
        selection = SimpleNamespace(design=design, allows=lambda *a, **kw: allowed, onchip=False,
                                    optional={}, excluded=set())
        return AuthoredSource(path, arguments=arguments, values=[arg.value.numpy() for arg in arguments],
                              receipt={"atlas": {"calls": [], "live_gathers": claims}}, image_selection=selection)

    placed = place()
    command, = placed.commands
    assert command["target"] == "device" and command["reads"] == ["arg2", "arg0"]
    search = placed.cover_search
    choice, = search["selected"]
    row, = (r for r in search["alternatives"] if r["id"] == choice)
    assert row["inputs"] == ["arg:2", "arg:0"] and len(row["ops"]) == 2
    assert row["signature"]["mapping"] == command["op"] == "live_gather"
    assert placed.intrinsics[command["key"]][0] == command["op"]

    apply_patterns = automatic.apply_patterns

    def swap_inputs(*args, **kwargs):
        indexed, placement = apply_patterns(*args, **kwargs)
        selected, = placement.search["selected"]
        alternative, = (r for r in placement.search["alternatives"] if r["id"] == selected)
        alternative["inputs"].reverse()
        return indexed, placement

    with monkeypatch.context() as patch:
        patch.setattr(automatic, "apply_patterns", swap_inputs)
        with pytest.raises(ValueError, match="selected.*gather.*inputs"):
            place()

    assert not place(False).gathers
    claim["source"] = "b_other"
    assert not place().gathers
    claim["source"] = "b_table"
    table, other, indices = imported.arguments
    with pytest.raises(ValueError, match="gather.*binding"):
        place(arguments=[replace(table, target=other.target, value=other.value), other, indices])
    (tmp_path / "global-opt").mkdir()
    (tmp_path / "global-opt/plan.json").write_text('{"placement":{"automatic":{}}}')
    monkeypatch.setattr("atlas_mlir.toolchain.data_root", lambda: tmp_path)
    baseline = place()
    assert baseline.cover_search["selected"] == search["baseline"]
    assert all(item["target"] == "host" for item in baseline.commands)
