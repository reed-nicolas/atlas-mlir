import numpy as np
import pytest

from atlas_mlir.deploy_authored import deployment_design
from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
from atlas_mlir.toolchain import bin_dir
from atlas_mlir_native.authored_images import ImageSelection
from atlas_mlir_native.limits import launch_limits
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
    _, [image_id], traffic = live_gather_phase(tiles, plan, "gather")
    index, image, ([table, index_port], (output, status)), _, _ = next(iter(tiles.values()))
    assert index == image_id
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


@pytest.mark.usefixtures("frozen_instruction_cap")
def test_invalid_index_in_last_slice_prevents_staging_and_dma(tmp_path):
    import ctypes as ct
    from hashlib import sha256
    import subprocess

    from atlas_mlir.exactness.check_model import bind_sources
    from atlas_mlir.toolchain import data_root
    from atlas_mlir_native.authored_application import _tile_source

    root = data_root()
    bind_sources(root, ("model_runtime", "penguin_model", "penguin_runtime"))
    from penguin_runtime import PenguinFunctionalRuntime

    table = np.arange(256, dtype="<i4")
    indices = np.zeros(131072, dtype="<i8")
    indices.view("u1")[-4] = 1
    output = np.full(indices.shape, -1, dtype="<i4")
    plan = live_gather("aten.index.Tensor", table.shape, "i32", indices.shape, output.shape)
    selection = ImageSelection(deployment_design(None), bin_dir())
    tiles = selection.candidates
    source, launches, _ = live_gather_phase(tiles, plan, "gather")
    assert len(launches) > 1
    _, images, ports, vpu, residency = zip(*tiles.values(), strict=True)
    assert ports[-1][0][1]["bytes"] == indices.nbytes // len(launches)
    plans = {
        sha256(image).hexdigest(): dict(
            input_addresses=[port["address"] for port in inputs],
            input_payload_bytes=[port["bytes"] for port in inputs],
            output_addresses=[result["address"]],
            output_bytes=status["address"] + status["bytes"] - result["address"],
            **launch_limits(tiles.bounds[key], tiles.dma_bounds[key]),
        )
        for key, image, (inputs, (result, status)) in zip(tiles, images, ports, strict=True)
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
    inputs = (ct.c_void_p * 2)(table.ctypes.data, indices.ctypes.data)
    outputs = (ct.c_void_p * 1)(output.ctypes.data)
    assert run(*runtime.callbacks, inputs, outputs) == -1
    assert not runtime.transfers and runtime.starts == 0 and not runtime.errors
    assert runtime.dma_record()["transfers"] == 0
    assert np.all(output == -1)
