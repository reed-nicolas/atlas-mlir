"""Run Merlin's generated driver with Atlas layouts and Penguin-backed MMIO."""
import ctypes
from pathlib import Path

from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, TensorType, bf16, i64
from xdsl.dialects.tensor import CollapseShapeOp, EmptyOp, ExpandShapeOp
from merlin.runtime import assemble_regions, link_regions
from merlin.runtime.abi import Param
from merlin.runtime.static import static_driver

from atlas_mlir_native import dense_alias, layout_device
from atlas_mlir_native.binding import DRAM_BASE
from merlin.compiler.semantic.model import IndexMap
from penguin_application import Application
from test_layout_device import request

ROOT = Path(__file__).resolve().parents[1]


def test_affine_alias_removes_a_real_launch_and_its_transfers(tmp_path):
    before, after = (32, 32, 1), (1, 32, 32)
    base = EmptyOp((), TensorType(bf16, before))
    axes = ArrayAttr([ArrayAttr(IntegerAttr(i, i64) for i in range(3))])
    flat = CollapseShapeOp(operands=[base], result_types=[TensorType(bf16, (1024,))],
                           properties={"reassociation": axes})
    view = ExpandShapeOp(flat, [], axes, list(after), TensorType(bf16, after))
    binding = dict(operand="a", dtype="bfloat16", before=before, after=after)
    matched, covered = dense_alias.match(view, "b", binding, {("a", 0): base.results[0], ("b", 0): view.results[0]})
    assert matched is base.results[0] and covered == (flat,)

    sources = (request("copy", (before,), before),
               request("transpose", (before,), after,
                       mapping=IndexMap(3, ((0, 1, 0), (0, 0, 1), (1, 0, 0)), (0, 0, 0))),
               request("copy", (after,), after))
    commands, types = [], {"x": Param("x", "bf16", before)}
    for index, (source, read, write) in enumerate(zip(sources, ("x", "a", "b"), ("a", "b", "out"), strict=True)):
        compiled = tmp_path / write
        layout_device.compile_source(None, source, target_source=ROOT, destination=compiled, limits=None)
        record, files = layout_device.prepare_c_package(source, compiled, "tile", target_source=ROOT)
        assert record["launches_per_invocation"] == 1
        if index == 0:
            for name, payload in files.items():
                path = tmp_path / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
        else:
            assert files["program.bin"] == (tmp_path / "program.bin").read_bytes()
        types[write] = Param(write, "bf16", source.nodes[-1].type.shape)
        commands.append(dict(key=write, target="device", reads=[read], writes=[write], intrinsic=True))

    regions = assemble_regions(commands, ["out"], inputs=["x"])
    graph = link_regions(regions, ["out"], lambda _: None, inputs=["x"])
    combined = tmp_path / "combined"
    combined.mkdir()
    results = []
    for enabled in (False, True):
        launches = 2 if enabled else 3
        physical, returns, entries = dense_alias.bind_driver(
            graph, ["out"], ["x"], types, [("tile_source_dispatch", None)] * 3, {"b": "a"} if enabled else {})
        assert len(physical.steps) == launches
        assert (physical.steps[-1].inputs == ("a",)) == enabled
        driver = static_driver(physical, inputs=["x"], returns=returns, types=types, entries=entries)
        assert driver.workspace_bytes == 4096
        (combined / "layout_chain_combined.h").write_text('''#include "tile.h"
typedef struct { tile_context region; tile_source_context source; } layout_chain_context;
int layout_chain_bind(layout_chain_context *,atlas_host *,atlas_tile_memory_io,size_t);
int layout_chain_run(layout_chain_context *,const void *const *,void *const *);
''')
        (combined / "layout_chain_combined.c").write_text('''#include "layout_chain_combined.h"
#include "runtime/atlas_host.c"
#include "tile.c"
''' + driver.source + '''
int layout_chain_bind(layout_chain_context *ctx,atlas_host *host,atlas_tile_memory_io io,size_t polls) {
  return tile_bind(&ctx->region,host,io,0,0,polls) || tile_source_bind(&ctx->source,&ctx->region,0,0);
}
int layout_chain_run(layout_chain_context *ctx,const void *const *inputs,void *const *outputs) {
  _Alignas(16) unsigned char workspace[4096];
  return merlin_forward(&ctx->source,inputs,outputs,workspace,sizeof(workspace));
}
''')
        application = Application(tmp_path, "layout_chain", tmp_path / str(enabled), base=DRAM_BASE-64, size=8192)
        for invocation in range(2):
            raw = bytes((i*37 + i//64*11 + invocation*113) % 256 for i in range(2048))
            argument = ctypes.create_string_buffer(raw)
            result = ctypes.create_string_buffer(bytes([0x7a])*2112)
            application.invoke([argument], [result])
            assert result.raw[:2048] == argument.raw[:2048] == raw
            assert result.raw[2048:2112] == bytes([0x7a])*64
            assert application.memory[:64] == bytes([0xa5])*64
            assert application.memory[4160:] == bytes([0xa5])*(8192-4160)
            assert len(application.stats) == launches*(invocation+1)
        assert application.upload_bytes == application.download_bytes == launches*2*2048
        for stats in application.stats:
            assert stats['dram_read_bytes'] == stats['dram_write_bytes'] == 2048
        results.append(sum(row['cycles'] for row in application.stats))
    assert results[1] < results[0]
