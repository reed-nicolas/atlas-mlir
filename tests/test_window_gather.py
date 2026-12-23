"""Atlas packs an image once and gathers the windows of a convolution from its codes."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from atlas_mlir.toolchain import bin_dir
from atlas_mlir.torchao import activate
from atlas_mlir_native import export_capture, virtual_gather
from atlas_mlir_native.virtual_gather import Window
from atlas_mlir_native.window_moves import pack_before_windows
from merlin.common.placed_ir import REGION
from merlin.compiler.frontend import ir
from merlin.compiler.interface.unary import emit
from merlin.contracts import load_design
from xdsl.rewriter import Rewriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import compile as native  # noqa: E402

BASE, SCALE = 0x90000000, 121


def gather(directory, window):
    """Compile the image of one window shape and return its words and ports."""
    virtual, abi = virtual_gather.program("forward", BASE, window, SCALE)
    (directory / "virtual.mlir").write_text(virtual)
    subprocess.run([bin_dir(ROOT) / "atlas-opt", "virtual.mlir", "--atlas-compile=mxu-pack-relayout=false", "-o",
                    "machine.mlir"], cwd=directory, check=True)
    return subprocess.check_output([bin_dir(ROOT) / "atlas-emit", "--raw-le32", "machine.mlir"], cwd=directory), abi


@pytest.mark.parametrize("window", [
    Window(3, (11, 14), (2, 3), (2, 3), (0, 2), (2, 1)),  # every number of one axis differs from the other's
    Window(40, (6, 7), (3, 3), (1, 1), (0, 0), (1, 1)),   # 360 codes in a window, 12 tiles in a band
    Window(1, (40, 40), (5, 5), (2, 2), (0, 0), (1, 1)),  # an image of two tiles, and a last band that is not full
])
def test_every_code_reaches_its_place(tmp_path, window):
    image, abi = gather(tmp_path, window)
    assert window.fits() and len(image) // 4 <= window.words
    native.check_gather(image, abi, window, SCALE)


def test_a_shifted_window_is_refused(tmp_path):
    # Both shapes have 48 windows of 27 codes. They differ in the side that the zeros stand on.
    window, other = (Window(3, (8, 8), (3, 3), (1, 1), pad, (1, 1)) for pad in ((1, 0), (0, 1)))
    image, abi = gather(tmp_path, window)
    native.check_gather(image, abi, window, SCALE)
    with pytest.raises(ValueError, match="2 tiles of the gather image differ from the windows of its body"):
        native.check_gather(image, abi, other, SCALE)


class _Conv(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 8, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


class _Shared(torch.nn.Module):
    """Two convolutions that read one image, and one that reads two images side by side."""

    def __init__(self):
        super().__init__()
        self.near, self.far = (torch.nn.Conv2d(2, 8, size, padding=size // 2) for size in (3, 5))
        self.both = torch.nn.Conv2d(4, 8, 3, padding=1)

    def forward(self, x, y):
        return self.near(x) + self.far(x) + self.both(torch.cat((x, y), 1))


class _Residual(torch.nn.Module):
    """A convolution whose image an addition also reads, in the same tiles, without packing them."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 4, 3, padding=1)

    def forward(self, x):
        return self.conv(x) + x


def _deploy(path, build, shapes):
    """Deploy a model, and also return its imported program before the PACKs trade places with the windows."""
    activate()
    from atlas_mlir.deploy import deploy
    from scripts.tile_flow import hw_fixtures
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    programs = []

    def trade(module):
        programs.append(ir.print_generic(module))
        return pack_before_windows(module)

    with torch.random.fork_rng(devices=[]), pytest.MonkeyPatch.context() as patch:
        torch.manual_seed(17)
        cases = [tuple(torch.randn(shape, dtype=torch.bfloat16) for shape in shapes) for _ in range(2)]
        assert export_module(lambda: build().bfloat16(), cases, cases, algo="atlas_v1_awq_tile_static",
                             out_dir=path / "source")["ok"]
        make_bundle_manifest(path / "source")
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        hw_fixtures.main(["--bundle", str(path / "source"), "--out", str(path / "source/hw"), "--units", "mxu1",
                          "--threads", "1", "--no-compile"])
        patch.setattr(export_capture, "pack_before_windows", trade)
        return deploy(path / "source", out=path / "deployment"), programs[0]


@pytest.fixture(scope="module")
def deployed(tmp_path_factory):
    return _deploy(tmp_path_factory.mktemp("conv"), _Conv, [(1, 3, 16, 16)])


def packs(module):
    return [op for op in ir.entry_function(module).body.block.ops
            if any(str(getattr(value.type, "element_type", "")) == "f8E4M3FN" for value in op.results)
            and ir.op_name(op) == "linalg.generic" and "bf16" in str(op.operands[0].type)]


def test_a_fixed_pack_trades_places_with_the_windows(deployed):
    module = ir.parse(deployed[1])
    assert len(packs(module)) == 8  # 256 windows of 27 elements
    assert pack_before_windows(module) == 7 and len(packs(module)) == 1  # 768 elements of the image
    assert pack_before_windows(module) == 0
    marks = [op.attributes[REGION].data for op in ir.entry_function(module).walk() if REGION in op.attributes]
    assert sorted(k for row in marks if "outputs" in row for k in row["outputs"].get_values()) == list(range(8))


def test_packs_with_two_exponents_stay_behind_the_windows(deployed):
    module = ir.parse(deployed[1])
    last = packs(module)[-1]
    room, other = emit(last.inputs[0], "scaled_e4m3_rne", scale_code=99)
    Rewriter.replace_op(last, [room, other])
    text = ir.print_generic(module)
    assert len(packs(module)) == 8 and pack_before_windows(module) == 0 and ir.print_generic(module) == text


def test_a_small_convolution_deploys_in_one_launch_with_its_windows_on_atlas(deployed):
    for root in (deployed[0], deployed[0] / "fixtures/1"):
        record = json.loads((root / "kit/qualification/check.json").read_text())
        placed = record["placed"]
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
        assert record["positive"]["launch_count"] == 1 and not placed["host_ops"]
        assert {"im2col", "permute"} <= {op["site"] for op in placed["moves_on_atlas"]}
        image, = json.loads((root / "kit/application/image-graph.json").read_text())["images"]
        # The tiles of the windows stay in VMEM. The image goes in, and only the products come out.
        abi = json.loads((root / "compiled" / image["symbol"] / "compiled/abi.json").read_text())
        assert {row["dtype"] for row in abi["outputs"]} == {"bf16"}


def planned(deployed, **limits):
    from atlas_mlir import image_graph

    design = load_design(os.environ["MERLIN_OOT_DESIGN"])
    text = image_graph.rewrite((deployed[0] / "lowered/forward/interface.mlir").read_text(),
                               image_graph.order_by_dependency, image_graph.sink_allocations)
    program = image_graph.PlacedProgram(text, design)
    capacity = image_graph.image_capacity(design, False) | limits
    return program, image_graph.plan_images(program, capacity), capacity


def test_a_gather_joins_its_products_where_the_tiles_fit_vmem(deployed):
    from atlas_mlir import image_graph

    program, (joined,), capacity = planned(deployed)
    end = next(n for n, i in enumerate(joined, 1) if program.dispatches[i].is_move)
    apart = [joined[:end], joined[end:]]
    assert 1 < end < len(joined)
    assert list(planned(deployed, loop_spill_bytes=virtual_gather.SLOT_WINDOW)[1]) == apart
    assert list(image_graph._recut(program, {joined: "image"}, {"image"}, capacity)) == apart


def test_a_joint_image_with_other_windows_is_refused(deployed):
    folder, = (path.parent for path in (deployed[0] / "compiled").glob("*/slice.mlir"))
    tiles, _ = native.lower_placed_tiles((folder / "slice.mlir").read_text(), [])
    image, abi = (folder / "compiled/program.bin").read_bytes(), json.loads((folder / "compiled/abi.json").read_text())
    window = Window(3, (16, 16), (3, 3), (1, 1), (1, 1), (1, 1))
    native.check_loop(tiles, image, abi, window)
    wide = Window(3, (16, 16), (3, 3), (1, 1), (2, 2), (2, 2))  # as many windows of as many codes
    assert wide.tiles == window.tiles
    with pytest.raises(ValueError, match="differs from a replay"):
        native.check_loop(tiles, image, abi, wide)


def test_windows_of_a_shared_or_a_joined_image_stay_on_the_host(tmp_path):
    root, program = _deploy(tmp_path, _Shared, [(1, 2, 16, 16)] * 2)
    assert packs(ir.parse(program)) and pack_before_windows(ir.parse(program)) == 0
    record = json.loads((root / "kit/qualification/check.json").read_text())
    assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
    assert not record["placed"]["moves_on_atlas"]


def test_an_image_that_an_addition_also_reads_is_gathered(tmp_path):
    root, _ = _deploy(tmp_path, _Residual, [(1, 4, 16, 16)])
    record = json.loads((root / "kit/qualification/check.json").read_text())
    assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
    assert {"im2col", "permute"} <= {op["site"] for op in record["placed"]["moves_on_atlas"]}


def test_the_deploy_compares_a_gather_and_its_cut_with_the_captured_program():
    from atlas_mlir.deploy_placed import gathered, region_differences

    aten = torch.ops.aten
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    image = graph.call_function(aten.neg.default, (x,))
    turned = graph.call_function(aten.permute.default, (image, [1, 0]))
    tiles = [graph.call_function(aten.slice.Tensor, (turned, 0, 20 * n, 20 * n + 20)) for n in range(2)]
    codes = [graph.call_function(aten.abs.default, (tile,)) for tile in tiles]  # these stand for the PACKs
    graph.output(codes)
    engine = torch.fx.Interpreter(torch.fx.GraphModule(torch.nn.Module(), graph), garbage_collect_values=False)
    engine.run(torch.arange(1.0, 1201, dtype=torch.bfloat16).reshape(30, 40))
    nodes, moves = list(graph.nodes), {"image": {turned.name, *(tile.name for tile in tiles)}}

    def raw(value):
        return value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()

    read, negated, *packed = (raw(engine.env[n]) for n in (x, image, *codes))
    # A region that no call names, and one that computes the value which it cuts.
    for regions, args in (({"host": set()}, [negated]), ({"host": {image.name}}, [read])):
        ((value, cut, moved), returned), = gathered(nodes, engine.env, regions, moves, raw).values()
        assert value is image and moved == moves["image"] and returned == packed
        assert cut == [negated[:2048], negated[2048:].ljust(2048, b"\0")]

        def differ(results, args=args):
            return region_differences(nodes, engine.env, regions, [("host", args, results)], raw, [(value, cut, moved)])

        assert differ(cut) == []
        # Tiles in another order, a wrong, a missing, or one more tile, and a cut of another value are refused.
        for wrong in (cut[::-1], [cut[0], cut[0]], cut[:1], [*cut, cut[0]]):
            assert differ(wrong) == ["host"]
        assert differ(cut, packed[:1]) == ["host"]
