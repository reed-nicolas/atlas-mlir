"""Check the physical ports for a two-panel contraction."""

from dataclasses import asdict
from pathlib import Path

import pytest
from xdsl.dialects import arith, builtin, math

from atlas_mlir_native.authored_application import _native_object_flags, _tile_ports
from atlas_mlir_native.tile_abi import TileABI


def test_vpu_match_checks_ordered_affine_maps():
    from m2m.ir.decompositions import _broadcast_map, _elementwise
    from xdsl.dialects.builtin import ArrayAttr, StringAttr, TensorType
    from xdsl.ir import Block
    from xdsl.ir.affine import AffineMap

    from atlas_mlir_native.mixed_authored import vpu_match

    shape = (2, 3, 4, 5)
    source_type = TensorType(builtin.bf16, shape)

    def binary(side_shape, maps):
        args = Block(arg_types=[TensorType(builtin.bf16, side_shape), source_type]).args

        def compute(values, _):
            mul = arith.MulfOp(*values)
            return [mul], mul.result

        (_, op), _ = _elementwise(list(args), source_type, compute, input_maps=maps)
        op.attributes["prov.original_sites"] = ArrayAttr([StringAttr("mul")])
        op.attributes["prov.aten"] = StringAttr("aten.mul.Tensor")
        return op

    identity = AffineMap.identity(4)
    head_shape = (2, 1, 4, 5)
    head = _broadcast_map(head_shape, shape)
    assert vpu_match(binary(head_shape, [head, identity]))[0].name == "mul"
    assert vpu_match(binary(head_shape, [identity, head])) is None
    other_shape = (2, 3, 1, 5)
    assert vpu_match(binary(other_shape, [_broadcast_map(other_shape, shape), identity])) is None


@pytest.mark.parametrize(("name", "compute_op"), [("add", arith.AddfOp), ("mul", arith.MulfOp)])
@pytest.mark.parametrize("position", [0, 1])
def test_vpu_literal_requires_authenticated_single_use_constant_and_splat(name, compute_op, position):
    from m2m.ir.decompositions import _elementwise, _splat_scalar
    from xdsl.ir import Block

    from atlas_mlir_native.mixed_authored import vpu_match

    kind = builtin.TensorType(builtin.bf16, (3, 4))
    lhs, = Block(arg_types=[kind]).args
    (constant, splat), rhs = _splat_scalar(1.5, kind)

    def compute(values, _):
        instruction = compute_op(*values)
        return [instruction], instruction.result

    operands = [rhs, lhs] if position == 0 else [lhs, rhs]
    (_, op), _ = _elementwise(operands, kind, compute)
    for member in (constant, splat, op):
        member.attributes["prov.original_sites"] = builtin.ArrayAttr([builtin.StringAttr(name)])
        member.attributes["prov.aten"] = builtin.StringAttr(f"aten.{name}.Tensor")
    literal = {"operand": position, "dtype": "bf16", "bits": 0x3fc0}
    assert vpu_match(op, literal)[0].name == name
    assert vpu_match(op) is None
    assert vpu_match(op, {**literal, "bits": 0x3f80}) is None
    assert vpu_match(op, {**literal, "dtype": "f32"}) is None
    assert vpu_match(op, {**literal, "operand": 1 - position}) is None

    another_splat = splat.clone()
    assert vpu_match(op, literal) is None
    another_splat.erase()
    _elementwise(operands, kind, compute)
    assert vpu_match(op, literal) is None


def test_native_fma_requires_host_support(monkeypatch):
    triple = "x86_64-linux-gnu"
    arg = arith.ConstantOp(builtin.FloatAttr(1.0, builtin.f32))
    fma = math.FmaOp(arg, arg, arg)
    monkeypatch.setattr(Path, "read_text", lambda self: "flags : avx fma\nflags : avx")
    assert _native_object_flags(triple, [arg]) == ("-relocation-model=pic",)
    with pytest.raises(ValueError, match="requires verified x86-64 AVX and FMA support"):
        _native_object_flags(triple, [fma])
    monkeypatch.setattr(Path, "read_text", lambda self: "flags : avx fma")
    assert _native_object_flags(triple, [fma]) == ("-relocation-model=pic", "-mattr=+fma")


def test_reindexed_k64_operand_swap_is_refused():
    geometry = TileABI(32, 32, 32, 1024, 2, 128, 128, 131072, 0x90000000)
    inputs = [dict(index=i, address=geometry.input_base + 1024 * i, dtype="fp8_e4m3fn",
                   layout="row_major", bytes=1024) for i in range(4)]
    output = dict(index=0, address=geometry.input_base + 4096, dtype="bf16",
                  layout="bf16_column_halves", bytes=2048)
    residency = dict(address=0x200bf000, bytes=4096, reads=1, loads=[])
    abi = dict(schema="atlas.oot.tile-abi.v1", entry="forward", geometry=asdict(geometry),
               inputs=inputs, outputs=[output], resident_vmem=residency)
    assert _tile_ports(abi, geometry, 2, False, "scale") == ((inputs, output), residency)
    with pytest.raises(ValueError, match="resident side ABI"):
        _tile_ports(dict(abi, resident_vmem=dict(residency, address=0x90000000)), geometry, 2, False, "scale")
    inputs[2]["address"], inputs[3]["address"] = inputs[3]["address"], inputs[2]["address"]
    with pytest.raises(ValueError, match="ordered operand"):
        _tile_ports(abi, geometry, 2, False, "scale")



def test_weight_parameters_require_compatible_consumers(monkeypatch):
    from types import SimpleNamespace

    from atlas_mlir_native import authored_application

    weight = object()
    linear = SimpleNamespace(rhs_codes=weight)
    adapter = SimpleNamespace(constants={"w": None}, slots={"w": weight}, returns=(),
                              nodes={"linear": linear}, intrinsics={"linear": ("atlas.qlinear",)})
    graph = SimpleNamespace(steps=[SimpleNamespace(target="device", inputs=("x", "sx", "w", "sw"))] * 2,
                            storage=lambda slot: slot)
    regions = [{"operations": ["linear"]}] * 2
    mixed = SimpleNamespace(adapter=adapter, graph=graph, manifest={"regions": regions})
    admitted = []
    monkeypatch.setattr(authored_application, "_linear_phase", lambda tiles, adapter, operation, entry:
                        admitted.append(operation))
    assert authored_application._packed_parameters(mixed, None) == {"w"}
    assert admitted == [linear, linear]
    graph.steps[1] = SimpleNamespace(target="host", inputs=("w",))
    assert not authored_application._packed_parameters(mixed, None)
    graph.steps.pop()
    regions.pop()
    adapter.returns = ("w",)
    assert not authored_application._packed_parameters(mixed, None)


def test_weight_view_reader_keeps_the_binding_dense(monkeypatch):
    from types import SimpleNamespace

    from merlin.runtime.graph import assemble_regions, link_regions

    from atlas_mlir_native import authored_application

    weight = object()
    linear = SimpleNamespace(rhs_codes=weight)
    adapter = SimpleNamespace(constants={"w": None, "sw": None}, slots={"w": weight, "sw": object()}, returns=(),
                              nodes={"linear": linear, "qk": SimpleNamespace()},
                              intrinsics={"linear": ("atlas.qlinear",), "qk": ("atlas.qk_matmul",)})
    commands = [dict(key="linear", target="device", reads=["x", "sx", "w", "sw"], writes=["y"], intrinsic=True),
                dict(key="qk", target="device", reads=["q", "sq", "k", "sw"], writes=["s"], intrinsic=True)]
    inputs = ["x", "sx", "q", "sq", "w", "sw"]
    aliases = {"k": {"base": "w", "offset": 1024, "strides": [64, 1]}}
    regions = assemble_regions(commands, ["y", "s"], inputs=inputs, aliases=aliases)
    graph = link_regions(regions, ["y", "s"], lambda _: None, inputs=inputs, aliases=aliases)
    mixed = SimpleNamespace(adapter=adapter, graph=graph, manifest={"regions": regions})
    monkeypatch.setattr(authored_application, "_linear_phase", lambda *args: None)
    assert not authored_application._packed_parameters(mixed, None)
    mixed.graph = link_regions(regions[:1], ["y"], lambda _: None, inputs=inputs)
    mixed.manifest = {"regions": regions[:1]}
    assert authored_application._packed_parameters(mixed, None) == {"w"}


def test_packed_parameter_overflow_keeps_dense_publication(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from atlas_mlir_native import authored_application
    from atlas_mlir_native.authored_images import ImageSelection, ImageTiles

    selection = SimpleNamespace(onchip=False)
    selection.publication = lambda *args, **kwargs: ImageTiles(selection, building=False)
    selection.exclude_largest = lambda tiles: ImageSelection.exclude_largest(selection, tiles)
    mixed = SimpleNamespace(adapter=SimpleNamespace(image_selection=selection))
    attempts = []

    def publish(mixed, out, *, clock, runtime, tiles, host_root=None, host_phases=None, window_only=False):
        attempts.append((tiles.packed_weights, host_root))
        stream = ("cast", "bf16_to_f32", 51200)
        if stream not in tiles.layout_refusals:
            tiles[stream] = (0, b"image", ([], [{"address": 0, "bytes": 32}]), True, None)
            tiles.layout_streams.add(stream)
            raise authored_application.DeviceWindowOverflow("cast exceeds the window")
        if tiles.packed_weights:
            raise authored_application.DeviceWindowOverflow("packed weights exceed the window")

    monkeypatch.setattr(authored_application, "_packed_parameters", lambda *args: {"weight"})
    monkeypatch.setattr(authored_application, "_publish_application", publish)
    authored_application.publish_application(mixed, None, tmp_path / "application", clock=1,
                                             binaries=None, runtime=None)
    assert attempts[0] == ({"weight"}, None)
    assert attempts[1] == ({"weight"}, None)
    assert attempts[2][0] == set() and attempts[2][1] is not None
    assert attempts[3] == attempts[2]
    assert len(attempts) == 4


@pytest.mark.parametrize("available, expected", [(482_896, 4), (341_568, 2), (341_504, "overflow")])
def test_ddr_layout_overflow_retries_smaller_row_batches(monkeypatch, tmp_path, available, expected):
    """A DDR row batch beyond the window that overflows the linked layout shrinks toward the window schedule."""
    import os
    from types import SimpleNamespace

    from merlin.contracts import load_design

    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native import authored_application as app
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.soc import SOC

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    if not design_path:
        pytest.skip("set MERLIN_OOT_DESIGN to the selected Atlas spec")
    design = load_design(design_path)
    base = ImageSelection(design, bin_dir()).geometry.input_base
    ddr = SOC.memory_region("ddr").base
    profile = dict(profile="review", agfi="review", profile_sha256="0" * 64, base=ddr,
                   capacity_bytes=base - ddr + available, evidence="synthetic capacity regression")
    selection = ImageSelection(design, bin_dir(), target_memory=profile)
    k, rows = 64 * selection.geometry.tile_k, 8  # 64 panels: the boundary window admits batches of two.
    first, _ = app._row_batches(selection.candidates, k, bias=False, masks=[1], row_tiles=rows)
    assert first > 2
    attempts = []

    def publish(mixed, out, *, clock, runtime, tiles, host_root=None, host_phases=None, window_only=False):
        count, admitted = app._row_batches(tiles, k, bias=False, masks=[1], row_tiles=rows)
        attempts.append(count)
        for size in {min(count, rows - row) for row in range(0, rows, count)}:
            tiles.image(*(admitted[size][1] if size in admitted else app._tile_image(tiles, 64, False, "scale", 1)))
        app._layout(SimpleNamespace(inputs=[], returns=[], constants={}), {}, tiles,
                    sequences=[], clock=100_000_000, workspace_bytes=131_072, calls=[])

    monkeypatch.setattr(app, "_packed_parameters", lambda *args: set())
    monkeypatch.setattr(app, "_publish_application", publish)
    mixed = SimpleNamespace(adapter=SimpleNamespace(image_selection=selection))

    def run():
        app.publish_application(mixed, design, tmp_path / "application", clock=1, binaries=bin_dir(),
                                runtime=None, target_memory=profile)

    if expected == "overflow":
        with pytest.raises(app.DeviceWindowOverflow):
            run()
        assert attempts[-1] == 2
        return
    run()
    assert attempts[0] == first and attempts[-1] == expected


def test_emitted_readout_edges_and_seed(tmp_path):
    import ctypes
    from hashlib import sha256
    import json
    import os
    import subprocess

    import numpy as np
    from merlin.contracts import load_design

    from atlas_mlir.toolchain import bin_dir, data_root
    from atlas_mlir.exactness.sources import bind
    from atlas_mlir_native.authored_application import _tile_source
    from atlas_mlir_native.authored_readout import check_exponents, check_result
    from atlas_mlir_native.model_executor import _compile
    from tools.check_delay_floors import check_image

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    assert design_path, "set MERLIN_OOT_DESIGN to the selected Atlas spec"
    design = load_design(design_path)
    root = data_root()
    bind(root / "python/atlas_mlir/exactness", root)
    from penguin_runtime import PenguinFunctionalRuntime

    geometry = TileABI.selected(design, bin_dir())

    def compile_tile(name, panels, seeded, readout):
        folder = tmp_path / name
        _compile(design, geometry, panels, seeded, folder, readout=readout,
                 load_sides={"partial": 0, "scale": 1, "bias": 3}[readout])
        image = (folder / "compiled/program.bin").read_bytes()
        abi = json.loads((folder / "compiled/abi.json").read_text())
        assert not check_image(design, image)
        return image, abi

    def words(value):
        return np.full((2, 32, 16), value, dtype="<u2").view(np.uint8)

    def invoke(compiled, panels, sides=()):
        image, abi = compiled
        output, = abi["outputs"]
        packed = [np.full(32, side, dtype="<u2").view(np.uint8) for side in sides]
        plan = dict(input_addresses=[p["address"] for p in abi["inputs"]],
                    input_payload_bytes=[p["bytes"] for p in abi["inputs"]],
                    output_addresses=[output["address"]], output_bytes=output["bytes"],
                    resident_vmem=abi["resident_vmem"])
        runtime = PenguinFunctionalRuntime(root, None, [image], tmp_path / "edge-execution",
                                           memory_base=geometry.input_base, trace_payloads=False,
                                           image_plans={sha256(image).hexdigest(): plan})
        for port, data in zip(abi["inputs"], [*panels, *packed], strict=True):
            start = port["address"] - geometry.input_base
            raw = np.ascontiguousarray(data, np.uint8).tobytes()
            assert len(raw) == port["bytes"]
            runtime.memory[start:start + len(raw)] = raw
        for index in range(0, len(image), 4):
            runtime.write(None, 0x20000 + index, int.from_bytes(image[index:index + 4], "little"))
        runtime.write(None, 0x40018, 1)
        launch, = runtime.finish()["launches"]
        if sides:
            assert launch["instructions"] > len(image) // 4
        for port, data in zip(abi["inputs"], [*panels, *packed], strict=True):
            start = port["address"] - geometry.input_base
            assert runtime.memory[start:start + port["bytes"]] == np.ascontiguousarray(data, np.uint8).tobytes()
        start = output["address"] - geometry.input_base
        return np.frombuffer(runtime.memory, dtype=np.uint8, count=output["bytes"], offset=start)

    helper = tmp_path / "guard.c"
    helper.write_text('#include "atlas_host.h"\n#include <string.h>\n'
                      + _tile_source(geometry, [], [], [], [], [])
                      + '''int scale(int64_t e) {
  return atlas_scale_admitted(e) ? atlas_scale_word(e) : -3;
}
int admit(uint16_t result, uint16_t bias) { return atlas_readout_admitted(result, bias); }
''')
    library = helper.with_suffix(".so")
    subprocess.run(["cc", "-shared", "-fPIC", "-I", root / "runtime", helper, "-o", library], check=True)
    guards = ctypes.CDLL(str(library))
    guards.scale.argtypes = [ctypes.c_int64]
    guards.admit.argtypes = [ctypes.c_uint16, ctypes.c_uint16]
    for e in (-4294967296, -134, 128, 4294967294):
        assert guards.scale(e) == -3
        with pytest.raises(ValueError, match="exponent sums"):
            check_exponents(np.array(e, dtype=np.int64))

    activation = np.zeros((32, 32), dtype=np.uint8)
    weight = activation.copy()
    activation[:, 0] = 0x38
    weight[:, 0] = 0x38
    scale = compile_tile("scale", 1, False, "scale")
    bias = compile_tile("bias", 1, False, "bias")
    for e, expected in ((-133, 0x0001), (-127, 0x0040), (-126, 0x0080), (127, 0x7f00)):
        check_exponents(np.array(e, dtype=np.int64))
        actual = invoke(scale, (activation, weight), (guards.scale(e),))
        np.testing.assert_array_equal(actual, words(expected).ravel())
        assert guards.admit(expected, 0)

    tie = invoke(bias, (activation, weight), (guards.scale(119), 0x7f7f))
    np.testing.assert_array_equal(tie, words(0x7f7f).ravel())
    assert not guards.admit(0x7f7f, 0x7f7f)
    with pytest.raises(ValueError, match="host-compatible"):
        check_result(tie.view("<u2"), 0x7f7f)
    check_result(tie.view("<u2"), 0)

    weight[:, 0] = 0xb8
    factor = guards.scale(-133)
    np.testing.assert_array_equal(invoke(scale, (activation, weight), (factor,)), words(0x8001).ravel())
    weight[:, 0] = 0x88
    np.testing.assert_array_equal(invoke(scale, (activation, weight), (factor,)), words(0x8000).ravel())
    np.testing.assert_array_equal(invoke(bias, (activation, weight), (factor, 0x8000)), words(0x8000).ravel())
    np.testing.assert_array_equal(invoke(bias, (activation, weight), (factor, 0)), words(0).ravel())

    weight[:, 0] = 0x38
    zeros = np.zeros_like(activation)
    partial = compile_tile("partial", 2, False, "partial")
    seed = invoke(partial, (activation, weight, zeros, zeros))
    np.testing.assert_array_equal(seed, words(0x3f80).ravel())
    terminal = compile_tile("terminal", 1, True, "bias")
    seeded = invoke(terminal, (activation, weight, seed), (guards.scale(-1), 0x3bc0))
    np.testing.assert_array_equal(seeded, words(0x3f80).ravel())


def test_authored_linear_refuses_out_of_range_exponents_and_nonfinite_bias():
    import json
    from types import SimpleNamespace

    import numpy as np
    from xdsl.dialects.builtin import BFloat16Type, StringAttr, TensorType, i8, i32
    from xdsl.ir import Block

    from atlas_mlir_native.authored_application import _linear_contract
    from atlas_mlir_native.source_ops import QLinearOp, QuantizeActOp

    def literals(**values):
        return {"m2m.literal." + key: StringAttr(json.dumps(value)) for key, value in values.items()}

    bf16 = BFloat16Type()
    x, w, we, bias = Block(arg_types=[TensorType(bf16, (2, 32)), TensorType(i8, (3, 32)),
                                      TensorType(i32, (3, 1)), TensorType(bf16, (3,))]).args
    pack = QuantizeActOp.build(operands=[x], result_types=[TensorType(i8, (2, 32)), TensorType(i32, ())],
                               attributes=literals(mode="static", reduce="tensor", rule="ref",
                                                   code_dtype="uint8", static_exp=-6))
    linear = QLinearOp.build(operands=[*pack.results, w, we, bias], result_types=[TensorType(bf16, (2, 3))],
                             attributes=literals(out_dtype="bfloat16", weight_format="atlas_e4m3"))
    exponent = np.array([[-127], [127], [133]], dtype=np.int32)
    bias_words = np.zeros(3, dtype=np.uint16)
    adapter = SimpleNamespace(slots={"w": w, "we": we, "bias": bias},
                              constants={"w": np.zeros((3, 32), np.uint8), "we": exponent, "bias": bias_words})
    assert _linear_contract(adapter, pack, linear) == (2, 3, 32, None)
    for channel, bad in ((0, -128), (2, 134)):
        original = exponent[channel, 0]
        exponent[channel, 0] = bad
        with pytest.raises(ValueError, match="exponent sums"):
            _linear_contract(adapter, pack, linear)
        exponent[channel, 0] = original
    for word in (0x7f80, 0xff80, 0x7fc0):
        bias_words[1] = word
        with pytest.raises(ValueError, match="finite BF16 bias"):
            _linear_contract(adapter, pack, linear)


@pytest.mark.parametrize("tail", [(2,), ()], ids=["next-call", "next-invocation"])
def test_packed_sides_load_once_per_channel_slice_across_split_k(tmp_path, tail):
    import ctypes as ct
    from hashlib import sha256
    import os
    import subprocess
    from types import SimpleNamespace

    import numpy as np
    from merlin.contracts import load_design

    from atlas_mlir.toolchain import bin_dir, data_root
    from atlas_mlir_native.authored_application import _linear, _tile_source, _tiles
    from atlas_mlir_native.authored_images import ImageSelection
    from tools.check_delay_floors import check_image
    from tools.run_model_images import EXACT, bind

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    assert design_path, "set MERLIN_OOT_DESIGN to the selected Atlas spec"
    design = load_design(design_path)
    root = data_root()
    bind(EXACT, root)
    from penguin_runtime import PenguinFunctionalRuntime

    selection = ImageSelection(design, bin_dir())
    geometry = selection.geometry
    m, n, k = 33, 33, 2049
    tiles = selection.candidates
    selected = _tiles(tiles, k, bias=True, first_masks=(3, 0))
    _, images, ports, vpu, residency = zip(*tiles.values(), strict=True)
    plans = {}
    for raw, (inputs, output), sides in zip(images, ports, residency, strict=True):
        assert not check_image(design, raw)
        plans[sha256(raw).hexdigest()] = dict(input_addresses=[p["address"] for p in inputs],
            input_payload_bytes=[p["bytes"] for p in inputs], output_addresses=[output["address"]],
            output_bytes=output["bytes"], resident_vmem=sides)

    source = tmp_path / "phase.c"
    source.write_text('#include "atlas_host.h"\n#include <string.h>\n'
                      + _tile_source(geometry, images, ports, vpu, residency, tiles)
                      + _linear(geometry, (m, n, k, None), SimpleNamespace(bias=True),
                                selected, True, "phase")
                      + '''
int run(atlas_host_read32 read32, atlas_host_write32 write32, atlas_tile_write write,
        atlas_tile_read read, const void *const *inputs, void *const *outputs) {
  atlas_host host;
  atlas_host_map map = {0x20000, 0x40000, 0x20000};
  atlas_host_mmio mmio = {read32, write32, 0};
  atlas_host_memory memory = {1, 0, 0};
  atlas_authored_context ctx = {.host = &host, .io = {write, read, 0}, .polls = 16};
  int status = atlas_host_init(&host, map, mmio, memory);
  return status ? status : phase(&ctx, inputs, outputs);
}
''')
    library = source.with_suffix(".so")
    subprocess.run(["cc", "-shared", "-fPIC", "-I", root / "runtime", source,
                    root / "runtime/atlas_host.c", "-o", library], check=True)
    runner = ct.CDLL(str(library)).run
    deployment = dict(provider={}, calls=[dict(launches_per_invocation=count) for count in (8, 0, 8, *tail)])
    runtime = PenguinFunctionalRuntime(root, None, images, tmp_path / "execution", image_plans=plans,
                                       memory_base=geometry.input_base, trace_payloads=False, deployment=deployment)
    runner.argtypes = [*map(type, runtime.callbacks), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
    lhs, rhs = np.zeros((m, k), dtype=np.uint8), np.zeros((n, k), dtype=np.uint8)
    lhs[:, [0, k - 1]] = rhs[:, [0, k - 1]] = 0x38
    activation_exp = np.array(0, dtype=np.int32)
    result = np.zeros((m, n), dtype="<u2")
    for invocation in range(2):
        exponent = (np.arange(n, dtype=np.int32) % 5 - 2 + invocation).reshape(n, 1)
        bias = np.full(n, 0x3f00 if invocation == 0 else 0x3f80, dtype="<u2")
        args = (ct.c_void_p * 5)(*(x.ctypes.data for x in (lhs, activation_exp, rhs, exponent, bias)))
        outputs = (ct.c_void_p * 1)(result.ctypes.data)
        start = len(runtime.launches)
        if invocation == 0:
            for word in (0x7f80, 0xff80, 0x7fc0):
                bias[0] = word
                assert runner(*runtime.callbacks, args, outputs) == -3
                assert runtime.starts == 0
            bias[0] = 0x3f00
        assert runner(*runtime.callbacks, args, outputs) == 0, runtime.errors
        expected = np.ldexp(np.full(n, 2, np.float32), exponent.ravel()) + (0.5 if invocation == 0 else 1)
        np.testing.assert_array_equal(result, np.broadcast_to((expected.view("<u4") >> 16), (m, n)))
        launches = runtime.launches[start:]
        assert len(launches) == 8
        for col, base in enumerate(range(0, n, 32)):
            initialize, terminal, partial_reuse, terminal_reuse = launches[4 * col:4 * col + 4]
            assert [r["resident_vmem"]["reads"] for r in (plans[x["image_sha256"]] for x in
                    (initialize, terminal, partial_reuse, terminal_reuse))] == [0, 2, 0, 2]
            assert [row["resident_side_loads"] for row in (terminal, partial_reuse, terminal_reuse)] == [[], [], []]
            assert len({x["resident_vmem_sha256"] for x in launches[4 * col:4 * col + 4]}) == 1
            scale = ((exponent.ravel() + 127) << 7).astype("<u2")
            for slot, (load, values) in enumerate(zip(initialize["resident_side_loads"], (scale, bias), strict=True)):
                channels = values[base:base + 32]
                payload = np.pad(channels, (0, 32 - len(channels)),
                                 constant_values=0x3f80 if slot == 0 else 0).tobytes()
                assert (load["slot"], load["bytes"], load["sha256"]) == (slot, 64, sha256(payload).hexdigest())
    record = runtime.finish()
    assert record["dma_bounds"]["commands"] == {"load": 2 * (4 * (2 * 65 + 1) + 4), "store": 16}
    assert all(row["address"] >= geometry.input_base for row in record["transfers"])

    # The next contraction cannot start with a terminal image that reuses the last contraction's slots.
    terminal_raw = next(raw for raw in images if plans[sha256(raw).hexdigest()]["resident_vmem"]["reads"] == 2)
    for index in range(0, len(terminal_raw), 4):
        runtime.write(None, 0x20000 + index, int.from_bytes(terminal_raw[index:index + 4], "little"))
    runtime.write(None, 0x40018, 1)
    with pytest.raises(AssertionError, match="resident contraction sides were read before DMA initialization"):
        runtime.finish()
    assert len(runtime.launches) == 16

    # An actual store in a partial image must fail even though that image reads no sides.
    from merlin.contracts import isa
    import penguin_model

    partial, = [raw for raw in images if plans[sha256(raw).hexdigest()]["resident_vmem"]["reads"] == 0
                and not plans[sha256(raw).hexdigest()]["resident_vmem"]["loads"]]
    plan = plans[sha256(partial).hexdigest()]
    _, offset = penguin_model.bus_target(plan["resident_vmem"]["address"], plan["resident_vmem"]["bytes"])
    modes = design.isa["instructions"]
    assert partial[-4:] == isa.encode(modes, "ECALL", {}).to_bytes(4, "little")
    writes = [
        isa.encode(modes, "LUI", dict(rd=31, upper_immediate=offset >> 12)),
        isa.encode(modes, "SW", dict(rs1=31, rs2=0, immediate_low=0, immediate_high=0)),
        isa.encode(modes, "DELAY", dict(cycles=7)),
    ]
    assert offset % 4096 == 0
    mutant = partial[:-4] + b"".join(word.to_bytes(4, "little") for word in writes) + partial[-4:]
    corrupted = PenguinFunctionalRuntime(root, None, [mutant], tmp_path / "corruption",
                                         image_plans={sha256(mutant).hexdigest(): plan},
                                         memory_base=geometry.input_base, trace_payloads=False)
    corrupted.memory[:] = runtime.memory
    corrupted.resident_vmem = runtime.resident_vmem
    for index in range(0, len(mutant), 4):
        corrupted.write(None, 0x20000 + index, int.from_bytes(mutant[index:index + 4], "little"))
    corrupted.write(None, 0x40018, 1)
    with pytest.raises(AssertionError, match="device VMEM sides differ"):
        corrupted.finish()


def test_row_batches_share_weights_and_match_single_tiles(tmp_path):
    import ctypes as ct
    from hashlib import sha256
    import os
    import subprocess
    from types import SimpleNamespace

    import numpy as np
    from merlin.contracts import load_design

    from atlas_mlir.exactness.check_model import FixedWindow
    from atlas_mlir.toolchain import bin_dir, data_root
    from atlas_mlir_native.authored_weights import pack
    from atlas_mlir_native.authored_application import _linear, _row_batches, _tile_source, _tiles
    from atlas_mlir_native.authored_images import ImageSelection, ImageTiles
    from tools.check_delay_floors import check_image
    from tools.run_model_images import EXACT, bind

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    assert design_path, "set MERLIN_OOT_DESIGN to the selected Atlas spec"
    design = load_design(design_path)
    root = data_root()
    bind(EXACT, root)
    from penguin_runtime import PenguinFunctionalRuntime

    selection = ImageSelection(design, bin_dir())
    geometry = selection.geometry
    # Five row tiles with a ragged last tile, two ragged column slices, and a
    # ragged K tail in one 64-panel segment. The window holds two such tiles;
    # in DDR one image streams all five, 393,344 operand bytes.
    m, n, k = 4 * 32 + 9, 33, 2048 - 5
    masks = (3, 0)
    batched_tiles = ImageTiles(selection, building=True)
    plan = _row_batches(batched_tiles, k, bias=True, masks=masks, row_tiles=5)
    count, admitted = plan
    assert count == 5 and set(admitted) == {2, 3, 4, 5}
    images_by_use = {(5, 3): batched_tiles.image(*admitted[5][3])[0]}
    inputs, _ = batched_tiles[admitted[5][3][0]][2]
    assert inputs[-1]["address"] + inputs[-1]["bytes"] - inputs[0]["address"] > geometry.input_slots * 2048
    # On chip, a window too small for two tiles of this reduction keeps today's launches.
    narrow = ImageSelection(design, bin_dir())
    narrow.geometry = type(geometry)(**{**asdict(geometry), "input_slots": 96})
    narrow.onchip = True
    assert _row_batches(ImageTiles(narrow, building=True), k, bias=True, masks=masks, row_tiles=5) is None

    single_tiles = ImageTiles(selection, building=True)
    selected = _tiles(single_tiles, k, bias=True, first_masks=masks)

    def library(name, tiles, linear):
        _, images, ports, vpu, residency = zip(*tiles.values(), strict=True)
        plans = {}
        for raw, (inputs, outputs), sides in zip(images, ports, residency, strict=True):
            assert not check_image(design, raw)
            outputs = (outputs,) if isinstance(outputs, dict) else outputs
            plans[sha256(raw).hexdigest()] = dict(
                input_addresses=[p["address"] for p in inputs], input_payload_bytes=[p["bytes"] for p in inputs],
                output_addresses=[outputs[0]["address"]], resident_vmem=sides,
                output_bytes=outputs[-1]["address"] + outputs[-1]["bytes"] - outputs[0]["address"])
            for port in inputs:
                if "weight_descriptor" in port:
                    plans[sha256(raw).hexdigest()]["weight_descriptor"] = dict(
                        address=port["address"], **port["weight_descriptor"])
        source = tmp_path / f"{name}.c"
        source.write_text('#include "atlas_host.h"\n#include <string.h>\n'
                          + _tile_source(geometry, images, ports, vpu, residency, tiles) + linear + '''
int run(atlas_host_read32 read32, atlas_host_write32 write32, atlas_tile_write write,
        atlas_tile_read read, const void *const *inputs, void *const *outputs) {
  atlas_host host;
  atlas_host_map map = {0x20000, 0x40000, 0x20000};
  atlas_host_mmio mmio = {read32, write32, 0};
  atlas_host_memory memory = {1, 0, 0};
  atlas_authored_context ctx = {.host = &host, .io = {write, read, 0}, .polls = 16};
  int status = atlas_host_init(&host, map, mmio, memory);
  return status ? status : phase(&ctx, inputs, outputs);
}
''')
        shared = source.with_suffix(".so")
        subprocess.run(["cc", "-shared", "-fPIC", "-I", root / "runtime", source,
                        root / "runtime/atlas_host.c", "-o", shared], check=True)
        return ct.CDLL(str(shared)).run, list(images), plans

    shape, linear = (m, n, k, None), SimpleNamespace(bias=True)
    batched = library("batched", batched_tiles, _linear(geometry, shape, linear, None, True, "phase",
                                                       batched=(count, images_by_use)))
    reference = library("single", single_tiles, _linear(geometry, shape, linear, selected, True, "phase"))

    resident_tiles = ImageTiles(selection, building=False)
    resident_by_use = {(5, 3): resident_tiles.resident(admitted[5][3][0])[0]}
    assert resident_tiles.bounds == {key: selection.bounds[key] for key in resident_tiles}
    assert resident_tiles.bounds[(*admitted[5][3][0], "resident")] > 2
    resident = library("resident", resident_tiles, _linear(geometry, shape, linear, None, True, "phase",
        batched=(count, resident_by_use), packed=True))

    rng = np.random.default_rng(7)
    codes = np.array([0] + [c for c in range(256) if 8 <= c & 0x7f < 127], dtype=np.uint8)
    lhs = rng.choice(codes, (m, k)).astype(np.uint8)
    rhs = rng.choice(codes, (n, k)).astype(np.uint8)
    # Exact cancellation and a sign-only difference in the last row tile.
    lhs[-1] = lhs[0]
    rhs[1, :] = rhs[0, :] ^ 0x80
    rhs[1, rhs[0, :] == 0] = 0
    activation_exp = np.array(-9, dtype=np.int32)
    exponent = (np.arange(n, dtype=np.int32) // 2 % 3 - 1).reshape(n, 1)
    bias = (np.arange(n, dtype=np.uint16) * 0x0101 % 0x3f00).astype("<u2")
    bias[:2] = 0

    def execute(entry, values, packed=False):
        run, images, plans = entry
        deployment = dict(provider={}, calls=[dict(launches_per_invocation=0)])
        staging = 1 << 20
        weight = geometry.input_base + staging
        immutable = {}
        window = None
        if packed:
            data = pack(rhs, geometry)
            deployment["parameters"] = dict(address=weight, packed_weights={"rhs": {"offset": 0, "bytes": len(data)}})
            immutable = dict(immutable_loads=[(weight, data)], capacity_base=geometry.input_base,
                             capacity_bytes=staging + len(data))
            window = FixedWindow(weight, staging)
        try:
            runtime = PenguinFunctionalRuntime(root, None, images, tmp_path / f"run-{len(os.listdir(tmp_path))}",
                                               image_plans=plans, memory_base=geometry.input_base,
                                               memory_bytes=staging, trace_payloads=False, deployment=deployment,
                                               **immutable)
            run.argtypes = [*map(type, runtime.callbacks), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
            result = np.zeros((m, n), dtype="<u2")
            args = (ct.c_void_p * 5)(values.ctypes.data, activation_exp.ctypes.data,
                                     weight if packed else rhs.ctypes.data, exponent.ctypes.data, bias.ctypes.data)
            assert run(*runtime.callbacks, args, (ct.c_void_p * 1)(result.ctypes.data)) == 0, runtime.errors
            return result, runtime.finish()
        finally:
            if window is not None:
                window.close()

    expected, single_record = execute(reference, lhs)
    actual, batched_record = execute(batched, lhs)
    np.testing.assert_array_equal(actual, expected)
    resident_actual, resident_record = execute(resident, lhs, packed=True)
    np.testing.assert_array_equal(resident_actual, expected)
    assert len(resident_record["launches"]) == len(batched_record["launches"])
    assert resident_record["dma_bounds"]["bytes"]["load"] == batched_record["dma_bounds"]["bytes"]["load"] + 64
    assert np.count_nonzero(expected) > m * n // 2
    nonzero = expected[:, 0] != 0
    np.testing.assert_array_equal(expected[nonzero, 1], expected[nonzero, 0] ^ 0x8000)
    assert len(single_record["launches"]) == 2 * 5 and len(batched_record["launches"]) == 2
    weights = 64
    assert single_record["dma_bounds"]["commands"] == {"load": 2 * (5 * 2 * weights + 2), "store": 2 * 5}
    assert batched_record["dma_bounds"]["commands"] == {
        "load": 2 * (5 * weights + weights + 2), "store": 2 * 5}

    # A one-byte activation change in the second tile of the batch
    # changes exactly that output row, identically on both paths.
    mutated = lhs.copy()
    mutated[33, 7] ^= 0x01
    changed, _ = execute(batched, mutated)
    reference_changed, _ = execute(reference, mutated)
    np.testing.assert_array_equal(changed, reference_changed)
    resident_changed, _ = execute(resident, mutated, packed=True)
    np.testing.assert_array_equal(resident_changed, reference_changed)
    assert {int(row) for row in np.nonzero((changed != actual).any(axis=1))[0]} == {33}


def test_row_batch_compiler_exhaustion_is_a_recorded_refusal(monkeypatch):
    from types import SimpleNamespace

    from atlas_mlir_native import model_executor
    from atlas_mlir_native.authored_application import _row_batches
    from atlas_mlir_native.authored_images import ImageSelection, ImageTiles

    geometry = TileABI(32, 32, 32, 1024, 2, 128, 128, 131072, 0x90000000)
    attempts = []

    def exhausted(design, geometry, panels, seeded, job, **kwargs):
        attempts.append(kwargs["rows"])
        raise RuntimeError("VMEM spill frame exhausted")

    monkeypatch.setattr(model_executor, "_compile", exhausted)
    selection = ImageSelection.__new__(ImageSelection)
    selection.__dict__.update(design=SimpleNamespace(), binaries=Path("."), onchip=False, geometry=geometry,
                              memory=None, _images={}, _refusals={}, mapping="mxu1_matmul")
    assert _row_batches(ImageTiles(selection, building=True), 64, bias=False, masks=(1, 0), row_tiles=8) is None
    # Binary search from the window bound: each refused size is tried once.
    assert attempts == [5, 3, 2]
    assert all("independent output tiles" in reason for reason in selection._refusals.values())
    assert _row_batches(ImageTiles(selection, building=False), 64, bias=False, masks=(1, 0), row_tiles=8) is None
    assert attempts == [5, 3, 2]


@pytest.mark.parametrize("onchip, expected, tried", [
    (True, 6, [4, 5, 6]),
    (False, 20, [4, 5, 6, 9, 11, 12, 18, 21, 19, 20]),
])
def test_row_batches_pass_the_window_only_in_ddr(monkeypatch, onchip, expected, tried):
    from types import SimpleNamespace

    from atlas_mlir_native import authored_application

    # Eight 2 KiB slots hold at most six two-panel row tiles and their weights.
    geometry = TileABI(32, 32, 32, 1024, 2, 8, 8, 131072, 0x90000000)
    attempts = []

    def gate(tiles, panels, readout, masks, count, *, layout_optional=False):
        attempts.append(count)
        return {mask: count for mask in masks} if count <= 20 else None

    monkeypatch.setattr(authored_application, "_row_tiles", gate)
    tiles = SimpleNamespace(selection=SimpleNamespace(geometry=geometry, onchip=onchip))
    count, admitted = authored_application._row_batches(tiles, 64, bias=False, masks=(1, 0), row_tiles=40)
    assert count == expected and attempts == tried
    assert max(admitted) == expected


def test_row_batches_run_a_split_reduction_whole_only_in_ddr(monkeypatch):
    from types import SimpleNamespace

    from atlas_mlir_native import authored_application

    # 65 panels exceed one 64-panel window segment.
    geometry = TileABI(32, 32, 32, 1024, 2, 128, 128, 131072, 0x90000000)
    attempts = []

    def gate(tiles, panels, readout, masks, count, *, layout_optional=False):
        attempts.append((panels, count))
        return {mask: count for mask in masks} if count <= 3 else None

    monkeypatch.setattr(authored_application, "_row_tiles", gate)
    tiles = SimpleNamespace(selection=SimpleNamespace(geometry=geometry, onchip=True))
    assert authored_application._row_batches(tiles, 65 * 32, bias=False, masks=(1, 0), row_tiles=4) is None
    assert attempts == []
    tiles.selection.onchip = False
    count, admitted = authored_application._row_batches(tiles, 65 * 32, bias=False, masks=(1, 0), row_tiles=4)
    assert count == 3 and sorted(admitted) == [1, 2, 3]
    assert attempts == [(65, 1), (65, 2), (65, 3), (65, 4)]
    # A single row tile also runs whole; a refused whole tile keeps the segments.
    assert authored_application._row_batches(tiles, 65 * 32, bias=False, masks=(1,), row_tiles=1)[0] == 1
    monkeypatch.setattr(authored_application, "_row_tiles", lambda *args, **kwargs: None)
    assert authored_application._row_batches(tiles, 65 * 32, bias=False, masks=(1,), row_tiles=1) is None


def test_host_exp2_uses_qualified_powf(tmp_path):
    from atlas_mlir_native.authored_host import static_host_ir

    source = tmp_path / 'source.mlir'
    source.write_text('''module {
      func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
        %out = tensor.empty() : tensor<4xf32>
        %y = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>,
          affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
          ins(%x: tensor<4xf32>) outs(%out: tensor<4xf32>) {
          ^bb0(%a: f32, %b: f32):
            %r = math.exp2 %a : f32
            linalg.yield %r : f32
          } -> tensor<4xf32>
        return %y : tensor<4xf32>
      }}''')
    buffered, _ = static_host_ir(source)
    text = buffered.read_text()
    assert 'math.exp2' not in text
    assert 'math.powf' in text


def test_column_streams_bisect_to_the_gate_only_in_ddr(monkeypatch):
    from types import SimpleNamespace

    from atlas_mlir_native import authored_application
    from atlas_mlir_native.authored_images import ImageTiles

    geometry = TileABI(32, 32, 32, 1024, 2, 128, 128, 131072, 0x90000000)
    attempts = []

    def prove(key, build):
        attempts.append((key[4], key[5]))
        if key[4] > 5:
            raise ValueError("launch exceeded the instruction budget")

    monkeypatch.setattr(authored_application, "_column_image",
                        lambda tiles, panels, readout, mask, count, rows: ((panels, False, readout, mask, count, rows), None))
    monkeypatch.setattr(authored_application, "_row_tiles",
                        lambda tiles, panels, readout, masks, rows: {masks[0]: ((panels, False, readout, masks[0], 1, rows), None)})
    selection = SimpleNamespace(geometry=geometry, onchip=True, _prove=prove)
    tiles = ImageTiles(selection, building=True)
    assert authored_application._column_streams(tiles, 64, bias=True, col_tiles=11, row_sizes=[2, 1]) is None
    assert attempts == []
    selection.onchip = False
    # Eleven slices: all eleven and six are refused; five leave a one-slice tail.
    count, admitted = authored_application._column_streams(tiles, 64, bias=True, col_tiles=11, row_sizes=[2, 1])
    assert count == 5 and sorted(admitted) == [(1, 1), (1, 2), (5, 1), (5, 2)]
    assert admitted[1, 2][0] == (2, False, "bias", 3, 1, 2) and admitted[5, 1][0] == (2, False, "bias", 3, 5, 1)
    assert [count for count, _ in attempts] == [11, 5, 5, 6, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5]
    # A one-slice layer, or a refusal at two slices, keeps one launch per slice.
    assert authored_application._column_streams(tiles, 64, bias=False, col_tiles=1, row_sizes=[1]) is None
    selection._prove = lambda key, build: (_ for _ in ()).throw(ValueError("refused"))
    assert authored_application._column_streams(tiles, 64, bias=False, col_tiles=3, row_sizes=[1]) is None


def test_column_streams_read_only_their_own_layout_refusals():
    from types import SimpleNamespace

    from atlas_mlir_native import authored_application as app

    geometry = TileABI(32, 32, 32, 1024, 2, 128, 128, 131072, 0x90000000)

    def width(refusals):
        tiles = SimpleNamespace(selection=SimpleNamespace(geometry=geometry, onchip=False),
                                layout_refusals=refusals, admits=lambda *args, **kwargs: True)
        plan = app._column_streams(tiles, 1024, bias=False, col_tiles=2, row_sizes=[1])
        return None if plan is None else plan[0]

    # Attention and row batch refusals share the set with column refusals.
    assert width({(32, False, "scale", 1, 5)}) == 2
    assert width({(32, False, "scale", 1, 1, 1)}) == 2
    assert width({app._ColumnKey(32, False, "scale", 1, 2, 1)}) is None


@pytest.mark.parametrize("available", [600_064, 300_000])
def test_ddr_layout_retry_shares_refusals_between_attention_and_columns(monkeypatch, tmp_path, available):
    """An attention refusal leaves the column planner intact: the layout fits or the overflow propagates."""
    import json
    import os
    from types import SimpleNamespace

    import numpy as np
    from merlin.contracts import load_design
    from xdsl.dialects.builtin import BFloat16Type, StringAttr, TensorType, f32, i8, i32
    from xdsl.ir import Block

    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native import authored_application as app
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.soc import SOC
    from atlas_mlir_native.source_ops import PVMatmulOp, QLinearOp, QuantizeActOp

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    if not design_path:
        pytest.skip("set MERLIN_OOT_DESIGN to the selected Atlas spec")
    design = load_design(design_path)
    base = ImageSelection(design, bin_dir()).geometry.input_base
    ddr = SOC.memory_region("ddr").base
    profile = dict(profile="review", agfi="review", profile_sha256="0" * 64, base=ddr,
                   capacity_bytes=base - ddr + available, evidence="synthetic capacity regression")
    selection = ImageSelection(design, bin_dir(), target_memory=profile)

    def literals(**values):
        return {"m2m.literal." + key: StringAttr(json.dumps(value)) for key, value in values.items()}

    # Eight 32-panel PV tiles share one scale; the column contraction has two 32-column slices.
    pv = PVMatmulOp.build(operands=Block(arg_types=[TensorType(i8, (1, 256, 1024)), TensorType(i32, ()),
                                                    TensorType(i8, (1, 32, 1024)), TensorType(i32, ())]).args,
                          result_types=[TensorType(f32, (1, 256, 32))], attributes=literals(pop_shift=0))
    bf16 = BFloat16Type()
    x, w, we = Block(arg_types=[TensorType(bf16, (1, 1)), TensorType(i8, (33, 1)), TensorType(i32, (33, 1))]).args
    pack = QuantizeActOp.build(operands=[x], result_types=[TensorType(i8, (1, 1)), TensorType(i32, ())],
                               attributes=literals(mode="static", reduce="tensor", rule="ref",
                                                   code_dtype="uint8", static_exp=-6))
    linear = QLinearOp.build(operands=[*pack.results, w, we, None], result_types=[TensorType(bf16, (1, 33))],
                             attributes=literals(out_dtype="bfloat16", weight_format="atlas_e4m3"))
    reads = ("codes", "exp", "w", "we")
    adapter = SimpleNamespace(slots=dict(zip(reads, linear.operands, strict=True)),
                              constants=dict(w=np.zeros((33, 1), np.uint8), we=np.zeros((33, 1), np.int32)))
    assert selection.allows(app._attention_phase, adapter, pv, "proof")
    assert selection.allows(app._linear_phase, adapter, linear, "proof")
    attempts = []

    def publish(mixed, out, *, clock, runtime, tiles, host_root=None, host_phases=None, window_only=False):
        refused = set(tiles.layout_refusals)
        _, attention = app._attention_phase(tiles, adapter, pv, "atlas_phase_0")
        _, columns = app._linear_phase(tiles, adapter, linear, "atlas_phase_1")
        attempts.append((refused, len(attention), len(columns)))
        app._layout(SimpleNamespace(inputs=[], returns=[], constants={}), {}, tiles,
                    sequences=[attention, columns], clock=100_000_000, workspace_bytes=131_072, calls=[])

    monkeypatch.setattr(app, "_packed_parameters", lambda *args: set())
    monkeypatch.setattr(app, "_publish_application", publish)
    mixed = SimpleNamespace(adapter=SimpleNamespace(image_selection=selection))

    def run():
        app.publish_application(mixed, design, tmp_path / "application", clock=1, binaries=bin_dir(),
                                runtime=None, target_memory=profile)

    if available < 343_920:
        with pytest.raises(app.DeviceWindowOverflow):
            run()
    else:
        run()
    # An attention key was refused and the column planner ran again with it in the shared set.
    assert any(len(key) == 5 for refused, _, _ in attempts[1:] for key in refused)
    assert attempts[0][1] < attempts[-1][1] and attempts[0][2] == 1


@pytest.mark.parametrize(("columns", "window_bytes", "staging", "with_gather", "packed"), [
    (33, 13_312, [7296, 4160], False, False),
    (97, 18_432, [13568, 7296], False, False),
    (33, 12_288, [7296, 4160], True, False),
    (33, 12_288, [7296, 4160, 7296, 4160], False, True),
])
def test_ddr_publication_replans_column_streams(tmp_path, monkeypatch, columns, window_bytes, staging, with_gather,
                                                packed):
    from dataclasses import replace
    import json
    import os
    from types import SimpleNamespace

    import numpy as np
    from merlin.contracts import load_design
    from merlin.compiler.semantic.model import IndexMap
    from xdsl.dialects.builtin import ArrayAttr, BFloat16Type, StringAttr, TensorType, UnregisteredOp, i8, i32
    from xdsl.ir import Block

    from atlas_mlir.toolchain import bin_dir, data_root
    from atlas_mlir_native import authored_application as app
    from atlas_mlir_native.authored_gather import _plan, gather_phase
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.reference_eval.gather_rows import gather_map
    from atlas_mlir_native.soc import SOC
    from atlas_mlir_native.source_ops import QLinearOp, QuantizeActOp

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    if not design_path:
        pytest.skip("set MERLIN_OOT_DESIGN to the selected Atlas spec")
    design, binaries = load_design(design_path), bin_dir()
    base = SOC.memory_region("ddr").base
    capacity = TileABI.selected(design, binaries).input_base - base + window_bytes
    profile = dict(profile="test-ddr", agfi="test", profile_sha256="0" * 64, base=base,
                   capacity_bytes=capacity, evidence="synthetic test window")
    selection = ImageSelection(design, binaries, target_memory=profile)

    def literals(**values):
        return {"m2m.literal." + key: StringAttr(json.dumps(value)) for key, value in values.items()}

    bf16 = BFloat16Type()
    x, w, we = Block(arg_types=[TensorType(bf16, (1, 1)), TensorType(i8, (columns, 1)),
                                TensorType(i32, (columns, 1))]).args
    pack = QuantizeActOp.build(operands=[x], result_types=[TensorType(i8, (1, 1)), TensorType(i32, ())],
                               attributes=literals(mode="static", reduce="tensor", rule="ref",
                                                   code_dtype="uint8", static_exp=-6))
    linear = QLinearOp.build(operands=[*pack.results, w, we, None], result_types=[TensorType(bf16, (1, columns))],
                             attributes=literals(out_dtype="bfloat16", weight_format="atlas_e4m3"))
    reads = ("codes", "exp", "w", "we")
    adapter = SimpleNamespace(image_selection=selection, inputs=reads[:2], returns=("out",),
                              slots=dict(zip((*reads, "out"), (*linear.operands, linear.result), strict=True)),
                              constants=dict(w=np.zeros((columns, 1), np.uint8), we=np.zeros((columns, 1), np.int32)),
                              nodes={"linear": linear}, intrinsics={"linear": ("atlas.qlinear",)})
    step = SimpleNamespace(target="device", inputs=reads, outputs=adapter.returns, release=())
    mixed = SimpleNamespace(adapter=adapter, graph=SimpleNamespace(steps=[step], aliases={}, storage=lambda slot: slot),
                            program_sha256="test", manifest={"regions": [{"operations": ["linear"]}]})
    if with_gather:
        table_shape, result_shape = (8, 16), (1, 16)
        table, = Block(arg_types=[TensorType(i32, table_shape)]).args
        gather = UnregisteredOp.with_name("test.gather").create(
            result_types=[TensorType(i32, result_shape)],
            attributes={"prov.original_sites": ArrayAttr([StringAttr("gather")])})
        mapping = gather_map("aten.embedding.default", table_shape, "i32", [np.array([0], dtype=np.int64)],
                             result_shape)
        plan = _plan(table_shape, result_shape, IndexMap.from_record(mapping), "i32")
        assert selection.allows(gather_phase, plan, "proof", parameter="table")
        adapter.slots.update(table=table, gathered=gather.results[0])
        adapter.constants["table"] = np.arange(128, dtype=np.int32).reshape(table_shape)
        adapter.returns += ("gathered",)
        adapter.nodes["gather"] = gather
        adapter.gathers = {gather: ((table,), None, plan)}
        adapter.gather_sites = {"gather": {"mapping": mapping}}
        mixed.graph.steps.append(SimpleNamespace(target="device", inputs=("table",), outputs=("gathered",), release=()))
        mixed.manifest["regions"].append({"operations": ["gather"]})
    layout, static_driver = app._layout, app.static_driver
    attempts = []

    def record_layout(adapter, types, tiles, **kwargs):
        attempts.append(max(port["address"] + port["bytes"] - selection.geometry.input_base
                            for _, _, (_, outputs), _, _ in tiles.values()
                            for port in ((outputs,) if isinstance(outputs, dict) else outputs)))
        assert kwargs["workspace_bytes"] == 4608
        return layout(adapter, types, tiles, **kwargs)

    monkeypatch.setattr(app, "_layout", record_layout)
    monkeypatch.setattr(app, "static_driver",
                        lambda *args, **kwargs: replace(static_driver(*args, **kwargs), workspace_bytes=4608))
    passes = []
    if packed:
        narrow, narrow_exp = Block(arg_types=[TensorType(i8, (16, 1)), TensorType(i32, (16, 1))]).args
        resident = QLinearOp.build(operands=[*pack.results, narrow, narrow_exp, None],
                                   result_types=[TensorType(bf16, (1, 16))],
                                   attributes=literals(out_dtype="bfloat16", weight_format="atlas_e4m3"))
        adapter.slots.update(narrow=narrow, narrow_exp=narrow_exp, narrow_out=resident.result)
        adapter.constants.update(narrow=np.zeros((16, 1), np.uint8), narrow_exp=np.zeros((16, 1), np.int32))
        adapter.returns += ("narrow_out",)
        adapter.nodes["resident"] = resident
        adapter.intrinsics["resident"] = ("atlas.qlinear",)
        mixed.graph.steps.append(SimpleNamespace(target="device", inputs=(*reads[:2], "narrow", "narrow_exp"),
                                                 outputs=("narrow_out",), release=()))
        mixed.manifest["regions"].append({"operations": ["resident"]})
        assert selection.allows(app._linear_phase, adapter, resident, "proof")
        publish = app._publish_application

        def record_publish(*args, tiles, host_root, host_phases, **kwargs):
            passes.append((set(tiles.packed_weights), host_root, host_phases))
            return publish(*args, tiles=tiles, host_root=host_root, host_phases=host_phases, **kwargs)

        monkeypatch.setattr(app, "_publish_application", record_publish)
    out = tmp_path / "application"
    app.publish_application(mixed, design, out, clock=1, binaries=binaries, runtime=data_root() / "runtime",
                            target_memory=profile)
    assert attempts == staging
    deployment = json.loads((out / "deployment.json").read_text())
    assert deployment["window_required_bytes"] + deployment["window_image_reserve_bytes"] <= window_bytes
    assert len(deployment["provider"]["images"]) == 1 + with_gather
    assert deployment["calls"][0] == dict(placement="accelerator", context_index=0, launches_per_invocation=2, unit="mxu1")
    if packed:
        # Packed weights refuse every column width before the dense pass replans with its own host phases.
        assert [(weights, root is None) for weights, root, _ in passes] == [({"narrow"}, True)] * 2 + [(set(), False)] * 2
        assert passes[0][2] is passes[1][2] and passes[2][2] is passes[3][2] and passes[1][2] is not passes[2][2]
        assert deployment["calls"][1] == dict(placement="accelerator", context_index=1, launches_per_invocation=1, unit="mxu1")
    if with_gather:
        call = deployment["calls"][1]
        assert call["table_parameter"] == "table" and call["launches_per_invocation"] == 1
        plan = json.loads((out / "tiles/1/execution_plan.json").read_text())
        # At the same allocation offset, the two-slice attempt would bind the table past DDR.
        table_offset = plan["input_addresses"][0] - selection.geometry.input_base
        assert table_offset == 9344 and plan["input_payload_bytes"] == [512]
        assert table_offset + staging[0] - staging[1] == 12480 > window_bytes


def test_ddr_publication_raises_its_first_overflow(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from atlas_mlir_native import authored_application as app

    errors, refusals = [], iter([True, False, True, False])

    def publish(mixed, out, *, clock, runtime, tiles, host_root=None, host_phases=None, window_only=False):
        errors.append(app.DeviceWindowOverflow(f"{'dense' if host_root else 'packed'} attempt {len(errors)}"))
        raise errors[-1]

    selection = SimpleNamespace(exclude_largest=lambda tiles: next(refusals))
    selection.publication = lambda *args, **kwargs: SimpleNamespace(selection=selection)
    monkeypatch.setattr(app, "_packed_parameters", lambda *args: {"w"})
    monkeypatch.setattr(app, "_publish_application", publish)
    mixed = SimpleNamespace(adapter=SimpleNamespace(image_selection=selection))
    with pytest.raises(app.DeviceWindowOverflow) as raised:
        app.publish_application(mixed, None, tmp_path / "application", clock=1, binaries=None, runtime=None,
                                target_memory={})
    # Two packed and two dense attempts: the first overflow is reported, and the final one is in its context.
    assert len(errors) == 4 and raised.value is errors[0]
    chain, error = [], raised.value
    while error is not None:
        chain.append(error)
        error = error.__context__
    assert chain[-1] is errors[-1]


@pytest.mark.parametrize(("packed", "window_bytes", "staging", "launches"), [
    (False, 800_000, [[7296, 399360], [7296, 202752]], [1, 2]),
    (True, 744_000, [[4160, 7296, 399360], [4160, 7296, 202752], [4160, 4160, 202752],
                     [4160, 7296, 399360], [4160, 7296, 202752], [4160, 202752]], [2, 2, 1]),
])
def test_ddr_publication_refuses_a_vpu_stream_with_column_streams(tmp_path, monkeypatch, packed, window_bytes,
                                                                    staging, launches):
    import json
    import os
    from types import SimpleNamespace

    import numpy as np
    from m2m.ir.decompositions import _elementwise
    from merlin.contracts import load_design
    from xdsl.dialects.builtin import ArrayAttr, BFloat16Type, StringAttr, TensorType, i8, i32
    from xdsl.ir import Block

    from atlas_mlir.toolchain import bin_dir, data_root
    from atlas_mlir_native import authored_application as app
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.families import FAMILIES, vpu_implementation
    from atlas_mlir_native.soc import SOC
    from atlas_mlir_native.source_ops import QLinearOp, QuantizeActOp

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    if not design_path:
        pytest.skip("set MERLIN_OOT_DESIGN to the selected Atlas spec")
    design, binaries = load_design(design_path), bin_dir()
    base = SOC.memory_region("ddr").base
    capacity = TileABI.selected(design, binaries).input_base - base + window_bytes
    profile = dict(profile="test-ddr", agfi="test", profile_sha256="0" * 64, base=base,
                   capacity_bytes=capacity, evidence="synthetic test window")
    selection = ImageSelection(design, binaries, target_memory=profile)

    def literals(**values):
        return {"m2m.literal." + key: StringAttr(json.dumps(value)) for key, value in values.items()}

    bf16 = BFloat16Type()
    x, w, we = Block(arg_types=[TensorType(bf16, (1, 1)), TensorType(i8, (33, 1)), TensorType(i32, (33, 1))]).args
    pack = QuantizeActOp.build(operands=[x], result_types=[TensorType(i8, (1, 1)), TensorType(i32, ())],
                               attributes=literals(mode="static", reduce="tensor", rule="ref",
                                                   code_dtype="uint8", static_exp=-6))
    linear = QLinearOp.build(operands=[*pack.results, w, we, None], result_types=[TensorType(bf16, (1, 33))],
                             attributes=literals(out_dtype="bfloat16", weight_format="atlas_e4m3"))
    # 65 tiles: two indexed launches of 33, or one streamed launch with twice the staging.
    kind = TensorType(bf16, (65, 1024))
    lhs, rhs = Block(arg_types=[kind, kind]).args

    def compute(values, _):
        instruction = arith.AddfOp(*values)
        return [instruction], instruction.result

    (_, add), _ = _elementwise([lhs, rhs], kind, compute)
    add.attributes["prov.original_sites"] = ArrayAttr([StringAttr("add")])
    add.attributes["prov.aten"] = StringAttr("aten.add.Tensor")
    row = next(row for row in FAMILIES if row.name == "add")
    reads = ("codes", "exp", "w", "we")
    adapter = SimpleNamespace(
        image_selection=selection, inputs=(*reads[:2], "lhs", "rhs"), returns=("out", "sum"),
        slots=dict(zip((*reads, "out", "lhs", "rhs", "sum"), (*linear.operands, linear.result, lhs, rhs, add.results[0]),
                       strict=True)),
        constants=dict(w=np.zeros((33, 1), np.uint8), we=np.zeros((33, 1), np.int32)),
        nodes={"linear": linear, "add": add}, vpu_literal=lambda op: None,
        intrinsics={"linear": ("atlas.qlinear",), "add": (vpu_implementation(row),)})
    steps = [SimpleNamespace(target="device", inputs=reads, outputs=("out",), release=()),
             SimpleNamespace(target="device", inputs=("lhs", "rhs"), outputs=("sum",), release=())]
    mixed = SimpleNamespace(adapter=adapter, graph=SimpleNamespace(steps=steps, aliases={}, storage=lambda slot: slot),
                            program_sha256="test", manifest={"regions": [{"operations": ["linear"]}, {"operations": ["add"]}]})
    if packed:
        narrow, narrow_exp = Block(arg_types=[TensorType(i8, (16, 1)), TensorType(i32, (16, 1))]).args
        resident = QLinearOp.build(operands=[*pack.results, narrow, narrow_exp, None],
                                   result_types=[TensorType(bf16, (1, 16))],
                                   attributes=literals(out_dtype="bfloat16", weight_format="atlas_e4m3"))
        adapter.slots.update(narrow=narrow, narrow_exp=narrow_exp, narrow_out=resident.result)
        adapter.constants.update(narrow=np.zeros((16, 1), np.uint8), narrow_exp=np.zeros((16, 1), np.int32))
        adapter.returns += ("narrow_out",)
        adapter.nodes["resident"] = resident
        adapter.intrinsics["resident"] = ("atlas.qlinear",)
        steps.append(SimpleNamespace(target="device", inputs=(*reads[:2], "narrow", "narrow_exp"),
                                     outputs=("narrow_out",), release=()))
        mixed.manifest["regions"].append({"operations": ["resident"]})
        assert selection.allows(app._linear_phase, adapter, resident, "proof")
    layout, publish = app._layout, app._publish_application
    attempts, passes = [], []

    def record_layout(adapter, types, tiles, **kwargs):
        attempts.append(sorted(max(port["address"] + port["bytes"] - selection.geometry.input_base
                                   for port in ((outputs,) if isinstance(outputs, dict) else outputs))
                               for _, _, (_, outputs), _, _ in tiles.values()))
        return layout(adapter, types, tiles, **kwargs)

    def record_publish(*args, tiles, **kwargs):
        passes.append(set(tiles.packed_weights))
        return publish(*args, tiles=tiles, **kwargs)

    monkeypatch.setattr(app, "_layout", record_layout)
    monkeypatch.setattr(app, "_publish_application", record_publish)
    out = tmp_path / "application"
    app.publish_application(mixed, design, out, clock=1, binaries=binaries, runtime=data_root() / "runtime",
                            target_memory=profile)
    # Each pass first refuses the streamed add, the largest staging footprint, for its two indexed launches.
    assert attempts == staging
    deployment = json.loads((out / "deployment.json").read_text())
    assert deployment["window_required_bytes"] + deployment["window_image_reserve_bytes"] <= window_bytes
    assert [call["launches_per_invocation"] for call in deployment["calls"]] == launches
    assert deployment["calls"][1]["family"] == "add"
    # The packed pass runs out of refusals; the dense pass then refuses the same stream again.
    assert passes == ([{"narrow"}] * 3 + [set()] * 3 if packed else [set()] * 2)


@pytest.mark.parametrize("field", ["physical_weight_residency", "physical_partial_residency"])
def test_column_reduction_preserves_explicit_residency(tmp_path, field):
    import json

    from atlas_mlir_native.column_loop import column_program

    record = dict(physical_weight_residency=[], physical_partial_residency=[])
    record[field].append(dict(producer=0, consumer=1))
    (tmp_path / "compile.json").write_text(json.dumps(record))
    (tmp_path / "program.bin").write_bytes(b"original")
    assert column_program(None, tmp_path, 8, 2, False) == (b"original", tmp_path)


@pytest.mark.parametrize("rows, panels", [(1, 7), (3, 8)])
@pytest.mark.parametrize("unit", ["mxu0", "mxu1"])
def test_column_reduction_reuses_one_continuation_panel(tmp_path, rows, panels, unit):
    import struct
    from collections import Counter

    import numpy as np
    from merlin.contracts import isa

    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import run_program
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _column_image
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.column_loop import compact_columns
    from atlas_mlir_native.device_image import prove_instruction_budget
    from tools.check_delay_floors import check_image
    from tools.check_dma_ring import check_binary

    design = deployment_design(None)
    selection = ImageSelection(design, bin_dir(), mapping=f"{unit}_matmul")
    _, build = _column_image(selection.candidates, panels, "scale", 1, 3, rows)
    image, (inputs, outputs), _, _, lowered = build(tmp_path)
    original = (tmp_path / "compiled/program.bin").read_bytes()
    assert len(image) < len(original)
    source = (tmp_path / "compiled/virtual.mlir").read_text()
    irregular = source.replace("arith.constant 2048 : i32", "arith.constant 2080 : i32", 1)
    assert irregular != source and compact_columns(irregular, panels, rows) is None
    counts = Counter(isa.decode(design.isa["instructions"], word)[0] for word, in struct.iter_unpack("<I", image))
    assert counts[f"VMATMUL_{unit.upper()}"] == counts[f"VMATMUL_ACC_{unit.upper()}"] == rows
    assert check_binary(image)["status"] == "PASS"
    assert not check_image(design, image)
    prove_instruction_budget(lowered, bin_dir())

    rng = np.random.default_rng(17)
    data = b"".join(b"\x80\x3f" * 32 if p["layout"] == "channels" else
                    rng.integers(0x30, 0x42, p["bytes"], dtype=np.uint8).tobytes() for p in inputs)

    def execute(raw):
        run = run_program(raw, dram=[(inputs[0]["address"], data)], interlocked=True,
                          dump_dram=[(outputs[0]["address"], sum(p["bytes"] for p in outputs))])
        assert run.halted and run.halt in ("ecall", "ebreak") and any(run.dram[0])
        return run.dram, [(e["op"], e["mem"], e["addr"], e["vmem"], e["bytes"]) for e in run.dma]

    assert execute(image) == execute(original)


def test_column_streams_load_their_own_sides_and_match_single_tiles(tmp_path):
    import ctypes as ct
    from hashlib import sha256
    import os
    import subprocess
    from types import SimpleNamespace

    import numpy as np
    from merlin.contracts import load_design

    from atlas_mlir.toolchain import bin_dir, data_root
    from atlas_mlir.torchao import activate
    from atlas_mlir_native.authored_application import (
        _column_image, _column_linear, _column_streams, _linear, _row_tiles, _tile_source, _tiles)
    from atlas_mlir_native.authored_images import ImageSelection, ImageTiles
    from tools.check_delay_floors import check_image
    from tools.run_model_images import EXACT, bind

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    if not design_path:
        pytest.skip("set MERLIN_OOT_DESIGN to the selected Atlas spec")
    design = load_design(design_path)
    root = data_root()
    bind(EXACT, root)
    from penguin_runtime import PenguinFunctionalRuntime

    selection = ImageSelection(design, bin_dir())
    geometry = selection.geometry
    # Three row tiles with a ragged last tile, seven column slices with a
    # ragged last slice, and a ragged K tail. Row batches of two and one tile
    # stream three, three, and one column slices, each with its own scale and bias.
    m, n, k = 2 * 32 + 9, 6 * 32 + 7, 8 * 32 - 5
    panels, width, row_count = 8, 3, 2
    streamed = ImageTiles(selection, building=True)
    assert _column_streams(streamed, k, bias=True, col_tiles=7, row_sizes=[2, 1])[0] == 7
    admitted = {(size, rows): _column_image(streamed, panels, "bias", 3, size, rows)
                for size in (3,) for rows in (2, 1)}
    admitted.update({(1, rows): _row_tiles(streamed, panels, "bias", (3,), rows)[3] for rows in (2, 1)})
    used = [(min(width, 7 - first), min(row_count, 3 - row)) for first in range(0, 7, width)
            for row in range(0, 3, row_count)]
    images_by_use = {use: streamed.image(*admitted[use])[0] for use in dict.fromkeys(used)}
    inputs, outputs = streamed[admitted[3, 2][0]][2]
    assert len(inputs) == 2 * panels + 3 * (panels + 2) and len(outputs) == 3 * 2
    frame = inputs[3 * panels + 2]["address"] - inputs[2 * panels]["address"]
    assert [p["address"] - inputs[0]["address"] for p in inputs if p["layout"] == "channels"] == [
        3 * panels * 1024 + tile * frame + side * 64 for tile in range(3) for side in range(2)]

    single_tiles = ImageTiles(selection, building=True)
    selected = _tiles(single_tiles, k, bias=True, first_masks=(3, 0))

    def library(name, tiles, linear):
        _, images, ports, vpu, residency = zip(*tiles.values(), strict=True)
        plans = {}
        for raw, (inputs, outputs), sides in zip(images, ports, residency, strict=True):
            assert not check_image(design, raw)
            outputs = (outputs,) if isinstance(outputs, dict) else outputs
            plans[sha256(raw).hexdigest()] = dict(
                input_addresses=[p["address"] for p in inputs], input_payload_bytes=[p["bytes"] for p in inputs],
                output_addresses=[outputs[0]["address"]], resident_vmem=sides,
                output_bytes=outputs[-1]["address"] + outputs[-1]["bytes"] - outputs[0]["address"])
        source = tmp_path / f"{name}.c"
        source.write_text('#include "atlas_host.h"\n#include <string.h>\n'
                          + _tile_source(geometry, images, ports, vpu, residency, tiles) + linear + '''
int run(atlas_host_read32 read32, atlas_host_write32 write32, atlas_tile_write write,
        atlas_tile_read read, const void *const *inputs, void *const *outputs) {
  atlas_host host;
  atlas_host_map map = {0x20000, 0x40000, 0x20000};
  atlas_host_mmio mmio = {read32, write32, 0};
  atlas_host_memory memory = {1, 0, 0};
  atlas_authored_context ctx = {.host = &host, .io = {write, read, 0}, .polls = 16};
  int status = atlas_host_init(&host, map, mmio, memory);
  return status ? status : phase(&ctx, inputs, outputs);
}
''')
        shared = source.with_suffix(".so")
        subprocess.run(["cc", "-shared", "-fPIC", "-I", root / "runtime", source,
                        root / "runtime/atlas_host.c", "-o", shared], check=True)
        return ct.CDLL(str(shared)).run, list(images), plans

    shape, linear = (m, n, k, None), SimpleNamespace(bias=True)
    columns = library("columns", streamed, _column_linear(geometry, shape, linear, True, "phase", widen=False,
                                                          width=width, row_count=row_count, images=images_by_use))
    reference = library("single", single_tiles, _linear(geometry, shape, linear, selected, True, "phase"))

    rng = np.random.default_rng(11)
    codes = np.array([0] + [c for c in range(256) if 8 <= c & 0x7f < 127], dtype=np.uint8)
    lhs = rng.choice(codes, (m, k)).astype(np.uint8)
    rhs = rng.choice(codes, (n, k)).astype(np.uint8)
    # A sign-only difference between channels of different column slices.
    rhs[100, :] = rhs[0, :] ^ 0x80
    rhs[100, rhs[0, :] == 0] = 0
    activation_exp = np.array(-9, dtype=np.int32)
    exponent = (np.arange(n, dtype=np.int32) // 2 % 3 - 1).reshape(n, 1)
    exponent[100] = exponent[0]
    bias = (np.arange(n, dtype=np.uint16) * 0x0101 % 0x3f00).astype("<u2")
    bias[0] = bias[100] = 0

    def execute(entry, values, weights):
        run, images, plans = entry
        deployment = dict(provider={}, calls=[dict(launches_per_invocation=0)])
        runtime = PenguinFunctionalRuntime(root, None, images, tmp_path / f"run-{len(os.listdir(tmp_path))}",
                                           image_plans=plans, memory_base=geometry.input_base,
                                           memory_bytes=1 << 20, trace_payloads=False, deployment=deployment)
        run.argtypes = [*map(type, runtime.callbacks), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
        result = np.zeros((m, n), dtype="<u2")
        args = (ct.c_void_p * 5)(*(x.ctypes.data for x in (values, activation_exp, weights, exponent, bias)))
        assert run(*runtime.callbacks, args, (ct.c_void_p * 1)(result.ctypes.data)) == 0, runtime.errors
        return result, runtime.finish()

    expected, single_record = execute(reference, lhs, rhs)
    actual, columns_record = execute(columns, lhs, rhs)
    np.testing.assert_array_equal(actual, expected)
    activate()
    import torch
    from scripts.tile_flow.hw_fixtures import contraction_nt

    torchao = contraction_nt(torch.from_numpy(lhs), torch.from_numpy(activation_exp), torch.from_numpy(rhs),
                             torch.from_numpy(exponent), "mxu1", torch.from_numpy(bias.view("<i2")).view(torch.bfloat16),
                             compile=False)
    np.testing.assert_array_equal(actual, torchao.numpy().astype("<u2"))
    assert np.count_nonzero(expected) > m * n // 2
    nonzero = expected[:, 0] != 0
    np.testing.assert_array_equal(expected[nonzero, 100], expected[nonzero, 0] ^ 0x8000)
    assert len(single_record["launches"]) == 7 * 3 and len(columns_record["launches"]) == 3 * 2

    # One-byte changes in a weight row of the fourth slice and in one
    # activation row change exactly that channel and that row on both paths.
    # The new code (4.0 or 8.0) is far from the old one, so BF16 rounding keeps the change.
    for values, weights, axis, index in ((lhs, rhs.copy(), 0, 100), (lhs.copy(), rhs, 1, 40)):
        changed_values = values if axis else weights
        row = 40 if axis else 100
        changed_values[row, 7] = 0x48 if changed_values[row, 7] != 0x48 else 0x50
        changed, _ = execute(columns, values, weights)
        reference_changed, _ = execute(reference, values, weights)
        np.testing.assert_array_equal(changed, reference_changed)
        assert {int(i) for i in np.nonzero((changed != actual).any(axis=axis))[0]} == {index}



@pytest.mark.parametrize("available, launches, kinds, fits", [
    (400_000, [(1, 1, 2), (1, 2, 2), (1, 2, 2), (1, 2, 3)], ["vpu", "attention", "attention"], True),
    (300_000, [(1, 2, 2), (1, 2, 3), (2, 2, 3)], ["attention", "column"], False)])
def test_ddr_publication_downshifts_column_pv_and_vpu_streams_largest_first(tmp_path, monkeypatch, available,
                                                                            launches, kinds, fits):
    import json
    import os
    from types import SimpleNamespace

    import numpy as np
    from m2m.ir.decompositions import _elementwise
    from merlin.contracts import load_design
    from xdsl.dialects.builtin import ArrayAttr, BFloat16Type, StringAttr, TensorType, f32, i8, i32
    from xdsl.ir import Block

    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native import authored_application as app
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.families import FAMILIES
    from atlas_mlir_native.soc import SOC
    from atlas_mlir_native.source_ops import PVMatmulOp, QLinearOp, QuantizeActOp

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    if not design_path:
        pytest.skip("set MERLIN_OOT_DESIGN to the selected Atlas spec")
    design = load_design(design_path)
    base = ImageSelection(design, bin_dir()).geometry.input_base
    ddr = SOC.memory_region("ddr").base
    profile = dict(profile="review", agfi="review", profile_sha256="0" * 64, base=ddr,
                   capacity_bytes=base - ddr + available, evidence="synthetic capacity regression")
    selection = ImageSelection(design, bin_dir(), target_memory=profile)

    def literals(**values):
        return {"m2m.literal." + key: StringAttr(json.dumps(value)) for key, value in values.items()}

    # Eight 32-panel PV tiles share one scale, the contraction has two 32-column slices, and the add has 65 tiles.
    pv = PVMatmulOp.build(operands=Block(arg_types=[TensorType(i8, (1, 256, 1024)), TensorType(i32, ()),
                                                    TensorType(i8, (1, 32, 1024)), TensorType(i32, ())]).args,
                          result_types=[TensorType(f32, (1, 256, 32))], attributes=literals(pop_shift=0))
    bf16 = BFloat16Type()
    x, w, we = Block(arg_types=[TensorType(bf16, (1, 1)), TensorType(i8, (33, 1)), TensorType(i32, (33, 1))]).args
    pack = QuantizeActOp.build(operands=[x], result_types=[TensorType(i8, (1, 1)), TensorType(i32, ())],
                               attributes=literals(mode="static", reduce="tensor", rule="ref",
                                                   code_dtype="uint8", static_exp=-6))
    linear = QLinearOp.build(operands=[*pack.results, w, we, None], result_types=[TensorType(bf16, (1, 33))],
                             attributes=literals(out_dtype="bfloat16", weight_format="atlas_e4m3"))
    kind = TensorType(bf16, (65, 1024))

    def compute(values, _):
        instruction = arith.AddfOp(*values)
        return [instruction], instruction.result

    (_, add), _ = _elementwise(list(Block(arg_types=[kind, kind]).args), kind, compute)
    row = next(row for row in FAMILIES if row.name == "add")
    reads = ("codes", "exp", "w", "we")
    adapter = SimpleNamespace(slots=dict(zip(reads, linear.operands, strict=True)),
                              constants=dict(w=np.zeros((33, 1), np.uint8), we=np.zeros((33, 1), np.int32)))
    assert selection.allows(app._attention_phase, adapter, pv, "proof")
    assert selection.allows(app._linear_phase, adapter, linear, "proof")
    attempts, errors = [], []

    def publish(mixed, out, *, clock, runtime, tiles, host_root=None, host_phases=None, window_only=False):
        _, columns = app._linear_phase(tiles, adapter, linear, "atlas_phase_0")
        _, adds, _ = app._vpu_phase(tiles, row, add, "atlas_phase_1", operand_maps=((0, 1), (0, 1)))
        _, attention = app._attention_phase(tiles, adapter, pv, "atlas_phase_2")
        attempts.append((len(columns), len(adds), len(attention)))
        try:
            app._layout(SimpleNamespace(inputs=[], returns=[], constants={}), {}, tiles,
                        sequences=[columns, adds, attention], clock=100_000_000, workspace_bytes=131_072, calls=[])
        except app.DeviceWindowOverflow as error:
            errors.append(error)
            raise

    exclude, refused = selection.exclude_largest, []

    def record_exclusion(tiles):
        before = set(tiles.layout_refusals)
        if not exclude(tiles):
            return False
        key, = set(tiles.layout_refusals) - before
        _, _, (_, outputs), _, _ = tiles[key]
        outputs = (outputs,) if isinstance(outputs, dict) else outputs
        kind = ("column" if isinstance(key, app._ColumnKey) else "vpu" if isinstance(key, app._VpuStreamKey)
                else "attention")
        refused.append((kind, max(port["address"] + port["bytes"] for port in outputs) - base))
        return True

    monkeypatch.setattr(selection, "exclude_largest", record_exclusion)
    monkeypatch.setattr(app, "_packed_parameters", lambda *args: set())
    monkeypatch.setattr(app, "_publish_application", publish)
    mixed = SimpleNamespace(adapter=SimpleNamespace(image_selection=selection))
    def publication():
        app.publish_application(mixed, design, tmp_path / "application", clock=1, binaries=bin_dir(),
                                runtime=None, target_memory=profile)

    if fits:
        publication()
    else:
        with pytest.raises(app.DeviceWindowOverflow) as raised:
            publication()
    # Each retry refuses the largest remaining layout-optional footprint, whichever stream owns it.
    assert attempts == launches and [kind for kind, _ in refused] == kinds
    assert [size for _, size in refused] == sorted((size for _, size in refused), reverse=True)
    assert len(errors) == len(launches) - fits
    if not fits:
        # The first overflow is reported, with the last failure kept as its context.
        chain, error = [], raised.value
        while error is not None:
            chain.append(error)
            error = error.__context__
        assert raised.value is errors[0] and chain[-1] is errors[-1]


def test_same_count_streams_keep_the_indexed_layout_refusals(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    from m2m.ir.decompositions import _elementwise
    from merlin.contracts import load_design
    from xdsl.dialects.builtin import BFloat16Type, TensorType
    from xdsl.ir import Block

    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native import authored_application as app
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.families import FAMILIES
    from atlas_mlir_native.soc import SOC

    design = load_design(os.environ["MERLIN_OOT_DESIGN"])
    base = ImageSelection(design, bin_dir()).geometry.input_base
    ddr = SOC.memory_region("ddr").base
    bf16 = BFloat16Type()
    norm_row, add_row = (next(row for row in FAMILIES if row.name == name) for name in ("layer_norm", "add"))
    x = SimpleNamespace(type=TensorType(bf16, (130, 720)))
    norm = SimpleNamespace(results=[x])
    kind = TensorType(bf16, (40, 1024))

    def compute(values, _):
        instruction = arith.AddfOp(*values)
        return [instruction], instruction.result

    (_, add), _ = _elementwise(list(Block(arg_types=[kind, kind]).args), kind, compute)

    def plan(tiles):
        _, norms, norm_dma = app._staged_phase(tiles, (norm_row, None, (x,), 720, 1), norm, "atlas_phase_0")
        _, adds, add_dma = app._vpu_phase(tiles, add_row, add, "atlas_phase_1", operand_maps=((0, 1), (0, 1)))
        deployment = app._layout(SimpleNamespace(inputs=[], returns=[], constants={}), {}, tiles,
                                 sequences=[norms, adds], clock=100_000_000, workspace_bytes=4096, calls=[])[0]
        need = deployment["window_required_bytes"] + deployment["window_image_reserve_bytes"]
        assert tiles.bounds == {key: tiles.selection.bounds[key] for key in tiles}
        return (len(norms), len(adds), norm_dma, add_dma), need, set(tiles.same_count_streams)

    def selection_for(available):
        profile = dict(profile="review", agfi="review", profile_sha256="0" * 64, base=ddr,
                       capacity_bytes=base - ddr + available, evidence="synthetic capacity regression")
        return ImageSelection(design, bin_dir(), target_memory=profile), profile

    wide, profile = selection_for(1 << 24)
    measured = {}
    for same_count in (False, True):
        tiles = wide.publication(design, bin_dir(), onchip=False, target_memory=profile)
        tiles.same_count = same_count
        measured[same_count] = plan(tiles)
    (launches, indexed_need, _), (tied_launches, tied_need, streams) = measured[False], measured[True]
    # The saved image words alone would let the one-launch LayerNorm stream fit.
    assert launches == tied_launches == (1, 1, 130 * 8 * 2048, 40 * 3 * 2048)
    assert streams == {app._VpuStreamKey(("vpu-stream", add_row.name, add_row.sequence), 40)}
    assert tied_need < indexed_need
    near, profile = selection_for(tied_need)
    final = []

    def publish(mixed, out, *, clock, runtime, tiles, host_root=None, host_phases=None, window_only=False):
        result, _, _ = plan(tiles)
        stream, = streams
        indexed = (add_row.name, 40, add_row.sequence)
        chosen, other = (stream, indexed) if tiles.same_count else (indexed, stream)
        assert chosen in tiles and other not in tiles
        assert tiles[chosen][1] == near._images[chosen][0]
        assert len(near._images[stream][0]) < len(near._images[indexed][0])
        assert tiles.bounds[chosen] == near.bounds[chosen] > 0
        assert near.bounds[stream] != near.bounds[indexed]
        final.append((result, window_only, tiles.same_count, set(tiles.layout_refusals)))

    monkeypatch.setattr(app, "_packed_parameters", lambda *args: set())
    monkeypatch.setattr(app, "_publish_application", publish)
    mixed = SimpleNamespace(adapter=SimpleNamespace(image_selection=near))
    expected = (2, 1, 2 * (65 * 2 + 6) * 2048, 40 * 3 * 2048)
    refused = {app._VpuStreamKey(("staged-stream", norm_row, 720), 130)}
    for only in (True, False):
        final.clear()
        app.publish_application(mixed, design, tmp_path / "application", clock=1, binaries=bin_dir(),
                                runtime=None, target_memory=profile, window_only=only)
        assert final == [(expected, only, compact, refused) for compact in ([False] if only else [False, True])]



@pytest.mark.parametrize("onchip, cap, refused, prefer, expected", [
    (True, 20, (), True, None), (False, 20, (), False, 20), (False, 4, (), False, None), (False, 4, (), True, 4),
    (False, 40, (32,), False, 14), (False, 40, (9,), False, None), (False, 40, (9,), True, 4),
    (False, 40, (7,), True, None)])
def test_ddr_vpu_count_proves_candidates_and_keeps_window_on_refusal(onchip, cap, refused, prefer, expected):
    from types import SimpleNamespace
    from atlas_mlir_native.authored_application import _ColumnKey, _VpuStreamKey, _ddr_vpu_count

    tried = []

    def admits(key, build, *, layout_optional=False):
        assert layout_optional and key.family == ("stream",)
        tried.append(key.count)
        return key.count <= cap

    # A linked-layout refusal halves the bound of its own family only.
    refusals = {_VpuStreamKey(("stream",), size) for size in refused} | {
        _VpuStreamKey(("other",), 4), _ColumnKey(2, False, "scale", 1, 2, 1), ("stream", 4)}
    tiles = SimpleNamespace(selection=SimpleNamespace(onchip=onchip), admits=admits, layout_refusals=refusals,
                            same_count=True, same_count_streams=set())
    plan = _ddr_vpu_count(tiles, 40, 4, ("stream",), lambda size: (_VpuStreamKey(("stream",), size), None),
                          lambda key, build: prefer)
    assert (None if plan is None else plan[0]) == expected
    assert tried[:1] == ([] if onchip or refused == (7,) else [4] if refused == (9,) else [8])


def test_fp32_phase_grows_only_when_ddr_vpu_count_saves_a_launch():
    from dataclasses import replace
    from types import SimpleNamespace

    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native import authored_application as app
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.families import FP32_ADD

    selection = ImageSelection(deployment_design(None), bin_dir())
    selection.geometry = replace(selection.geometry, input_slots=4)
    tiles = selection.candidates
    for index, count in enumerate((2, 3)):
        value = SimpleNamespace(type=builtin.TensorType(builtin.f32, (count, 512)))
        op = SimpleNamespace(inputs=[value, value], results=[value])
        _, launches, dma = app._fp32_phase(tiles, (FP32_ADD, ((0, 1), (0, 1))), op, "phase")
        assert launches == [index] and dma == count * 3 * 2048 + 32
    stream = app._VpuStreamKey(("fp32-stream", FP32_ADD.name, (4, 4), 4), 3)
    assert list(tiles) == [(FP32_ADD.name, 2, (4, 4), 4), stream]
    assert tiles.layout_streams == {stream} and not tiles.same_count_streams


def test_smaller_staged_tie_loses_on_repeated_mask_dma():
    from types import SimpleNamespace

    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native import authored_application as app
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.families import FAMILIES

    selection = ImageSelection(deployment_design(None), bin_dir())
    tiles = selection.candidates
    row = next(r for r in FAMILIES if r.name == "layer_norm")
    value = SimpleNamespace(type=builtin.TensorType(builtin.bf16, (8, 720)))
    _, launches, dma = app._staged_phase(tiles, (row, None, (value,), 720, 1),
                                        SimpleNamespace(results=[value]), "phase")
    key = app._VpuStreamKey(("staged-stream", row, 720), 8)
    stream, ports, *_ = selection._images[key]
    (chosen, (_, indexed, indexed_ports, _, _)), = tiles.items()
    assert chosen == (row, 720, 8) and launches == [0]
    assert len(stream) < len(indexed)
    assert app._staged_dma_bytes(ports, 8) > dma == app._staged_dma_bytes(indexed_ports)
    assert not tiles.same_count_streams
