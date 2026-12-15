from dataclasses import replace
from hashlib import sha256
import ctypes
import math

import numpy as np
import pytest

from atlas_mlir.deploy_authored import deployment_design
from atlas_mlir.exactness.check_model import _table_schedule
from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
from atlas_mlir.toolchain import bin_dir
from atlas_mlir_native.authored_images import ImageSelection
from atlas_mlir_native.guarded_tables import packed_rows, scaled_words
from atlas_mlir_native.reference_eval.device import bf16_bits, pack_bf16
from atlas_mlir_native.table_device import Table, table_phase, virtual_table


def table(rows, width, data, exponent=None):
    return Table(rows, width, data, sha256(data).hexdigest(), exponent)


def image(plan):
    selection = ImageSelection(deployment_design(None), bin_dir())
    source, launches, traffic = table_phase(selection.candidates, plan, "lookup")
    assert launches == [0]
    _, program, (reads, writes), _, _ = next(iter(selection.candidates.values()))
    return program, reads, writes, traffic


def execute(compiled, operands, directory):
    program, reads, writes, _ = compiled
    if any(len(data) != port["bytes"] for data, port in zip(operands, reads, strict=True)):
        raise ValueError("short physical input")
    run = run_program(program, binary=penguin_identity()["binary"], scratch=directory, interlocked=True,
                      dram=[(p["address"], raw) for p, raw in zip(reads, operands, strict=True)],
                      dump_dram=[(p["address"], p["bytes"]) for p in writes])
    assert run.halted and run.halt == "ecall"
    return run


def test_private_slot_and_outputs(tmp_path):
    data = np.random.default_rng(9).integers(0, 256, (100, 256), dtype="u1").tobytes()
    plan = table(100, 256, data, -8)
    compiled = image(plan)
    _, reads, writes, traffic = compiled
    assert reads[0]["bytes"] == 32 and traffic == 608
    assert [p["bytes"] for p in writes] == [256, 32, 32]
    ports = reads + list(writes)
    assert all(p["address"] % 32 == 0 for p in ports)
    assert all(a["address"] + a["bytes"] <= b["address"] for a, b in zip(ports, ports[1:]))
    outputs = []
    for index in (0, 99, 98):
        run = execute(compiled, [index.to_bytes(32, "little"), data], tmp_path)
        assert run.dram == [data[index*256:(index+1)*256], b"\xf8\xff\xff\xff" + bytes(28), bytes(32)]
        outputs.append(run.dram[0])
        assert sum(row["bytes"] for row in run.dma) == traffic
    assert outputs[1] != outputs[2]
    for index in (-1, 100, 2**32 + 1):
        run = execute(compiled, [index.to_bytes(8, "little", signed=True) + bytes(24), data], tmp_path)
        assert int.from_bytes(run.dram[-1], "little") == 1
        assert [(r["op"], r["bytes"]) for r in run.dma] == [("load", 32), ("store", 32)]
    with pytest.raises(ValueError, match="short"):
        execute(compiled, [bytes(7), data], tmp_path)
    with pytest.raises(ValueError, match="digest"):
        virtual_table(replace(plan, data=bytes(len(data))), 0)


def test_refused_budget(monkeypatch):
    from atlas_mlir_native import limits

    monkeypatch.setattr(limits, "DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT", 1)
    selection = ImageSelection(deployment_design(None), bin_dir())
    assert not selection.allows(table_phase, table(4, 32, bytes(128), -1), "proof")
    assert not selection.candidates


def test_all_scaled_words(tmp_path):
    lut = np.arange(-128, 128, dtype=np.float32)
    lut[:2] = [-0., 0.]
    scales = np.arange(-20, 0, 2, dtype=np.int32)
    words = scaled_words(lut, scales)
    expected = np.array([[np.float32(math.ldexp(float(v), int(e))) for v in lut] for e in scales])
    np.testing.assert_array_equal(words, expected.view(np.uint32) >> 16)
    assert words.size == 2560 and (words[:, 0] == 32768).all() and not words[:, 1].any()
    plan = table(16, 1024, lut.tobytes())
    compiled = image(plan)
    rows = np.arange(16) % 10
    operands = [bytes(range(256)) * 64, scales[rows].tobytes(), plan.data]
    positive = execute(compiled, operands, tmp_path)
    assert positive.dram == [np.tile(words[rows], (1, 4)).tobytes(), bytes(32)]
    assert sum(row["bytes"] for row in positive.dma) == compiled[3]
    operands[0] = b"\x02" + operands[0][1:]
    mutated = execute(compiled, operands, tmp_path)
    assert mutated.dram[0] == words[0, 2].tobytes() + positive.dram[0][2:]
    assert mutated.dram != positive.dram


@pytest.mark.parametrize("invalid", [0x3f800001, 0x7f800000, 0x7fc00000, 0x00800000, 0x00010000])
def test_refuse_one_unproved_entry(invalid):
    lut = np.ones(256, dtype=np.float32)
    lut.view(np.uint32)[255] = invalid
    with pytest.raises(ValueError):
        scaled_words(lut, np.array([-1], dtype=np.int32))


def test_recompute_all_rows_in_order():
    class Supplier:
        def call_bits(self, name, word):
            x = np.uint32(word).view(np.float32)
            return int(np.float32(getattr(math, name[:-1])(x)).view(np.uint32))

    positions = np.arange(16, dtype=np.int64)
    actual = packed_rows(positions, -0.125, -8, 100, Supplier())
    angles = np.arange(100, dtype=np.float32)[:, None] * np.exp(positions * -0.125).astype(np.float32)
    expected = np.concatenate([np.sin(angles), np.cos(angles)], axis=1)
    assert actual == pack_bf16(bf16_bits(expected), 119).tobytes()


def test_replay_uses_full_input_word():
    scalar = ctypes.c_int64()
    dep = dict(inputs=[dict(id="x", bytes=8, address=ctypes.addressof(scalar))],
               calls=[dict(launches_per_invocation=1)] * 2,
               provider=dict(images=[dict(sha256=name) for name in ("a", "b", "hit")]),
               incumbent_images=[[0], [1]],
               guarded_tables=[dict(first=0, last=1, images=[2], bound_inputs=["x"],
                                    proof=dict(guard=dict(extent=100)))])
    for scalar.value in (0, 99, -1, 100, 2**32 + 1):
        _, order = _table_schedule(dep)
        assert order == (["hit"] if 0 <= scalar.value < 100 else ["a", "b"])
    dep["inputs"][0]["bytes"] = 7
    with pytest.raises(AssertionError, match="scalar"):
        _table_schedule(dep)


def test_scaled_selection_and_stale_domain():
    from types import SimpleNamespace

    from merlin.runtime.graph import assemble_regions
    from atlas_mlir_native.guarded_tables import bind, select
    from atlas_mlir_native.reference_eval.gather_rows import LiveGather

    class Op:
        def __init__(self, shape, element):
            typ = SimpleNamespace(get_shape=lambda: shape, element_type=element)
            self.results = [SimpleNamespace(type=typ)]

    declarations = [
        ("live_gather", ["ids", "s"], "powers", (8, 1), "i32"),
        ("live_gather", ["ids", "w"], "codes", (8, 1024), "i8"),
        ("vpu.u8_to_i64", ["codes"], "indices", (8, 1024), "i64"),
        ("live_gather", ["indices", "lut"], "decoded", (8, 1024), "f32"),
        ("vpu.fp32_integral_exp2", ["powers"], "factor", (8, 1), "f32"),
        ("vpu.fp32_mul", ["decoded", "factor"], "output", (8, 1024), "bf16"),
    ]
    nodes = {key: Op(shape, dtype) for _, _, key, shape, dtype in declarations}
    commands = [dict(key=key, target="device", op=name, reads=inputs, writes=[key])
                for name, inputs, key, _, _ in declarations]
    program = dict(instructions=commands, regions=assemble_regions(commands, ["output"]), returns=["output"])
    constants = dict(s=np.ones((16, 1), np.int32), w=np.zeros((16, 1024), np.uint8), lut=np.ones(256, np.float32))
    adapter = SimpleNamespace(nodes=nodes, constants=constants,
                              gathers={nodes[k]: (None, None, plan) for k, plan in (
                                  ("powers", LiveGather(16, 4, 8, False)), ("codes", LiveGather(16, 1024, 8, False)),
                                  ("decoded", LiveGather(256, 4, 8192, True)))},
                              fp32_binaries={nodes["output"]: (None, ((0, 1), (0, None)))},
                              image_selection=SimpleNamespace(onchip=False, allows=lambda *a: True))
    selected, = select(adapter, program)
    assert selected["inputs"] == ["codes", "powers", "lut"] and selected["outputs"] == ["output"]
    mixed = SimpleNamespace(adapter=adapter, manifest=dict(program, guarded_tables=[selected]))
    constants["s"][0, 0] = -127
    with pytest.raises(ValueError, match="source changed"):
        bind(mixed, None, {}, [])
    assert select(adapter, program) == []
    constants["s"][0, 0] = 1
    program["returns"].append("indices")
    assert select(adapter, program) == []
    program["returns"].pop()
    commands[-1]["reads"].reverse()
    assert select(adapter, program) == []
    commands[-1]["reads"].reverse()
    adapter.fp32_binaries[nodes["output"]] = (None, ((0, 1), (None, 1)))
    assert select(adapter, program) == []


@pytest.mark.parametrize("fault", ["expf", "cosf", "pack"])
def test_reject_shared_table_error(monkeypatch, fault):
    from atlas_mlir_native.reference_eval import device

    class Supplier:
        def call_bits(self, name, word):
            x = np.uint32(word).view(np.float32)
            value = getattr(math, name[:-1])(x)
            if name == fault and (name == "expf" or x == 99):
                value = 0.
            return int(np.float32(value).view(np.uint32))

    def broken_pack(*args, **kwargs):
        result = pack_bf16(*args, **kwargs)
        result[..., -1] ^= 1
        return result

    if fault == "pack":
        monkeypatch.setattr(device, "pack_bf16", broken_pack)
    with pytest.raises(ValueError, match="table row"):
        packed_rows(np.arange(16, dtype=np.int64), -0.125, -8, 100, Supplier())


def test_silu_round_after_activation(tmp_path):
    from merlin.runtime.host_math_supplier import HostMath
    from atlas_mlir.deployment_stages import _host_math
    from atlas_mlir_native.silu_table import transitions

    supplier = HostMath(_host_math(tmp_path)["build_dir"])
    bias = np.array([0xbcec0000], dtype="<u4").view("<f4")
    x = np.uint32(0xc11f0000).view(np.float32) + bias[0]
    assert x.view(np.uint32) == 0xc11f7600
    early = np.float32(-9.9375)
    assert bf16_bits(x) == early.view(np.uint32) >> 16
    wrong = early / (np.float32(1) + np.float32(supplier.call("expf", -early)))
    assert pack_bf16(bf16_bits(wrong), 122) == 0x88
    keys, codes = transitions(bias, -5, supplier)
    assert codes[np.searchsorted(keys, ~x.view(np.uint32), side="right") - 1] == 0
    data = keys.tobytes() + codes.tobytes()
    samples = np.concatenate((keys, keys[1:] - 1, keys + 1))
    words = np.where(samples >> 31, samples ^ np.uint32(0x80000000), ~samples)
    words = np.r_[words, np.array([0, 0x80000000, 0xc11f7600], np.uint32)]
    expected = codes[np.searchsorted(keys, samples, side="right") - 1].tobytes() + bytes(3)
    plan = replace(table(1, words.size, data, -5), entries=keys.size)
    compiled = image(plan)
    _, reads, _, traffic = compiled
    operands = [raw.ljust(port["bytes"], b"\0") for raw, port in zip((words.tobytes(), data), reads)]
    run = execute(compiled, operands, tmp_path)
    assert run.dram[0][:words.size] == expected
    assert run.dram[1] == (-5).to_bytes(4, "little", signed=True) + bytes(28)
    assert run.dram[2] == bytes(32)
    assert sum(row["bytes"] for row in run.dma) == traffic
    for word in (0x7f800000, 0xff800000, 0x7fc00001):
        operands[0] = word.to_bytes(4, "little") + operands[0][4:]
        assert execute(compiled, operands, tmp_path).dram[2][0] == 1


def test_silu_private_static_pack():
    from types import SimpleNamespace

    from m2m.ir.text import parse_module
    from merlin.runtime.graph import assemble_regions
    from xdsl.dialects.builtin import FloatAttr, StringAttr, f32
    from atlas_mlir_native.guarded_tables import bind, select
    from atlas_mlir_native.mixed_authored import AuthoredSource, _fp32_binary_match

    module = parse_module(r"""
    builtin.module {
      func.func @pack(%c0: tensor<32xi8>, %e0: tensor<i32>, %w: tensor<32x32xi8>,
                      %ew: tensor<i32>, %bias: tensor<32xf32>) -> (tensor<32xi8>, tensor<i32>) {
        %x = "atlas.qlinear"(%c0, %e0, %w, %ew) {code_dtype = "uint8", exponent_dtype = "int32",
          weight_format = "atlas_e4m3"} : (tensor<32xi8>, tensor<i32>, tensor<32x32xi8>, tensor<i32>) -> tensor<32xf32>
        %out = tensor.empty() : tensor<32xf32>
        %s = "linalg.generic"(%x, %bias, %out) <{
          indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
          iterator_types = [#linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
        ^bb0(%l: f32, %r: f32, %dst: f32):
          %add = arith.addf %l, %r : f32
          "linalg.yield"(%add) : (f32) -> ()
        }) {prov.original_sites = ["sum"], prov.aten = "aten.add.Tensor"}
          : (tensor<32xf32>, tensor<32xf32>, tensor<32xf32>) -> tensor<32xf32>
        %e = tensor.empty() : tensor<32xf32>
        %a = "linalg.generic"(%s, %e) <{
          indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
          iterator_types = [#linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
        ^bb0(%v: f32, %unused: f32):
          %one = arith.constant 1.0 : f32
          %neg = arith.negf %v : f32
          %exp = math.exp %neg : f32
          %den = arith.addf %one, %exp : f32
          %y = arith.divf %v, %den : f32
          "linalg.yield"(%y) : (f32) -> ()
        }) {prov.original_sites = ["act"], prov.aten = "aten.silu.default"}
          : (tensor<32xf32>, tensor<32xf32>) -> tensor<32xf32>
        %c, %p = "atlas.quantize_act"(%a) {code_dtype = "uint8", exponent_dtype = "int32",
          weight_format = "atlas_e4m3", m2m.literal.mode = "\22static\22",
          m2m.literal.reduce = "\22tensor\22", m2m.literal.rule = "\22ref\22",
          m2m.literal.static_exp = "-4", m2m.literal.code_dtype = "\22uint8\22"}
          : (tensor<32xf32>) -> (tensor<32xi8>, tensor<i32>)
        func.return %c, %p : tensor<32xi8>, tensor<i32>
      }
    }""", dialects=AuthoredSource.dialects)
    block = module.body.block.first_op.body.block
    module.verify()
    linear, _, add, empty, op, quant, _ = block.ops
    commands = [
        ("atlas.qlinear", "device", ["x", "e", "w", "f"], ["wide"]),
        ("vpu.fp32_add", "device", ["wide", "bias"], ["sum"]),
        ("tensor.empty", "host", [], ["empty"]),
        ("linalg.generic", "host", ["sum", "empty"], ["a"]),
        ("atlas.quantize_act", "device", ["a"], ["codes", "scale"]),
    ]
    rows = [dict(key=writes[0], target=target, op=name, reads=reads, writes=writes)
            for name, target, reads, writes in commands]
    exits = ["codes", "scale"]
    program = dict(instructions=rows, regions=assemble_regions(rows, exits), returns=exits)
    sites = {"sum": dict(family="fp32_add", maps=[[0], [0]], operands=["wide", "bias"], types=["f32", "f32"])}
    results = {("act", 0): op.results[0], ("wide", 0): linear.result, ("bias", 0): block.args[-1]}
    match = _fp32_binary_match(add, sites, results)
    assert match
    bias = np.zeros(32, np.float32)
    adapter = SimpleNamespace(nodes=dict(wide=linear, sum=add, empty=empty, a=op, codes=quant),
                              source_results=results, slots={"bias": block.args[-1]},
                              constants={"bias": bias}, image_selection=SimpleNamespace(onchip=False, allows=lambda *a: True),
                              fp32_binaries={add: match})
    choice, = select(adapter, program)
    assert choice["inputs"] == ["sum"] and choice["outputs"] == exits
    assert choice["name"] == "silu_pack" and choice["proof"]["exponent"] == -4
    bias[0] = 1
    with pytest.raises(ValueError, match="source changed"):
        bind(SimpleNamespace(adapter=adapter, manifest=dict(program, guarded_tables=[choice])), None, {}, [])
    exits.append("a")
    assert not select(adapter, program)
    exits.pop()
    quant.attributes["m2m.literal.static_exp"] = StringAttr("128")
    assert not select(adapter, program)
    quant.attributes["m2m.literal.static_exp"] = StringAttr("-4")
    adapter.fp32_binaries[add] = (match[0], ((0,), (None,)))
    assert not select(adapter, program)
    adapter.fp32_binaries[add] = match
    op.body.block.first_op.properties["value"] = FloatAttr(2.0, f32)
    assert not select(adapter, program)


def test_silu_reject_unproved_values():
    from atlas_mlir_native.silu_table import transitions

    class BrokenSupplier:
        def call_bits(self, name, word):
            return 0

    with pytest.raises(ValueError, match="ordered source"):
        transitions(np.zeros(1, np.float32), -5, BrokenSupplier())
    for bias in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="domain"):
            transitions(np.array([bias], np.float32), -5, BrokenSupplier())
