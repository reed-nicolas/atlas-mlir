import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from m2m.ir.decompositions import _broadcast_map, _elementwise
from m2m.ir.text import module_to_text
from xdsl.dialects import arith, builtin, func
from xdsl.dialects.builtin import ArrayAttr, StringAttr, TensorType, bf16, i8, i32

from atlas_mlir.deploy_authored import _check_contraction_units, deployment_design
from atlas_mlir.toolchain import bin_dir
from atlas_mlir_native.authored_images import ImageSelection
from atlas_mlir_native.families import source_family
from atlas_mlir_native.mixed_authored import AuthoredSource
from atlas_mlir_native.source_ops import QLinearOp, QuantizeActOp


def place(path, selection, *, escape=False, mutable=False, exponent=0, bias=0, rows=32):
    shape = (1, rows, 32)
    result = TensorType(bf16, shape)
    types = [TensorType(bf16, (1, rows, 64)), TensorType(i8, (32, 64)), TensorType(i32, (32, 1)),
             TensorType(bf16, (32,))]
    function = func.FuncOp("forward", (types, [result] * (1 + escape)))
    block = function.body.block
    x, w, sw, offset = block.args
    args = [SimpleNamespace(name=str(i), target=str(i), kind="input" if i == 0 or i == 3 and mutable else "buffer")
            for i in range(4)]
    receipt = dict(calls=[], quantizer_reference_sites={"pack": "pack"})

    def argument(i):
        return dict(input_index=i, node_id=str(i), buffer=str(i))

    def attributes(op, site, operands, **literals):
        receipt["calls"].append(dict(target=op.name + ".default", schema="test", node_id=site,
                                     literals=literals, operands=operands))
        return {"m2m.literal." + k: StringAttr(json.dumps(v)) for k, v in literals.items()} | {
            "prov.original_sites": ArrayAttr([StringAttr(site)]), "m2m.schema": StringAttr("test"),
            "code_dtype": StringAttr("uint8"), "exponent_dtype": StringAttr("int32"),
            "weight_format": StringAttr("atlas_e4m3")}

    pack = QuantizeActOp.build(operands=[x], result_types=[TensorType(i8, x.type.get_shape()), TensorType(i32, ())],
                               attributes=attributes(QuantizeActOp, "pack", [argument(0)], mode="static",
                                                     reduce="tensor", rule="ref", code_dtype="uint8", static_exp=-1))
    inputs = [dict(input_index=None, node_id="pack", result_index=i) for i in range(2)]
    linear = QLinearOp.build(operands=[*pack.results, w, sw, None], result_types=[result],
                             attributes=attributes(QLinearOp, "linear", [*inputs, argument(1), argument(2)],
                                                   out_dtype="bfloat16", weight_format="atlas_e4m3"))

    def compute(values, _):
        add = arith.AddfOp(*values)
        return [add], add.result

    values = [linear.result, offset]
    maps = [_broadcast_map(v.type.get_shape(), shape) for v in values]
    (empty, add), output = _elementwise(values, result, compute, input_maps=maps)
    add.attributes.update({"prov.original_sites": ArrayAttr([StringAttr("add")]),
                           "prov.aten": StringAttr("aten.add.Tensor")})
    block.add_ops([pack, linear, empty, add, func.ReturnOp(output, *([linear.result] if escape else []))])
    path.write_text(module_to_text(builtin.ModuleOp([function])))
    data = [np.zeros(x.type.get_shape(), np.uint16), np.full((32, 64), 0x38, np.uint8),
            np.full((32, 1), exponent, np.int32), np.full(32, bias, np.uint16)]
    return AuthoredSource(path, arguments=args, values=data, receipt={"atlas": receipt}, image_selection=selection)


def test_private_bias_choice(tmp_path, monkeypatch):
    selection = ImageSelection(deployment_design(None), bin_dir())
    path = tmp_path / "product.mlir"

    refuse_single = False

    def prove(key, build):
        if key[2] == "bias" and (len(key) == 6 or refuse_single):
            raise ValueError("no row batch")
        return b"", (), False, None

    monkeypatch.setattr(selection, "_prove", prove)
    real = selection.allows
    monkeypatch.setattr(selection, "allows", lambda phase, *a, **kw:
                        phase.__name__ != "_prove_bias" or real(phase, *a, **kw))
    source = place(path, selection)
    pack, fused = source.commands
    assert fused["target"] == "device" and fused["reads"] == [*pack["writes"], "arg1", "arg2", "arg3"]
    assert fused["writes"] == source.returns == ["op3_0"]
    selected, = source.cover_search["selected"]
    row, = (r for r in source.cover_search["alternatives"] if r["id"] == selected)
    assert row["sites"] == ["op1", "op2", "op3"] and row["signature"]["parameters"] == {"epilogue": "add"}

    def separate(**kwargs):
        adapter = place(path, selection, **kwargs)
        assert not adapter.bias_epilogues
        _, product, add = adapter.commands
        assert product["target"] == add["target"] == "device"
        assert add["reads"] == [*product["writes"], "arg3"]

    separate(escape=True)
    separate(mutable=True)
    with monkeypatch.context() as m:
        m.setattr(selection, "mapping", "mxu0_matmul")
        separate()
        m.setattr(selection, "mapping", "mxu1_matmul")
        m.setattr(selection, "onchip", True)
        separate()
    separate(exponent=97)
    separate(exponent=-100)
    separate(bias=0x7b00)
    separate(bias=0xff80)
    separate(rows=64)
    refuse_single = True
    separate()
    refuse_single = False
    (tmp_path / "global-opt").mkdir()
    (tmp_path / "global-opt/plan.json").write_text('{"placement":{"automatic":{}}}')
    monkeypatch.setattr("atlas_mlir.toolchain.data_root", lambda: tmp_path)
    separate()


@pytest.mark.parametrize("domain", [None, {"exponent_sums": [-101, 95]}, {"exponent_sums": [-100, 96]},
                                    {"bias_magnitude_limit": 0x7b01}])
def test_unsupported_bias_contract_keeps_standalone_ops(tmp_path, monkeypatch, domain):
    design = deployment_design(None)
    if domain is None:
        software = dict(design.software)
        software.pop("tile_chains")
        software.pop("tile_operations")
        design = replace(design, software=software)
    else:
        functions = dict(design.numerics["tile_functions"])
        functions["scaled_bias"] = functions["scaled_bias"] | domain
        design = replace(design, numerics=dict(design.numerics, tile_functions=functions))
    selection = ImageSelection(design, bin_dir())
    prove = selection._prove

    def admit_contraction_images(key, build):
        return (b"", (), False, None) if isinstance(key[0], int) else prove(key, build)

    monkeypatch.setattr(selection, "_prove", admit_contraction_images)
    source = place(tmp_path / "unsupported.mlir", selection)
    assert not source.bias_epilogues
    _, product, add = source.commands
    assert product["target"] == add["target"] == "device"
    assert add["reads"] == [*product["writes"], "arg3"]


def test_bias_image_words_and_placement(tmp_path):
    from atlas_mlir.deploy import Refusal
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
    from atlas_mlir.toolchain import data_root
    from atlas_mlir_native.authored_application import publish_application
    from atlas_mlir_native.mixed import MixedProgram, _describe
    from atlas_mlir_native.vpu_image import compile_image

    selection = ImageSelection(deployment_design(None), bin_dir())
    source = place(tmp_path / "input.mlir", selection)
    assert len(source.bias_epilogues) == 1
    manifest = _describe(source, authored=True)
    assert json.loads(json.dumps(manifest)) == manifest
    out = tmp_path / "out"
    publish_application(MixedProgram(source, manifest, "test"), selection.design, out, clock=1,
                        binaries=bin_dir(), runtime=data_root() / "runtime")
    calls = json.loads((out / "deployment.json").read_text())["calls"]
    _, fused = calls
    assert fused["launches_per_invocation"] == 1
    assert fused["weight_parameter"] == "arg1"
    sites = {"op3": ("add", "linear", [[0, 1, 2], [2]])}
    _check_contraction_units(calls, "mxu1", manifest, {}, bias_epilogues=sites)
    for change in (dict(fused_producer_site="other"), dict(unit="mxu0"), dict(source_operand_maps=[[0], [1]])):
        with pytest.raises(Refusal, match="bias epilogue"):
            _check_contraction_units([calls[0], fused | change], "mxu1", manifest, {}, bias_epilogues=sites)

    fused_image, (ports, output), _, _ = selection._images[2, False, "bias", 3, 1]
    product, (plain, scaled), _, _ = selection._images[2, False, "scale", 1, 1]
    add, (inputs, outputs) = compile_image(source_family("aten.add.Tensor", "add"), 1, selection.design,
                                           selection.geometry, bin_dir(), tmp_path / "add")
    codes = np.zeros((32, 32), np.uint8)
    codes[:, 0] = 0x38
    bias = np.array([0xbf80, 0x3bc0, 0x8000, 0x3e80] * 8, "<u2")
    binary = penguin_identity()["binary"]

    def execute(image, reads, write, data):
        dram = [(p["address"], v.tobytes()) for p, v in zip(reads, data, strict=True)]
        result = run_program(image, binary=binary, interlocked=True, dram=dram,
                             dump_dram=[(write["address"], write["bytes"])])
        assert result.halted
        return np.frombuffer(result.dram[0], "<u2")

    def unpack(words):
        return words.reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32)

    def run(scale):
        data = [codes] * 4 + [np.full(32, scale, "<u2")]
        value = unpack(execute(product, plain, scaled, data))
        separate = execute(add, inputs, outputs[0], [value, np.tile(bias, 32)])
        actual = unpack(execute(fused_image, ports, output, [*data, bias]))
        np.testing.assert_array_equal(actual, separate.reshape(32, 32))
        return actual

    expected = np.tile(np.array([0, 0x3f80, 0x3f80, 0x3fa0] * 8, "<u2"), (32, 1))
    np.testing.assert_array_equal(run(0x3f00), expected)
    doubled = np.tile(np.array([0x3f80, 0x4000, 0x4000, 0x4010] * 8, "<u2"), (32, 1))
    np.testing.assert_array_equal(run(0x3f80), doubled)
    bias[0] ^= 0x8000
    changed = run(0x3f00)
    assert not np.array_equal(changed, expected)
    expected[:, 0] = 0x4000
    np.testing.assert_array_equal(changed, expected)
