"""Adapt authored single-tile FP8 linears to Merlin's existing tile contract."""

import json

import numpy as np
from xdsl.dialects.builtin import Float8E4M3FNType, StringAttr, TensorType, bf16, i8, i32
from xdsl.rewriter import Rewriter

from atlas_mlir_native.mxu1_capture import recipe as mxu1_recipe
from atlas_mlir_native.static_quantize import pack_bf16
from atlas_mlir_native.tile_abi import MAPPING
from merlin.compiler.frontend import ir
from merlin.compiler.interface.tiles import PINS, SOURCE, verify_tile


def _literals(op):
    return {name.removeprefix("m2m.literal."): json.loads(attr.data)
            for name, attr in op.attributes.items() if name.startswith("m2m.literal.")}


def _host_ops(op, args, body, output_types):
    arguments = ", ".join(f"%in{i}: {value.type}" for i, value in enumerate(args))
    returns = ", ".join(map(str, output_types))
    function = ir.entry_function(ir.parse(f"func.func @forward({arguments}) -> ({returns}) {{ {body} }}"))
    block = function.body.block
    values = dict(zip(block.args, args, strict=True))
    operations = []
    for inner in list(block.ops)[:-1]:
        clone = inner.clone(value_mapper=values)
        clone.attributes.update({key: value for key, value in op.attributes.items() if key.startswith("prov.")})
        operations.append(clone)
    return operations, [values[value] for value in block.last_op.operands]


def _quantize(op, fp8, exponent):
    source, = op.operands
    shape = source.type.get_shape()
    table = pack_bf16(np.arange(1 << 16, dtype=np.uint16), exponent)
    result = TensorType(fp8, shape)
    body = f"""
      %lut = arith.constant dense<"0x{table.tobytes().hex()}"> : tensor<65536xi8>
      %empty = tensor.empty() : {result}
      %codes = linalg.generic {{
          indexing_maps = [affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(i,j)>],
          iterator_types = ["parallel", "parallel"]
      }} ins(%in0 : {source.type}) outs(%empty : {result}) {{
      ^bb0(%value: bf16, %unused: {fp8}):
        %bits = arith.bitcast %value : bf16 to i16
        %unsigned = arith.extui %bits : i16 to i32
        %index = arith.index_cast %unsigned : i32 to index
        %byte = tensor.extract %lut[%index] : tensor<65536xi8>
        %code = arith.bitcast %byte : i8 to {fp8}
        linalg.yield %code : {fp8}
      }} -> {result}
      %exponent = arith.constant dense<{exponent}> : tensor<i32>
      return %codes, %exponent : {result}, tensor<i32>
    """
    return _host_ops(op, [source], body, [result, TensorType(i32, ())])


def _restore(op, raw, activation_exp, weight_exp):
    result = raw.type
    body = f"""
      %empty = tensor.empty() : {result}
      %out = linalg.generic {{
          indexing_maps = [affine_map<(i,j)->(i,j)>, affine_map<(i,j)->()>,
                           affine_map<(i,j)->(j,0)>, affine_map<(i,j)->(i,j)>],
          iterator_types = ["parallel", "parallel"]
      }} ins(%in0, %in1, %in2 : {result}, {activation_exp.type}, {weight_exp.type})
         outs(%empty : {result}) {{
      ^bb0(%word: bf16, %ae: i32, %we: i32, %unused: bf16):
        %exponent = arith.addi %ae, %we : i32
        %power = arith.sitofp %exponent : i32 to f32
        %scale = math.exp2 %power : f32
        %wide = arith.extf %word : bf16 to f32
        %scaled = arith.mulf %wide, %scale : f32
        %value = arith.truncf %scaled : f32 to bf16
        linalg.yield %value : bf16
      }} -> {result}
      return %out : {result}
    """
    return _host_ops(op, [raw, activation_exp, weight_exp], body, [result])


def bind_tiles(prepared, design, arguments):
    """Bind static BF16 quantizers and bias-free K32 linears from verified capture."""
    recipe = mxu1_recipe(design)
    pins = {"unit": StringAttr(design.name), **{key: StringAttr(recipe[key]) for key in PINS[1:]}}
    m, n, k = design.software["mappings"][MAPPING]["tile"]
    fp8 = Float8E4M3FNType()
    policy = design.reduction_policy(MAPPING)["scale"]
    lo, hi = policy["exponent"]
    sum_lo, sum_hi = policy["sum"]
    module = prepared.module.clone()
    entry = ir.entry_function(module)
    block = entry.body.block
    inputs = dict(zip(block.args, zip(prepared.program.arguments, arguments, strict=True), strict=True))
    exponents, weights, linears = {}, set(), []
    for op in block.ops:
        if op.name == "atlas.quantize_act":
            literal = _literals(op)
            exponent = literal.get("static_exp")
            if ((literal.get("mode"), literal.get("reduce"), literal.get("rule"), literal.get("code_dtype"))
                    != ("static", "tensor", "ref", "uint8")
                    or type(exponent) is not int or not lo <= exponent <= hi
                    or [value.type for value in op.operands] != [TensorType(bf16, (m, k))]
                    or list(op.result_types) != [TensorType(i8, (m, k)), TensorType(i32, ())]):
                raise ValueError("MXU1 example requires static BF16-to-E4M3 activation quantization")
            exponents[op] = exponent
        elif op.name == "atlas.qlinear":
            codes, activation_exp, weight, weight_exp = op.operands
            literal = _literals(op)
            if (literal != {"bias": None, "out_dtype": "bfloat16", "weight_format": "atlas_e4m3"}
                    or codes.owner not in exponents or tuple(codes.owner.results) != (codes, activation_exp)
                    or weight not in inputs or weight_exp not in inputs
                    or inputs[weight][0].kind != "buffer" or inputs[weight_exp][0].kind != "buffer"
                    or weight.type != TensorType(i8, (n, k)) or weight_exp.type != TensorType(i32, (n, 1))
                    or list(op.result_types) != [TensorType(bf16, (m, n))]):
                raise ValueError("MXU1 example requires bias-free K32 qlinear with captured weights")
            scales = inputs[weight_exp][1].astype(np.int64)
            sums = scales + exponents[codes.owner]
            if not np.all((lo <= scales) & (scales <= hi) & (sum_lo <= sums) & (sums <= sum_hi)):
                raise ValueError("qlinear exponent is outside the selected MXU1 contract")
            weights.add(weight)
            linears.append(op)
        elif op.name.startswith("atlas."):
            raise ValueError(f"unsupported authored operation {op.name}")

    for value in weights | {op.results[0] for op in exponents}:
        index = 2 if value in weights else 0
        if any(use.operation not in linears or use.index != index for use in value.uses):
            raise ValueError("raw E4M3 storage has a non-tile consumer")
        Rewriter.replace_value_with_new_type(value, TensorType(fp8, value.type.get_shape()))
    entry.update_function_type()

    for op, exponent in exponents.items():
        host, results = _quantize(op, fp8, exponent)
        Rewriter.replace_op(op, host, results)
    for op in linears:
        codes, activation_exp, weight, weight_exp = op.operands
        tile = ir.context().get_op(SOURCE).create(operands=[codes, weight], result_types=op.result_types,
                                                attributes=pins)
        verify_tile(tile, design)
        host, results = _restore(op, tile.results[0], activation_exp, weight_exp)
        Rewriter.replace_op(op, [tile, *host], results)

    module.verify()
    return ir.print_generic(module), recipe
