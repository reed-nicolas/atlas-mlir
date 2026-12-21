"""Atlas source semantics as typed operations, never executed by the importer.

Codes use signless i8 storage or the authored E4M3FN view of those bytes.
Exponents are signed i32 tensor results.
"""
from xdsl.dialects.builtin import (BFloat16Type, Float8E4M3FNType, Float16Type, Float32Type, Float64Type,
                                   FloatAttr, IntegerAttr, IntegerType, StringAttr, TensorType, bf16, f32, i64)
from xdsl.ir import Dialect
from xdsl.irdl import (IRDLOperation, attr_def, irdl_op_definition, operand_def, opt_attr_def,
                       opt_operand_def, result_def, traits_def, var_operand_def)
from xdsl.traits import Pure
from xdsl.utils.exceptions import VerifyException


def _tensor(value, bits, label):
    typ = value.type
    if not (isinstance(typ, TensorType) and isinstance(typ.element_type, IntegerType)
            and typ.element_type.width.data == bits):
        raise VerifyException(f"{label} must be a tensor of i{bits}")
    return typ


def _metadata(op, code_dtype="uint8"):
    for key, expected in (("code_dtype", code_dtype), ("exponent_dtype", "int32"),
                          ("weight_format", "atlas_e4m3")):
        if op.attributes.get(key) != StringAttr(expected):
            raise VerifyException(f"{op.name}: {key} must be {expected}")


@irdl_op_definition
class QuantizeActOp(IRDLOperation):
    name = "atlas.quantize_act"
    input = operand_def(TensorType)
    codes = result_def(TensorType)
    exponent = result_def(TensorType)
    traits = traits_def(Pure())

    def evaluate_contract(self, value):
        """Run the captured operation on the actual operand during Merlin's equivalence check."""
        import numpy as np
        import torch
        from merlin.verification.reference import storage_dtype

        from .mixed_authored import _literals

        x = torch.from_numpy(value.view(np.uint16).copy()).view(torch.bfloat16)
        codes, exponent = torch.ops.atlas.quantize_act.default(x, **_literals(self))
        return [codes.view(torch.uint8).numpy().view(storage_dtype("f8E4M3FN")), exponent.numpy()]

    def verify_(self):
        codes = self.codes.type
        if isinstance(codes.element_type, Float8E4M3FNType):
            _metadata(self, "float8_e4m3fn")
        else:
            _metadata(self)
            _tensor(self.codes, 8, "codes")
        _tensor(self.exponent, 32, "exponent")
        if codes.get_shape() != self.input.type.get_shape():
            raise VerifyException("quantize_act codes must preserve input shape")


def _verify_contraction(op):
    _metadata(op)
    lhs = _tensor(op.lhs_codes, 8, "lhs_codes")
    rhs = _tensor(op.rhs_codes, 8, "rhs_codes")
    _tensor(op.lhs_exp, 32, "lhs_exp")
    _tensor(op.rhs_exp, 32, "rhs_exp")
    if not lhs.get_shape() or not rhs.get_shape() or lhs.get_shape()[-1] != rhs.get_shape()[-1]:
        raise VerifyException("Atlas contraction reduction dimensions must match")
    if not isinstance(op.result.type.element_type, (BFloat16Type, Float8E4M3FNType, Float16Type, Float32Type, Float64Type)):
        raise VerifyException("Atlas contraction result must be floating point")


@irdl_op_definition
class QLinearOp(IRDLOperation):
    name = "atlas.qlinear"
    lhs_codes = operand_def(TensorType)
    lhs_exp = operand_def(TensorType)
    rhs_codes = operand_def(TensorType)
    rhs_exp = operand_def(TensorType)
    bias = opt_operand_def(TensorType)
    result = result_def(TensorType)
    traits = traits_def(Pure())
    verify_ = _verify_contraction


@irdl_op_definition
class QConv2DOp(IRDLOperation):
    """Unfolded-code contraction with the exporter's NCHW result boundary."""
    name = "atlas.qconv2d"
    lhs_codes = operand_def(TensorType)
    lhs_exp = operand_def(TensorType)
    rhs_codes = operand_def(TensorType)
    rhs_exp = operand_def(TensorType)
    bias = opt_operand_def(TensorType)
    result = result_def(TensorType)
    traits = traits_def(Pure())

    def verify_(self):
        import json
        _verify_contraction(self)
        spatial = [json.loads(self.attributes["m2m.literal." + key].data)
                   for key in ("batch", "out_h", "out_w")]
        if any(type(value) is not int or value <= 0 for value in spatial):
            raise VerifyException("unfolded convolution requires positive static spatial extents")
        batch, h, w = spatial
        x, weight = (v.type.get_shape() for v in (self.lhs_codes, self.rhs_codes))
        if (len(x) != 2 or len(weight) != 2 or x[0] != batch*h*w
                or self.result.type.get_shape() != (batch, weight[0], h, w)):
            raise VerifyException("unfolded convolution inputs and NCHW output differ")


@irdl_op_definition
class QKMatmulOp(IRDLOperation):
    name = "atlas.qk_matmul"
    lhs_codes = operand_def(TensorType)
    lhs_exp = operand_def(TensorType)
    rhs_codes = operand_def(TensorType)
    rhs_exp = operand_def(TensorType)
    result = result_def(TensorType)
    traits = traits_def(Pure())
    verify_ = _verify_contraction


@irdl_op_definition
class PVMatmulOp(IRDLOperation):
    name = "atlas.pv_matmul"
    lhs_codes = operand_def(TensorType)
    lhs_exp = operand_def(TensorType)
    rhs_codes = operand_def(TensorType)
    rhs_exp = operand_def(TensorType)
    result = result_def(TensorType)
    traits = traits_def(Pure())
    verify_ = _verify_contraction


@irdl_op_definition
class RowOp(IRDLOperation):
    """A row program or named unary table from the selected Atlas design."""
    name = "atlas.row"
    input = operand_def(TensorType)
    rhs = opt_operand_def(TensorType)
    result = result_def(TensorType)
    program = attr_def(StringAttr)
    design_sha256 = attr_def(StringAttr)
    epsilon = opt_attr_def(FloatAttr)
    traits = traits_def(Pure())

    def verify_(self):
        x, out = self.input.type, self.result.type
        y = self.rhs.type if self.rhs is not None else None
        if (self.epsilon is not None) != (self.program.data in ("rms_norm", "layer_norm")):
            raise VerifyException("incorrect row epsilon binding")
        if self.program.data == "phase":
            if (y is None or x.element_type != i64 or y.element_type != f32
                    or x.get_shape()[1:] != (1,) or y.get_shape()[:-1] != (1,)
                    or out != TensorType(f32, (x.get_shape()[0], y.get_shape()[1]))):
                raise VerifyException("phase needs a timestep column and a frequency row")
        elif x != out or x.element_type not in (bf16, f32):
            raise VerifyException("row program must preserve BF16 or FP32 input type")
        elif self.program.data == "residual_add":
            if x != y or x.element_type != bf16 or len(x.get_shape()) < 2:
                raise VerifyException("residual add requires matching BF16 tiles")
        elif y is not None:
            raise VerifyException("unexpected second row operand")


@irdl_op_definition
class SpanOp(IRDLOperation):
    """One output tile of a row reduction spelled over the BF16 tiles of a logical row."""
    name = "atlas.row_span"
    tiles = var_operand_def(TensorType)
    result = result_def(TensorType)
    program = attr_def(StringAttr)
    design_sha256 = attr_def(StringAttr)
    width = attr_def(IntegerAttr)
    index = attr_def(IntegerAttr)
    epsilon = opt_attr_def(FloatAttr)
    traits = traits_def(Pure())

    def verify_(self):
        tile = TensorType(bf16, (32, 32))
        if (self.program.data not in ("rms_norm", "layer_norm", "softmax") or self.result.type != tile
                or (self.epsilon is None) != (self.program.data == "softmax")
                or any(v.type != tile for v in self.tiles)
                or not 0 <= self.index.value.data < -(-self.width.value.data // 32)):
            raise VerifyException("spelled row needs BF16 tiles of one reduced row")


Atlas = Dialect("atlas", [QuantizeActOp, QLinearOp, QConv2DOp, QKMatmulOp, PVMatmulOp, RowOp, SpanOp], [])
