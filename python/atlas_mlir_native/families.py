"""The Atlas op families as plain data.

A VPU row's `sequence` is SSA steps `(result, kind, operands)`. See docs/design.md for operands
and reduction plans. The last step's result is the output. `kwargs` holds each admitted source keyword
as (name, required value, source default). A row with `lowered` (one tuple of body
ops per linalg.generic its source op lowers to, in order) runs on the VPU where the placement rule in docs/design.md
admits it. `bound` is the largest (ulp, absolute) difference from the host route that tests/test_family_bounds.py
admits, and `declared` lists every `(input words, host word, device word)` whose bits differ at zero (a signed zero
the ulp metric cannot see), which that test requires exactly. A placed row without a host bound is exact to the
pinned atlas-torchao chip profile. It admits finite BF16 inputs that produce a finite normal result or signed zero.
The test checks its digest over all 65,536 input words.
"""

from dataclasses import dataclass, field
from math import prod
import struct


@dataclass(frozen=True)
class Family:
    name: str
    op: str = ""
    placement: str = "device"
    source: str = ""
    kwargs: tuple = ()
    sequence: tuple = ()
    lowered: tuple = ()
    bound: tuple = ()
    declared: tuple = ()
    plan: str = ""
    axes: str = ""
    layout: str = ""
    params: tuple = ()
    inputs: tuple = field(init=False, default=())

    def __post_init__(self):
        if self.sequence or self.plan or self.params or self.axes or self.layout:
            object.__setattr__(self, "inputs", check_sequence(self))

    def group_shape(self, shape):
        """Return the outer shape and the number of elements in each tile-plan group."""
        if self.axes == "all":
            return (), prod(shape)
        if self.axes == "last2" and len(shape) >= 2:
            return shape[:-2], prod(shape[-2:])
        raise ValueError("tile row requires the declared reduction dimensions")


BINARY_KINDS = ("add", "sub", "mul", "min", "max")
UNARY_KINDS = ("recip", "exp", "exp2", "square", "cube", "relu", "sin", "cos", "tanh", "sqrt")
REDUCE_KINDS = ("row_sum", "row_min", "row_max", "col_sum", "col_min", "col_max")
STEP_ARITY = {**dict.fromkeys(BINARY_KINDS + REDUCE_KINDS + ("quantize_exponent", "pack"), 2),
              **dict.fromkeys(UNARY_KINDS, 1)}


def reduction_params(row, width):
    if not row.params:
        return {}
    bits, = struct.unpack("<I", struct.pack("<f", 1.0 / width))
    return {"inv_n": (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16}


def check_sequence(row):
    """Validate a family row's step operands, results, and reduction plan."""
    sequence = row.sequence
    if not sequence:
        raise ValueError("empty VPU sequence")
    if row.plan == "tile":
        if row.layout != "flat" or row.axes not in ("all", "last2"):
            raise ValueError("tile requires flat tensor or head groups")
        inputs = ("x",)
    elif row.plan == "staged_row":
        if row.layout != "chunk_rows" or row.axes:
            raise ValueError("staged_row requires resolved chunk_rows groups")
        inputs = ("x", "w", "b")
    elif row.plan or row.layout or row.axes:
        raise ValueError("invalid VPU reduction plan, axes, or layout")
    else:
        inputs = ("x", "w")
    if row.params and (row.plan != "staged_row" or row.params != ("inv_n",)):
        raise ValueError("only staged_row binds inv_n")
    defined = dict.fromkeys((*inputs, *row.params), "bf16")
    for result, kind, operands in sequence:
        expected = STEP_ARITY.get(kind)
        if expected is None or len(operands) != expected:
            raise ValueError(f"step {result}: unknown kind or arity {kind}/{len(operands)}")
        if kind in REDUCE_KINDS:
            if not row.plan:
                raise ValueError(f"step {result}: reduction requires a plan")
            if kind.endswith("_sum") and row.layout == "flat":
                raise ValueError(f"step {result}: flat layout admits extrema only")
            if kind.startswith("col_") and row.plan == "staged_row":
                raise ValueError(f"step {result}: staged_row requires a row reduction")
            if type(operands[1]) is not int or not 0 <= operands[1] <= 0xFFFF:
                raise ValueError(f"step {result}: pad is not a BF16 word")
            if row.plan == "tile" and operands[1] != 0:
                raise ValueError(f"step {result}: tile requires zero-padded DMA")
        if kind in ("quantize_exponent", "pack") and row.plan != "tile":
            raise ValueError(f"step {result}: {kind} requires a tile quantization row")
        for position, operand in enumerate(operands):
            dtype = "i32" if kind == "pack" and position == 1 else "bf16"
            if type(operand) is int:
                lo, hi = (-127, 127) if dtype == "i32" else (0, 0xFFFF)
                if not lo <= operand <= hi:
                    raise ValueError(f"step {result}: constant {operand} is outside {dtype} range")
            elif not isinstance(operand, str) or operand not in defined:
                raise ValueError(f"step {result}: {operand} is not defined")
            elif defined[operand] != dtype:
                raise ValueError(f"step {result}: {operand} requires {dtype}")
        if not isinstance(result, str) or not result.isascii() or not result.isidentifier():
            raise ValueError(f"invalid VPU step result {result!r}")
        if result in defined:
            raise ValueError(f"step {result}: redefined")
        defined[result] = {"quantize_exponent": "i32", "pack": "fp8"}.get(kind, "bf16")

    if row.plan == "tile":
        kinds = tuple(kind for _, kind, _ in sequence)
        if kinds != ("row_min", "col_min", "row_max", "col_max", "quantize_exponent", "pack"):
            raise ValueError("tile quantization requires row and column extrema, exponent, and PACK")
        (min_rows, _, lower), (minimum, _, columns_min), (max_rows, _, upper), (maximum, _, columns_max), (
            exponent, _, extremes), (_, _, pack) = sequence
        if (lower, columns_min, upper, columns_max, extremes, pack) != (
            ("x", 0), (min_rows, 0), ("x", 0), (max_rows, 0), (minimum, maximum), ("x", exponent)
        ):
            raise ValueError("tile quantization requires extrema and PACK of its original input")

    bound = tuple(name for name in inputs if any(name in operands for _, _, operands in sequence))
    if "x" not in bound:
        raise ValueError("VPU sequence requires x")
    return bound


ONE, HALF = 0x3F80, 0x3F00
EXP_FLOOR = 0xC300
GELU_C1, GELU_C0 = 0x3D37, 0x3F4C

SIGMOID_STEPS = (
    ("n", "sub", (0, "x")),
    ("f", "max", ("n", EXP_FLOOR)),
    ("e", "exp", ("f",)),
    ("d", "add", (ONE, "e")),
    ("s", "recip", ("d",)),
)

SIGMOID_LOWERED = (
    ("arith.extf", "linalg.yield"),
    ("arith.constant", "arith.negf", "math.exp", "arith.addf", "arith.divf", "linalg.yield"),
    ("arith.truncf", "linalg.yield"),
)

QUANTIZE_REDUCTIONS = (
    ("min_rows", "row_min", ("x", 0)),
    ("minimum", "col_min", ("min_rows", 0)),
    ("max_rows", "row_max", ("x", 0)),
    ("maximum", "col_max", ("max_rows", 0)),
    ("exponent", "quantize_exponent", ("minimum", "maximum")),
    ("codes", "pack", ("x", "exponent")),
)

QUANTIZE_ROW = Family("quantize_act", sequence=QUANTIZE_REDUCTIONS, plan="tile", axes="last2", layout="flat")

FAMILIES = (
    Family("qlinear", "atlas.qlinear"),
    Family("qconv2d", "atlas.qconv2d"),
    Family("qk_matmul", "atlas.qk_matmul"),
    Family("pv_matmul", "atlas.pv_matmul"),
    Family("quantize_act", "atlas.quantize_act", source="atlas.quantize_act.default",
           kwargs=(("rule", "ref", None), ("code_dtype", "uint8", None)), sequence=QUANTIZE_REDUCTIONS,
           plan="tile", axes=QUANTIZE_ROW.axes, layout="flat"),
    Family("relu", source="aten.relu.default", sequence=(("y", "relu", ("x",)),),
           lowered=(("arith.constant", "arith.cmpf", "arith.select", "linalg.yield"),), bound=(0, 0.0),
           declared=(((0x8000,), 0x8000, 0x0000),)),  # -0.0 gives +0.0 on penguin and atlas-torchao --modes chip
    Family("add", source="aten.add.Tensor", kwargs=(("alpha", 1, 1),), sequence=(("y", "add", ("x", "w")),),
           lowered=(("arith.addf", "linalg.yield"),), bound=(1, 2.0 ** 56)),
    Family("sub", source="aten.sub.Tensor", kwargs=(("alpha", 1, 1),), sequence=(("y", "sub", ("x", "w")),),
           lowered=(("arith.subf", "linalg.yield"),), bound=(1, 2.0 ** 56)),
    Family("mul", source="aten.mul.Tensor", sequence=(("y", "mul", ("x", "w")),),
           lowered=(("arith.mulf", "linalg.yield"),), bound=(0, 0.0)),
    Family("min", source="aten.minimum.default", sequence=(("y", "min", ("x", "w")),),
           lowered=(("arith.minimumf", "linalg.yield"),), bound=(0, 0.0),
           declared=(((0x8000, 0x0000), 0x0000, 0x8000),)),  # IEEE -0.0 on penguin and atlas-torchao --modes chip
    Family("max", source="aten.maximum.default", sequence=(("y", "max", ("x", "w")),),
           lowered=(("arith.maximumf", "linalg.yield"),), bound=(0, 0.0),
           declared=(((0x0000, 0x8000), 0x8000, 0x0000),)),  # IEEE +0.0 on penguin and atlas-torchao --modes chip
    Family("sigmoid", source="aten.sigmoid.default", sequence=SIGMOID_STEPS, lowered=SIGMOID_LOWERED),
    Family("silu", source="aten.silu.default", sequence=(*SIGMOID_STEPS, ("y", "mul", ("x", "s"))),
           lowered=SIGMOID_LOWERED),
    Family("gelu_tanh", source="aten.gelu.default", kwargs=(("approximate", "tanh", "none"),),
           sequence=(("x2", "mul", ("x", "x")), ("x3", "mul", ("x2", "x")), ("cubic", "mul", ("x3", GELU_C1)),
                     ("inner", "add", ("x", "cubic")), ("scaled", "mul", ("inner", GELU_C0)),
                     ("t", "tanh", ("scaled",)), ("sum", "add", ("t", ONE)), ("gate", "mul", ("sum", HALF)),
                     ("y", "mul", ("x", "gate"))),
           lowered=(("arith.extf", "linalg.yield"),
                    ("arith.constant",) * 4 + ("arith.mulf",) * 3
                    + ("arith.addf", "arith.mulf", "math.tanh", "arith.addf", "arith.mulf", "arith.mulf", "linalg.yield"),
                    ("arith.truncf", "linalg.yield"))),
)

_BY_OP = {row.op: row for row in FAMILIES if row.op}
_BY_SOURCE = {row.source: row for row in FAMILIES if row.source}
if (len({row.name for row in FAMILIES}) != len(FAMILIES) or len(_BY_OP) != sum(bool(row.op) for row in FAMILIES)
        or len(_BY_SOURCE) != sum(bool(row.source) for row in FAMILIES)):
    raise AssertionError("family names, ops, and sources must be unique")

DEVICE_OPS = tuple(row.op for row in FAMILIES if row.op and row.placement == "device")
VPU_SOURCES = tuple(row.source for row in FAMILIES if row.lowered)


def family(op_name):
    """The row for a typed op name, or None."""
    return _BY_OP.get(op_name)


def source_family(target):
    """The VPU row whose source is this FX target, or None."""
    return _BY_SOURCE.get(target)
