"""The Atlas op families as plain data.

A VPU row's `sequence` is SSA steps `(result, kind, operands)`. An operand is "x", "w", an earlier
result, or the raw word of a BF16 constant. The last step's result is the output. `kwargs` holds the
source keyword arguments a row admits, each with its only admitted value. A row with `lowered` (one tuple of body
ops per linalg.generic its source op lowers to, in order) runs on the VPU where the placement rule in docs/design.md
admits it. `bound` is the largest (ulp, absolute) difference from the host route that tests/test_family_bounds.py
admits, and `declared` lists every `(input words, host word, device word)` whose bits differ at zero (a signed zero
the ulp metric cannot see), which that test requires exactly.
"""

from dataclasses import dataclass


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


ONE, NEG_ONE = 0x3F80, 0xBF80

SIGMOID_STEPS = (
    ("n", "mul", ("x", NEG_ONE)),
    ("e", "exp", ("n",)),
    ("d", "add", (ONE, "e")),
    ("s", "recip", ("d",)),
)

FAMILIES = (
    Family("qlinear", "atlas.qlinear"),
    Family("qconv2d", "atlas.qconv2d"),
    Family("qk_matmul", "atlas.qk_matmul"),
    Family("pv_matmul", "atlas.pv_matmul"),
    Family("quantize_act", "atlas.quantize_act", "host"),
    Family("relu", source="aten.relu.default", sequence=(("y", "relu", ("x",)),),
           lowered=(("arith.constant", "arith.cmpf", "arith.select", "linalg.yield"),), bound=(0, 0.0),
           declared=(((0x8000,), 0x8000, 0x0000),)),  # -0.0 gives +0.0 on penguin and atlas-torchao --modes chip
    Family("add", source="aten.add.Tensor", kwargs=(("alpha", 1),), sequence=(("y", "add", ("x", "w")),),
           lowered=(("arith.addf", "linalg.yield"),), bound=(1, 2.0 ** 56)),
    Family("sub", source="aten.sub.Tensor", kwargs=(("alpha", 1),), sequence=(("y", "sub", ("x", "w")),),
           lowered=(("arith.subf", "linalg.yield"),), bound=(1, 2.0 ** 56)),
    Family("mul", source="aten.mul.Tensor", sequence=(("y", "mul", ("x", "w")),),
           lowered=(("arith.mulf", "linalg.yield"),), bound=(0, 0.0)),
    Family("min", source="aten.minimum.default", sequence=(("y", "min", ("x", "w")),),
           lowered=(("arith.minimumf", "linalg.yield"),), bound=(0, 0.0),
           declared=(((0x8000, 0x0000), 0x0000, 0x8000),)),  # IEEE -0.0 on penguin and atlas-torchao --modes chip
    Family("max", source="aten.maximum.default", sequence=(("y", "max", ("x", "w")),),
           lowered=(("arith.maximumf", "linalg.yield"),), bound=(0, 0.0),
           declared=(((0x0000, 0x8000), 0x8000, 0x0000),)),  # IEEE +0.0 on penguin and atlas-torchao --modes chip
    Family("silu", source="aten.silu.default", sequence=(*SIGMOID_STEPS, ("y", "mul", ("x", "s"))),
           lowered=(("arith.extf", "linalg.yield"),
                    ("arith.constant", "arith.negf", "math.exp", "arith.addf", "arith.divf", "linalg.yield"),
                    ("arith.truncf", "linalg.yield")), bound=(2, 0.03125)),
)

BINARY_KINDS = ("add", "sub", "mul", "min", "max")
UNARY_KINDS = ("recip", "exp", "exp2", "square", "cube", "relu", "sin", "cos", "tanh", "sqrt")
REDUCE_KINDS = ("row_sum", "row_min", "row_max", "col_sum", "col_min", "col_max")
STEP_ARITY = {**dict.fromkeys(BINARY_KINDS + REDUCE_KINDS + ("quantize_exponent", "pack"), 2),
              **dict.fromkeys(UNARY_KINDS, 1)}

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


def arity(sequence):
    """Number of tensor inputs a VPU sequence reads (1 or 2)."""
    names = {operand for _, _, operands in sequence for operand in operands if isinstance(operand, str)}
    return 2 if "w" in names else 1


def check_sequence(sequence):
    """Validate a family row's step operands, results, and reduction plan."""
    row = sequence if isinstance(sequence, Family) else Family("", sequence=sequence)
    sequence = row.sequence
    if not sequence:
        raise ValueError("empty VPU sequence")
    inputs = ("x", "w", "b")
    if any(not isinstance(name, str) or not name for name in row.params) or (
        len(set((*inputs, *row.params))) != len(inputs) + len(row.params)
    ):
        raise ValueError("invalid or duplicate VPU parameter name")
    if row.plan and (row.plan not in {"tile", "staged_row"} or row.layout not in {"flat", "chunk_rows"}
                     or row.axes not in {"all", "last2", "dim", "normalized_shape"}):
        raise ValueError("invalid VPU reduction plan, axes, or layout")
    if row.plan == "staged_row" and row.layout != "chunk_rows":
        raise ValueError("staged_row requires chunk_rows")
    defined = dict.fromkeys((*inputs, *row.params), "bf16")
    scalar_step = False
    for index, (result, kind, operands) in enumerate(sequence):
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
        if kind == "quantize_exponent":
            if scalar_step:
                raise ValueError(f"step {result}: second scalar step")
            scalar_step = True
        if kind == "pack" and index != len(sequence) - 1:
            raise ValueError(f"step {result}: PACK must be final")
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
        if result in defined:
            raise ValueError(f"step {result}: redefined")
        defined[result] = {"quantize_exponent": "i32", "pack": "fp8"}.get(kind, "bf16")


for _row in FAMILIES:
    if _row.sequence:
        check_sequence(_row)
