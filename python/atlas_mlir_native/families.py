"""The Atlas op families as plain data.

A VPU row's `sequence` is SSA steps `(result, kind, operands)`. An operand is "x", "w", an earlier
result, or the raw word of a BF16 constant. The last step's result is the output. `kwargs` holds the
source keyword arguments a row admits as (name, its only admitted value, the source default). A row with `lowered` (one tuple of body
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


ONE, NEG_ONE = 0x3F80, 0xBF80
# GELU tanh's 0.044715 and -2 * sqrt(2 / pi), as float32 constants rounded to nearest-even BF16.
GELU_C1, GELU_NEG_2C0 = 0x3D37, 0xBFCC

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
    Family("sigmoid", source="aten.sigmoid.default", sequence=SIGMOID_STEPS,
           lowered=(("arith.extf", "linalg.yield"),
                    ("arith.constant", "arith.negf", "math.exp", "arith.addf", "arith.divf", "linalg.yield"),
                    ("arith.truncf", "linalg.yield")), bound=(2, 0.0078125)),
    Family("silu", source="aten.silu.default", sequence=(*SIGMOID_STEPS, ("y", "mul", ("x", "s"))),
           lowered=(("arith.extf", "linalg.yield"),
                    ("arith.constant", "arith.negf", "math.exp", "arith.addf", "arith.divf", "linalg.yield"),
                    ("arith.truncf", "linalg.yield")), bound=(2, 0.03125)),
    # x * sigmoid(2u) with u = sqrt(2 / pi) * (x + 0.044715 * x^3), which equals 0.5 * x * (1 + tanh(u)) and avoids
    # the cancellation in 1 + tanh(u) for negative x.
    # -2u is clamped to [-32, 32], the exp operand domain, so every x whose cube stays in the guard runs; below
    # x = -6.7 the result is then about x * 1.3e-14 where the formula gives about 0.
    Family("gelu_tanh", source="aten.gelu.default", kwargs=(("approximate", "tanh", "none"),),
           sequence=(("a", "mul", ("x", "x")), ("b", "mul", ("a", "x")), ("t", "mul", (GELU_C1, "b")),
                     ("i", "add", ("x", "t")), ("v", "mul", (GELU_NEG_2C0, "i")), ("h", "min", ("v", 0x4200)), ("c", "max", ("h", 0xC200)), ("e", "exp", ("c",)),
                     ("d", "add", (ONE, "e")), ("s", "recip", ("d",)), ("y", "mul", ("x", "s"))),
           lowered=(("arith.extf", "linalg.yield"),
                    ("arith.constant",) * 4 + ("arith.mulf",) * 3 + ("arith.addf", "arith.mulf", "math.tanh",
                                                                       "arith.addf", "arith.mulf", "arith.mulf",
                                                                       "linalg.yield"),
                    ("arith.truncf", "linalg.yield")), bound=(13205, 0.015625)),
)

BINARY_KINDS = ("add", "sub", "mul", "min", "max")
UNARY_KINDS = ("recip", "exp", "exp2", "square", "cube", "relu", "sin", "cos", "tanh", "sqrt")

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
    """Refuse a malformed sequence: unknown kinds, wrong arity, undefined or redefined names."""
    defined = {"x", "w"}
    if not sequence:
        raise ValueError("empty VPU sequence")
    for result, kind, operands in sequence:
        expected = 2 if kind in BINARY_KINDS else 1 if kind in UNARY_KINDS else None
        if expected is None or len(operands) != expected:
            raise ValueError(f"step {result}: unknown kind or arity {kind}/{len(operands)}")
        for operand in operands:
            if isinstance(operand, int):
                if not 0 <= operand <= 0xFFFF:
                    raise ValueError(f"step {result}: constant {operand} is not a BF16 word")
            elif operand not in defined:
                raise ValueError(f"step {result}: {operand} is not defined")
        if result in defined:
            raise ValueError(f"step {result}: redefined")
        defined.add(result)


for _row in FAMILIES:
    if _row.sequence:
        check_sequence(_row.sequence)
