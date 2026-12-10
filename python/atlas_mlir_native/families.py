"""The Atlas op families as plain data.

A VPU row's `sequence` is SSA steps `(result, kind, operands)`. An operand is "x", "w", an earlier
result, or the raw word of a BF16 constant. The last step's result is the output. `kwargs` holds the
source keyword arguments a row admits, each with its only admitted value.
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
    Family("add", source="aten.add.Tensor", kwargs=(("alpha", 1),), sequence=(("y", "add", ("x", "w")),)),
    Family("mul", source="aten.mul.Tensor", sequence=(("y", "mul", ("x", "w")),)),
    Family("silu", source="aten.silu.default", sequence=(*SIGMOID_STEPS, ("y", "mul", ("x", "s")))),
)

BINARY_KINDS = ("add", "sub", "mul", "min", "max")
UNARY_KINDS = ("recip", "exp", "exp2", "square", "cube", "relu", "sin", "cos", "tanh", "sqrt")

_BY_OP = {row.op: row for row in FAMILIES if row.op}
_BY_SOURCE = {row.source: row for row in FAMILIES if row.source}
if (len({row.name for row in FAMILIES}) != len(FAMILIES) or len(_BY_OP) != sum(bool(row.op) for row in FAMILIES)
        or len(_BY_SOURCE) != sum(bool(row.source) for row in FAMILIES)):
    raise AssertionError("family names, ops, and sources must be unique")

DEVICE_OPS = tuple(row.op for row in FAMILIES if row.op and row.placement == "device")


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
