"""The Atlas op families as plain data.

A VPU row's `sequence` is SSA steps `(result, kind, operands)`. An operand is "x", "w", an earlier
result, or the raw word of a BF16 constant. The last step's result is the output. `kwargs` holds each
admitted source keyword as (name, required value, source default). A row with `lowered` (one tuple of body
ops per linalg.generic its source op lowers to, in order) runs on the VPU where the placement rule in docs/design.md
admits it. `bound` is the largest (ulp, absolute) difference from the host route that tests/test_family_bounds.py
admits, and `declared` lists every `(input words, host word, device word)` whose bits differ at zero (a signed zero
the ulp metric cannot see), which that test requires exactly. A placed row without a host bound carries the
SHA-256 of its 65,536 result words (little-endian, in input word order). The compiler checks the emitted image
against that digest before publication and the row admits every BF16 word. The digests come from pinned penguin
and agree with the pinned chip profile except for the trigonometric range reduction.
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
    arithmetic_sha256: str = ""
    literals: tuple = ()


ONE, HALF = 0x3F80, 0x3F00
LN2 = 0x3F31
EXP_FLOOR = 0xC300
GELU_C1, GELU_C0 = 0x3D37, 0x3F4C
GELU_STEPS = (
    ("x2", "mul", ("x", "x")), ("x3", "mul", ("x2", "x")), ("cubic", "mul", ("x3", GELU_C1)),
    ("inner", "add", ("x", "cubic")), ("scaled", "mul", ("inner", GELU_C0)),
    ("t", "tanh", ("scaled",)), ("sum", "add", ("t", ONE)), ("gate", "mul", ("sum", HALF)),
    ("y", "mul", ("x", "gate")),
)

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
    Family("sigmoid", source="aten.sigmoid.default", sequence=SIGMOID_STEPS, lowered=SIGMOID_LOWERED,
           arithmetic_sha256="9092b93a73f0c56062330220d7851a77c5a533e0e1545c1e823b7afe056a4abd"),
    Family("tanh", source="aten.tanh.default", sequence=(("y", "tanh", ("x",)),),
           lowered=(("math.tanh", "linalg.yield"),),
           arithmetic_sha256="b3aa936ac8b5591f3cf38ded8b7d383b9c6729a3ab304d0b53f029af55accbc6"),
    Family("sqrt", source="aten.sqrt.default", sequence=(("y", "sqrt", ("x",)),),
           lowered=(("math.sqrt", "linalg.yield"),),
           arithmetic_sha256="7bd5222d1e3af2b82b6a5fc56c3c763fc8d1aa231bd8104790368c663148eed9"),
    Family("reciprocal", source="aten.reciprocal.default", sequence=(("y", "recip", ("x",)),),
           lowered=(("arith.constant", "arith.divf", "linalg.yield"),),
           arithmetic_sha256="c61286dc1754fcd6be2cb578042df5162395050ae300f064206863060e2c0109"),
    Family("rsqrt", source="aten.rsqrt.default", sequence=(("root", "sqrt", ("x",)), ("y", "recip", ("root",))),
           lowered=(("math.rsqrt", "linalg.yield"),),
           arithmetic_sha256="7badbc5277c26e3ef3329c52dbfcfd35000ef98bdeb69ceba98a3da7b3873db4"),
    Family("exp", source="aten.exp.default", sequence=(("y", "exp", ("x",)),),
           lowered=(("math.exp", "linalg.yield"),),
           arithmetic_sha256="2a7c2926e33679d733be4da69c15e9bdd790c9399dcefdbfaa4bc5059a34b59c"),
    Family("exp2", source="aten.exp2.default", sequence=(("y", "exp2", ("x",)),),
           lowered=(("math.exp2", "linalg.yield"),),
           arithmetic_sha256="5e3f0205d1ea7112de5cb0579c6940c01cba4be054aaf3c407325c81911c90c7"),
    Family("log2", source="aten.log2.default", sequence=(("y", "log2", ("x",)),),
           lowered=(("math.log2", "linalg.yield"),),
           arithmetic_sha256="0a375259239eacf82dfb86f7ff3ecd258e6ac41402adacfe28347dbb4aea7a6a"),
    Family("log", source="aten.log.default", sequence=(("exponent", "log2", ("x",)), ("y", "mul", ("exponent", LN2))),
           lowered=(("math.log", "linalg.yield"),),
           arithmetic_sha256="1e750da216ad2a8cc66f35df41f49cf78c55b89065441abe7c2e93f398d4e164"),
    Family("sin", source="aten.sin.default", sequence=(("y", "sin", ("x",)),),
           lowered=(("math.sin", "linalg.yield"),),
           arithmetic_sha256="4d79d2af9d2cf5fe6f843356e3fd35dd76414dbd6990c2666c2ddda4b1e9e925"),
    Family("cos", source="aten.cos.default", sequence=(("y", "cos", ("x",)),),
           lowered=(("math.cos", "linalg.yield"),),
           arithmetic_sha256="0e3fd07a75e0c0dd99727787e388a956fb74b2493da2dc5a47116796692e754d"),
    Family("neg", source="aten.neg.default", sequence=(("y", "sub", (0, "x")),),
           lowered=(("arith.negf", "linalg.yield"),),
           arithmetic_sha256="6b44c107063648f41a57969a38986ae04b84128b1bbd4263d1c6324cfefb695b"),
    Family("pow2", source="aten.pow.Tensor_Scalar", literals=(("exponent", 2),),
           sequence=(("y", "square", ("x",)),),
           lowered=(("arith.mulf", "linalg.yield"),),
           arithmetic_sha256="6f08614d1fe61cbfd7b4f4275808cf1b5e79c4da403194fb08b9a98965ddba17"),
    Family("pow3", source="aten.pow.Tensor_Scalar", literals=(("exponent", 3),),
           sequence=(("y", "cube", ("x",)),),
           lowered=(("arith.constant", "math.powf", "linalg.yield"),),
           arithmetic_sha256="8c1b2ee7b0ff3607f0f8beeea65a102f8dc7c58982fab8090ff291016833625d"),
    Family("pow_half", source="aten.pow.Tensor_Scalar", literals=(("exponent", 0.5),),
           sequence=(("y", "sqrt", ("x",)),),
           lowered=(("arith.constant", "math.powf", "linalg.yield"),),
           arithmetic_sha256="7bd5222d1e3af2b82b6a5fc56c3c763fc8d1aa231bd8104790368c663148eed9"),
    Family("pow_neg1", source="aten.pow.Tensor_Scalar", literals=(("exponent", -1),),
           sequence=(("y", "recip", ("x",)),),
           lowered=(("arith.constant", "math.powf", "linalg.yield"),),
           arithmetic_sha256="c61286dc1754fcd6be2cb578042df5162395050ae300f064206863060e2c0109"),
    Family("pow_neg_half", source="aten.pow.Tensor_Scalar", literals=(("exponent", -0.5),),
           sequence=(("root", "sqrt", ("x",)), ("y", "recip", ("root",))),
           lowered=(("arith.constant", "math.powf", "linalg.yield"),),
           arithmetic_sha256="7badbc5277c26e3ef3329c52dbfcfd35000ef98bdeb69ceba98a3da7b3873db4"),
    Family("silu", source="aten.silu.default", sequence=(*SIGMOID_STEPS, ("y", "mul", ("x", "s"))),
           lowered=SIGMOID_LOWERED,
           arithmetic_sha256="0243686f28718512cfe22cf01367ce36a4a3f80b81cd339be29467e9b4e98e9d"),
    Family("gelu_tanh", source="aten.gelu.default", kwargs=(("approximate", "tanh", "none"),),
           sequence=GELU_STEPS,
           lowered=(("arith.extf", "linalg.yield"),
                    ("arith.constant",) * 4 + ("arith.mulf",) * 3
                    + ("arith.addf", "arith.mulf", "math.tanh", "arith.addf", "arith.mulf", "arith.mulf", "linalg.yield"),
                    ("arith.truncf", "linalg.yield")),
           arithmetic_sha256="ca2fe59039497b5dc9230127bf78bda35ece32e0a03a54c1753aee599973db07"),
    Family("gelu_none", source="aten.gelu.default", kwargs=(("approximate", "none", "none"),),
           sequence=GELU_STEPS,
           lowered=(("arith.extf", "linalg.yield"),
                    ("arith.constant",) * 3 + ("arith.mulf", "math.erf", "arith.addf",
                                              "arith.mulf", "arith.mulf", "linalg.yield"),
                    ("arith.truncf", "linalg.yield")),
           arithmetic_sha256="ca2fe59039497b5dc9230127bf78bda35ece32e0a03a54c1753aee599973db07"),
)

BINARY_KINDS = ("add", "sub", "mul", "min", "max")
UNARY_KINDS = ("recip", "exp", "exp2", "square", "cube", "relu", "sin", "cos", "tanh", "log2", "sqrt")

_BY_OP = {row.op: row for row in FAMILIES if row.op}
_BY_NAME = {row.name: row for row in FAMILIES}
_BY_SOURCE = {}
for _row in FAMILIES:
    if _row.source:
        _BY_SOURCE.setdefault(_row.source, []).append(_row)
if len(_BY_NAME) != len(FAMILIES) or len(_BY_OP) != sum(bool(row.op) for row in FAMILIES):
    raise AssertionError("family names and typed ops must be unique")


def vpu_implementation(row):
    return row.source if _BY_SOURCE[row.source][0] == row else f"vpu.{row.name}"


_BY_IMPLEMENTATION = {vpu_implementation(row): row for row in FAMILIES if row.lowered}

DEVICE_OPS = tuple(row.op for row in FAMILIES if row.op and row.placement == "device")
VPU_SOURCES = tuple(_BY_IMPLEMENTATION)


def family(op_name):
    """The row for a typed op name, or None."""
    return _BY_OP.get(op_name)


def vpu_family(implementation):
    """The standalone VPU row selected by the mixed program, or None."""
    return _BY_IMPLEMENTATION.get(implementation)


def source_families(target):
    """VPU rows declared for this FX target."""
    return _BY_SOURCE.get(target, ())


def source_family(target, name=None):
    """The named VPU row for this FX target, or its default row."""
    if name is None:
        return next(iter(source_families(target)), None)
    row = _BY_NAME.get(name)
    return row if row is not None and row.source == target else None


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
    if _row.lowered and bool(_row.bound) == bool(_row.arithmetic_sha256):
        raise ValueError(f"{_row.name}: expected either a host bound or a full-word digest")
    if _row.arithmetic_sha256 and arity(_row.sequence) != 1:
        raise ValueError(f"{_row.name}: a full-word digest requires one BF16 input")
