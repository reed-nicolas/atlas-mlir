"""Atlas's declarations of atlas-torchao's activation quantizer and FP8 linear as contract operations.

The Atlas spec declares the mappings; Atlas binds the calls it can run, model2MLIR imports them, and Merlin applies them.
A call outside the declared domain stays unbound. The weights' per-row int32 exponents are bound as stored.
The product declares the device's truncating BF16 bias add (`bias_add: binary32_toward_zero`), where
atlas::qlinear rounds to nearest even, so a biased product follows the device.
aten.relu on one BF16 tile binds to VRELU, which gives +0 for -0 and negative NaNs where torch keeps them.
"""
QUANTIZE, PRODUCT, RELU, TILE = "vpu_quantize_static", "mxu1_matmul", "vpu_relu", (32, 32)
SOURCES = {"m2m_contract.quantize": "atlas.quantize_act.default", "m2m_contract.scaled_tile": "atlas.qlinear.default"}


def contract_tables(design):
    """The result words of VRELU for every BF16 input word, as Merlin's reference evaluates ``RELU``."""
    import numpy as np

    words = np.arange(1 << 16, dtype="<u2")
    return {(design.name, RELU): np.where(words & 0x8000, 0, words).astype("<u2").tobytes()}


def configuration(target, literals):
    """The configuration of an authenticated call these declarations bind, or None for a call they leave unbound."""
    if target == SOURCES["m2m_contract.quantize"]:
        exponent = literals.get("static_exp")
        if ([literals.get(key) for key in ("mode", "reduce", "rule", "code_dtype")] == ["static", "tensor", "ref", "uint8"]
                and type(exponent) is int and -127 <= exponent <= 127):
            return {"scale_code": exponent + 127}
    elif target == SOURCES["m2m_contract.scaled_tile"]:
        literals = dict(literals)
        if literals.pop("bias", None) is None and literals == {"out_dtype": "bfloat16", "weight_format": "atlas_e4m3"}:
            return {}
    return None


_DECLARATIONS = {}
_WITHHELD = [False]


def declare_contracts(design, graph=None):
    """Bind atlas::quantize_act, atlas::qlinear, and aten.relu calls on one Atlas tile to ``design``'s contracts.

    Declaring the same design again is a no-op; declaring a different design in the same process is refused.
    With ``graph``, the calls bind only if every edge between a bindable quantizer and its readers binds at
    both ends; otherwise the graph keeps the legacy representation until the next declaration.
    """
    from m2m.contract_tile import bind_operator

    if design.sha256 not in _DECLARATIONS:
        _DECLARATIONS[design.sha256] = _declarations(design)
    quantize, product, relu = _DECLARATIONS[design.sha256]
    _WITHHELD[0] = False
    _WITHHELD[0] = graph is not None and not _edges_bind(graph, quantize, product)
    bind_operator("atlas::quantize_act", "quantize", quantize)
    bind_operator("atlas::qlinear", "scaled_tile", product)
    bind_operator("aten::relu", "map", relu)


def _edges_bind(graph, quantize, product):
    """Whether each bound quantizer's codes and exponent are read only as the activation of bound linears,
    and each bound linear reads its activation from a bound quantizer."""
    import operator

    from torch.fx.node import map_arg

    def declared(node, declare):
        fake = lambda arg: arg.meta.get("val")  # noqa: E731
        return declare(map_arg(node.args, fake), map_arg(dict(node.kwargs), fake)) is not None

    calls = {"atlas.quantize_act.default": quantize, "atlas.qlinear.default": product}
    bound = {node for node in graph.nodes if node.op == "call_function" and str(node.target) in calls
             and declared(node, calls[str(node.target)])}
    for node in bound:
        if str(node.target) == "atlas.quantize_act.default":
            for item in node.users:
                if item.target is not operator.getitem or any(
                        user not in bound or str(user.target) != "atlas.qlinear.default" or user.kwargs
                        or [i for i, arg in enumerate(user.args) if arg is item] != [item.args[1]]
                        for user in item.users):
                    return False
        elif not all(getattr(arg, "target", None) is operator.getitem and arg.args[1] == index
                     and arg.args[0] in bound for index, arg in enumerate(node.args[:2])) \
                or node.args[0].args[0] is not node.args[1].args[0]:
            return False
    return True


def _declarations(design):
    import torch
    from m2m.contract_tile import Binding
    from merlin.compiler.interface.tiles import contract_digest, signature

    def binding(mapping, scaled, operands, **configuration):
        inputs, outputs = signature(design, mapping, scaled=scaled, operands=len(operands))
        return Binding(design.name, mapping, design.sha256, contract_digest(design, mapping), operands,
                       tuple(map(str, inputs)), tuple(map(str, outputs)), configuration)

    def quantize(args, kwargs):
        if _WITHHELD[0]:
            return None
        x, mode, reduce, rule, exponent, code_dtype, *_ = args
        if (mode, reduce, rule, code_dtype, x.dtype, tuple(x.shape)) == (
                "static", "tensor", "ref", "uint8", torch.bfloat16, TILE) and -127 <= exponent <= 127:
            return binding(QUANTIZE, False, (0,), scale_code=exponent + 127)
        return None

    def product(args, kwargs):
        if _WITHHELD[0]:
            return None
        x, x_exp, w, w_exp, bias, out_dtype, weight_format = args
        if ((out_dtype, weight_format, tuple(x.shape), tuple(x_exp.shape), tuple(w.shape), tuple(w_exp.shape))
                == ("bfloat16", "atlas_e4m3", TILE, (), TILE, (TILE[0], 1))
                and (bias is None or (bias.dtype, tuple(bias.shape)) == (torch.bfloat16, TILE[1:]))):
            return binding(PRODUCT, True, tuple(range(4 if bias is None else 5)))
        return None

    def relu(args, kwargs):
        (x,) = args
        return binding(RELU, False, (0,)) if (x.dtype, tuple(x.shape)) == (torch.bfloat16, TILE) else None

    return quantize, product, relu
