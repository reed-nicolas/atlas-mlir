"""Atlas's declarations of atlas-torchao's activation quantizer and FP8 linear as contract operations.

Atlas declares the mappings and binds the calls it can run; model2MLIR imports them and Merlin applies them.
A call outside the declared domain stays unbound. The weights' per-row int32 exponents are bound as stored.
atlas::qlinear adds its BF16 bias with round to nearest even, so the product declares
`bias_add: binary32_nearest_even`, and a device lowering of it must add the bias that way, not truncate.
"""
import copy
import dataclasses

QUANTIZE, PRODUCT, TILE = "vpu_quantize_static", "mxu1_matmul", (32, 32)
SOURCES = {"m2m_contract.quantize": "atlas.quantize_act.default", "m2m_contract.scaled_tile": "atlas.qlinear.default"}


def contract_design(design):
    """``design`` with the static activation quantizer and the operand scales and bias of the MXU1 product."""
    from merlin.contracts import signed, unsigned

    software, numerics = copy.deepcopy(design.software), copy.deepcopy(design.numerics)
    numerics["formats"].update(scale=unsigned(8), exponent=signed(32))
    numerics.setdefault("maps", {})["fp8_quantize_static"] = {
        "inputs": ["result"], "results": ["operand", "scale"], "policy": {
            "model": {"engine": "static_fp8_quantize", "version": 1},
            "operand_scale": {"codec": "E8M0", "elements": TILE[0] * TILE[1], "bias": 127, "nonfinite_code": 255,
                              "encode": "the static exponent plus bias, fixed at export",
                              "decode": "2**(code - bias), for codes 0 through 254"},
            "input_scale_direction": "divide",
            "codes": {"format": "fp8.e4m3.raw", "rounding": "rne", "finite_max": 448,
                      "subnormal": "flush_to_positive_zero", "nan": "positive_zero", "infinity": "saturate"}}}
    software["mappings"][QUANTIZE] = {
        "operation": "map", "tile": list(TILE), "arithmetic": "fp8_quantize_static",
        "operand_storage": "vmem", "result_storage": "vmem",
        "stages": [{"role": "load", "instruction": "VLOAD", "controls": []},
                   {"role": "encode", "instruction": "VFP8PACK", "controls": []},
                   {"role": "store", "instruction": "VSTORE", "controls": []}]}
    reduction = numerics["reductions"][software["mappings"][PRODUCT]["reduction"]]["policy"]
    reduction["scale"] = {**reduction["scale"], "bias_add": "binary32_nearest_even", "operands": {
        "lhs": {"format": "scale", "codec": "E8M0", "bias": 127, "elements": TILE[0] * TILE[1]},
        "rhs": {"format": "exponent", "codec": "exponent", "elements": TILE[1]}}}
    return dataclasses.replace(design, software=software, numerics=numerics)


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
    """Bind atlas::quantize_act and atlas::qlinear calls on one Atlas tile to ``design``'s contracts.

    Declaring the same design again is a no-op; declaring a different design in the same process is refused.
    With ``graph``, the calls bind only if every edge between a bindable quantizer and its readers binds at
    both ends; otherwise the graph keeps the legacy representation until the next declaration.
    """
    from m2m.contract_tile import bind_operator

    if design.sha256 not in _DECLARATIONS:
        _DECLARATIONS[design.sha256] = _declarations(design)
    quantize, product = _DECLARATIONS[design.sha256]
    _WITHHELD[0] = False
    _WITHHELD[0] = graph is not None and not _edges_bind(graph, quantize, product)
    bind_operator("atlas::quantize_act", "quantize", quantize)
    bind_operator("atlas::qlinear", "scaled_tile", product)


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

    return quantize, product
