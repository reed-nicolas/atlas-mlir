"""Atlas's declarations of atlas-torchao's activation quantizer and FP8 linear as contract operations.

The Atlas spec declares the mappings; Atlas binds the calls it can run, model2MLIR imports them, and Merlin applies them.
A call outside the declared domain stays unbound. The weights' per-row int32 exponents are bound as stored.
The product declares the device's truncating BF16 bias add (`bias_add: binary32_toward_zero`), where
atlas::qlinear rounds to nearest even, so a biased product follows the device.
aten.relu on one BF16 tile binds to VRELU, which gives +0 for -0 and negative NaNs where torch keeps them.
"""
QUANTIZE, PRODUCT, RELU, TILE = "vpu_quantize_static", "mxu1_matmul", "vpu_relu", (32, 32)


def contract_tables(design):
    """The result words of VRELU for every BF16 input word, as Merlin's reference evaluates ``RELU``."""
    import numpy as np

    words = np.arange(1 << 16, dtype="<u2")
    return {(design.name, RELU): np.where(words & 0x8000, 0, words).astype("<u2").tobytes()}


_DECLARATIONS = {}


def declare_contracts(design):
    """Bind atlas::quantize_act, atlas::qlinear, and aten.relu calls on one Atlas tile to ``design``'s contracts.

    Declaring the same design again is a no-op; declaring a different design in the same process is refused.
    """
    from m2m.contract_tile import bind_operator

    if design.sha256 not in _DECLARATIONS:
        _DECLARATIONS[design.sha256] = _declarations(design)
    quantize, product, relu = _DECLARATIONS[design.sha256]
    bind_operator("atlas::quantize_act", "quantize", quantize)
    bind_operator("atlas::qlinear", "scaled_tile", product)
    bind_operator("aten::relu", "map", relu)


def _declarations(design):
    import torch
    from m2m.contract_tile import Binding
    from merlin.compiler.interface.tiles import contract_digest, signature

    def binding(mapping, scaled, operands, **configuration):
        inputs, outputs = signature(design, mapping, scaled=scaled, operands=len(operands))
        return Binding(design.name, mapping, design.sha256, contract_digest(design, mapping), operands,
                       tuple(map(str, inputs)), tuple(map(str, outputs)), configuration)

    def quantize(args, kwargs):
        x, mode, reduce, _, exponent, *_ = args
        if (mode, reduce, x.dtype, tuple(x.shape)) == ("static", "tensor", torch.bfloat16, TILE) \
                and -127 <= exponent <= 127:
            return binding(QUANTIZE, False, (0,), scale_code=exponent + 127)
        return None

    def product(args, kwargs):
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
