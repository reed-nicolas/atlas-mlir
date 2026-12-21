"""Replay the authored pack against the exporter's two original results."""

import pytest
import torch
from m2m.quantize.authored import AuthoredQuantizer, rewrite

from atlas_mlir.torchao import activate
from atlas_mlir_native import export_capture as capture


class Pack(torch.nn.Module):
    def forward(self, x):
        return torch.ops.atlas.quantize_act.default(x, "static", "tensor", "ref", -6, "uint8")


def test_fp32_rounds_to_bf16_before_pack(tmp_path):
    activate()
    from exporter import atlas_fx_ops  # register the native overload
    # Just above an E4M3 tie, still a tie after BF16 rounding.
    x = torch.tensor([1.06251, -1.06251, 1.07, 0.0]).repeat(1, 50, 8)
    source = torch.export.export(Pack(), (x,))
    assert any(n.target == atlas_fx_ops.quantize_act._opoverload for n in source.graph.nodes)
    rule = capture.pack_rule({"exponent": [-127, 127]})
    model, _ = rewrite(source, AuthoredQuantizer([rule]))
    path = tmp_path / "pack.pt2"
    torch.export.save(torch.export.export(model, (x,)), path)
    deployed = torch.export.load(path)
    codes, exponent = deployed.module()(x)
    expected, scale = Pack()(x)
    assert torch.equal(codes.view(torch.uint8), expected)
    assert torch.equal(exponent, scale)
    pack, = (n for n in deployed.graph.nodes if n.target == torch.ops.atlas_contract.pack_fp8.default)
    assert pack.args[0].target == torch.ops.aten._to_copy.default
    assert pack.args[0].kwargs == {"dtype": torch.bfloat16}
    with pytest.raises(ValueError, match="CPU BF16 or FP32"):
        rewrite(torch.export.export(Pack(), (x.half(),)), AuthoredQuantizer([rule]))
