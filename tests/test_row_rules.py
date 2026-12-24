"""Authored row recognition on exported FX, before decomposition."""

import pytest
import torch
from m2m.quantize.authored import rewrite

from atlas_mlir_native.row_rules import RowQuantizer, softmax_rules


def _capture(model, x):
    # Distinct stand-ins make the selected rule and its operands visible after export.
    quantizer = RowQuantizer(torch.mul, torch.add, extra_rules=softmax_rules(torch.neg))
    graph, sites = rewrite(torch.export.export(model, (x,)), quantizer)
    assert any(site["status"] == "replaced" for site in sites)
    return torch.export.export(graph, (x,))


def test_softmax_is_one_authored_call_before_decomposition(tmp_path):
    x = (torch.arange(65).float() / 16 - 2)[None, :]
    ep = _capture(torch.nn.Softmax(dim=-1), x)
    path = tmp_path / "softmax.pt2"
    torch.export.save(ep, path)
    restored = torch.export.load(path)
    call, = (n for n in restored.graph.nodes if n.op == "call_function")
    assert call.target == torch.ops.aten.neg.default
    assert torch.equal(restored.module()(x), -x)
    with pytest.raises(ValueError, match="last axis"):
        _capture(torch.nn.Softmax(dim=0), x)


def test_internal_softmax_uses_the_same_rule():
    class Softmax(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten._softmax.default(x, -1, False)

    x = torch.randn(2, 4, dtype=torch.bfloat16)
    assert torch.equal(_capture(Softmax(), x).module()(x), -x)


def test_layer_norm_keeps_the_exported_epsilon(tmp_path):
    class Normalize(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.layer_norm.default(x, [512], None, None, 1e-6, False)

    x = torch.randn(1, 512, dtype=torch.bfloat16)
    path = tmp_path / "norm.pt2"
    torch.export.save(_capture(Normalize(), x), path)
    restored = torch.export.load(path)
    call, = (n for n in restored.graph.nodes if n.op == "call_function")
    assert call.target == torch.ops.aten.add.Tensor
    assert call.args[1] == 1e-6
    assert torch.equal(restored.module()(x), x + 1e-6)


class _Decomposed(torch.nn.Module):
    def __init__(self, axis=-1, power=2, shared=False):
        super().__init__()
        self.axis, self.power, self.shared = axis, power, shared

    def forward(self, x):
        mean = x.pow(self.power).mean([self.axis], keepdim=True)
        result = x * torch.rsqrt(mean + 1e-5)
        return (result, mean) if self.shared else result


def test_rms_norm_recognizes_the_whole_chain_and_the_direct_call():
    x = torch.randn(1, 512)
    direct = torch.nn.RMSNorm(512, eps=1e-5, elementwise_affine=False)
    for model, count in [(_Decomposed(), 5), (direct, 1)]:
        exported = _capture(model, x)
        call, = (n for n in exported.graph.nodes if n.op == "call_function")
        assert call.target == torch.ops.aten.mul.Tensor
        assert len(call.meta["custom"]["m2m_lineage"]) == count
        assert call.args[1] == 1e-5
        assert torch.equal(exported.module()(x), x * 1e-5)


@pytest.mark.parametrize("model", [_Decomposed(axis=0), _Decomposed(power=3), _Decomposed(shared=True),
                                  torch.nn.LayerNorm(512), torch.nn.RMSNorm(512)])
def test_other_reductions_and_affine_parameters_are_not_absorbed(model):
    with pytest.raises(ValueError, match="no candidate matched"):
        _capture(model, torch.randn(1, 512))


def test_implicit_rms_epsilon_uses_the_accumulation_type():
    x = torch.full((1, 512), 2.0**-10, dtype=torch.bfloat16)
    default = torch.nn.RMSNorm(512, elementwise_affine=False)
    expected = torch.finfo(torch.float32).eps
    assert torch.equal(default(x), torch.nn.functional.rms_norm(x, [512], eps=expected))
    assert not torch.equal(default(x), torch.nn.functional.rms_norm(x, [512], eps=torch.finfo(x.dtype).eps))
    call, = (n for n in _capture(default, x).graph.nodes if n.op == "call_function")
    assert call.args[1] == expected
