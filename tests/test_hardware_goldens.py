"""Exercise the independent producer on saved native FX, without a compiler or image."""
import importlib.util
import json
from pathlib import Path

import pytest
from safetensors.torch import load_file, save_file
import torch


SOURCE = Path(__file__).resolve().parents[1] / 'python/atlas_mlir/exactness/goldens.py'
spec = importlib.util.spec_from_file_location('goldens', SOURCE)
goldens = importlib.util.module_from_spec(spec)
spec.loader.exec_module(goldens)


def test_relu_clamps_only_bf16_sign_bits():
    words = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    x = words.view(torch.bfloat16)
    graph = torch.export.export(torch.nn.ReLU(), (x,)).module()
    actual = goldens.replay(goldens.hardware(), graph).run(x).view(torch.int16)
    assert torch.equal(actual[:32768], words[:32768])
    assert not actual[32768:].any()
    assert not torch.equal(torch.relu(x).view(torch.int16), actual)


def test_native_fixtures_and_short_cancellation(tmp_path):
    hw = goldens.hardware()
    # The reset panel from test_quantized_sections. The old variant misses by one word.
    a = torch.tensor([[0x50, 0xd0, 0x09, 0x88] + [0] * 28], dtype=torch.uint8)
    b = torch.tensor([[0x50, 0x50, 0x09, 0x0a] + [0] * 28], dtype=torch.uint8)
    assert hw.accumulate(a, b, 'mxu1', compile=False, ipt_variant='model47').item() == 0x3681

    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('weight', b.repeat(2, 1))
            self.register_buffer('exponent', torch.tensor([[0], [-1]], dtype=torch.int32))
            self.register_buffer('bias', torch.tensor([0, 0.1875], dtype=torch.bfloat16))

        def forward(self, x):
            result = torch.ops.atlas.qlinear.default(
                x, self.exponent[0], self.weight, self.exponent, self.bias, 'bfloat16', 'atlas_e4m3')
            return torch.relu(result)

    model = Linear()
    torch.export.save(torch.export.export(model, (a,)), tmp_path / 'model.pt2')
    second = a.clone()
    second[:, 1:] = 0
    cases, tensors = [], {}
    for index, x in enumerate((a, second)):
        src, dst = f'case_{index}.input_0', f'case_{index}.output_0'
        cases.append({'inputs': [src], 'outputs': [dst]})
        tensors[src], tensors[dst] = x, model(x)
    (tmp_path / 'parity.json').write_text(json.dumps({'cases': cases}))

    def save():
        save_file(tensors, tmp_path / 'fixtures.safetensors')
        files = {k: {'sha256': goldens.digest(tmp_path / k)}
                 for k in ('model.pt2', 'parity.json', 'fixtures.safetensors')}
        (tmp_path / 'fx_manifest.json').write_text(json.dumps({'native_fp8': True, 'files': files}))

    save()
    out = tmp_path / 'results'
    seal = goldens.produce(tmp_path, out)
    assert seal == json.loads((out / 'seal.json').read_text())
    assert seal['goldens_sha256'] == goldens.digest(out / 'goldens.safetensors')
    assert seal['ipt_variant'] == 'numba' and seal['baseline_exact']
    assert [row['relu_clamps'] for row in seal['cases']] == [1, 1]
    result = load_file(out / 'goldens.safetensors')
    assert result['case_0.output_0'].view(torch.int16)[0, 0] == 0x3680
    assert result['case_1.output_0'].tolist() == [[64., 32.]]
    assert tensors['case_1.output_0'][0, 1] == 32.25  # RNE bias differs

    tensors['case_1.output_0'].view(torch.uint8)[0, 0] ^= 1
    save()
    with pytest.raises(ValueError, match='unchanged graph differs from case_1'):
        goldens.produce(tmp_path, tmp_path / 'bad')
    (tmp_path / 'parity.json').write_text('{}')
    with pytest.raises(ValueError, match='parity.json differs'):
        goldens.produce(tmp_path, tmp_path / 'bad')
