"""Seal MXU1 hardware fixtures from a native FP8 FX export, independently of compilation."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

from safetensors.torch import load_file, save_file
import torch
from torch.utils._pytree import tree_leaves


# atlas-torchao eea3fae. The replay imports the FX registrations and integer accumulator by name.
SOURCES = {
    'scripts.tile_flow.hw_fixtures': '5ae486e98b682eeeffaa9bd35c8485096a3218615a3a1dc70963e78195b8ea8f',
    'mxu.accum_torch': '68eebd2333ce30c6cc29d9a02308e37ee98646a7fc1941d70e88c3e015e525a9',
    'exporter.atlas_fx_ops': 'eddfb125ab67fc327f72c061e7a576bf8566cefe597f04c2a22dcc6186ba4f2c',
    'reference.ref_numerics': '3d9c8c4284121c6f8b71b75643619b61669796597112cd1969173223eedea470',
    'algos.granularity': '02ba6e6a4bd85116ea16a2d441c70ea69555222a28034044efe075a04d1f2c11',
}
VARIANT = 'numba'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def hardware():
    src = Path(os.environ['ATLAS_TORCHAO_ROOT']).resolve() / 'src'
    paths = {name: src.joinpath(*name.split('.')).with_suffix('.py') for name in SOURCES}
    for name, path in paths.items():
        if digest(path) != SOURCES[name]:
            raise ValueError(f'{path} differs from the pinned hardware reference')
    spec = importlib.util.spec_from_file_location('hw_fixtures', paths.pop('scripts.tile_flow.hw_fixtures'))
    hw = importlib.util.module_from_spec(spec)
    original = sys.path[:]
    try:
        spec.loader.exec_module(hw)
    finally:
        sys.path[:] = original
    for name, path in paths.items():
        if Path(sys.modules[name].__file__).resolve() != path:
            raise ImportError(f'{name} was loaded from outside {src}')
    return hw


def replay(hw, graph):
    """Keep the captured graph except for hardware contractions and BF16 sign clamp."""
    class Hardware(hw.Replay):
        clamps = 0

        def call_function(self, target, args, kwargs):
            if target == torch.ops.aten.relu.default:
                value = args[0] if args else kwargs['self']
                if value.dtype == torch.bfloat16:
                    self.clamps += 1
                    words = value.view(torch.int16)
                    return words.clamp_min(0).view(torch.bfloat16)
            return super().call_function(target, args, kwargs)

    return Hardware(graph, unit='mxu1', compile=False, ipt_variant=VARIANT)


def tensor_digest(value):
    raw = value.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


@torch.no_grad()
def produce(fx, out):
    manifest = json.loads((fx / 'fx_manifest.json').read_text())
    if not manifest.get('native_fp8'):
        raise ValueError('expected a native FP8 export')
    sources = {name: digest(fx / name) for name in ('model.pt2', 'fixtures.safetensors', 'parity.json')}
    for name, sha in sources.items():
        if manifest['files'][name]['sha256'] != sha:
            raise ValueError(f'{name} differs from fx_manifest.json')
    hw = hardware()
    graph = torch.export.load(fx / 'model.pt2').module()
    fixtures = load_file(fx / 'fixtures.safetensors')
    cases = json.loads((fx / 'parity.json').read_text())['cases']
    keys = [k for case in cases for k in case['inputs'] + case['outputs']]
    if not cases or sorted(keys) != sorted(fixtures):
        raise ValueError('parity cases must cover every fixture exactly once')
    goldens, records = {}, []
    for index, case in enumerate(cases):
        inputs, outputs = case['inputs'], case['outputs']
        for role, names in (('input', inputs), ('output', outputs)):
            if not names or names != [f'case_{index}.{role}_{i}' for i in range(len(names))]:
                raise ValueError(f'invalid {role} keys for case {index}')
        args = [fixtures[k] for k in inputs]
        baseline = tree_leaves(hw.Replay(graph).run(*args))
        for name, base in zip(outputs, baseline, strict=True):
            saved = fixtures[name]
            if (base.shape != saved.shape or base.dtype != saved.dtype
                    or tensor_digest(base) != tensor_digest(saved)):
                raise ValueError(f'unchanged graph differs from {name}')
        engine = replay(hw, graph)
        values = tree_leaves(engine.run(*args))
        if not engine.calls:
            raise ValueError('no hardware contractions replayed')
        for name, value in zip(outputs, values, strict=True):
            saved = fixtures[name]
            if value.shape != saved.shape or value.dtype != saved.dtype:
                raise ValueError(f'{name} changed shape or dtype')
            goldens[name] = value.contiguous()
        records.append({'case': index, 'contractions': engine.calls, 'relu_clamps': engine.clamps,
                        'inputs': {k: tensor_digest(fixtures[k]) for k in inputs},
                        'outputs': {k: tensor_digest(goldens[k]) for k in outputs}})
    out.mkdir(parents=True, exist_ok=False)
    target = out / 'goldens.safetensors'
    save_file(goldens, target)
    seal = {'unit': 'mxu1', 'ipt_variant': VARIANT, 'hardware_sources': SOURCES, 'torch': torch.__version__,
            'producer_sha256': digest(Path(__file__)), 'source_sha256': sources, 'baseline_exact': True,
            'goldens_sha256': digest(target), 'cases': records}
    (out / 'seal.json').write_text(json.dumps(seal, indent=2, sort_keys=True) + '\n')
    return seal


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fx', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    produce(args.fx, args.out)
