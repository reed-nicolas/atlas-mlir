"""Check the measured host and device launch ledgers and summarize named tensors."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

receipt = Path('receipts/round16')
side = sys.argv[1] if len(sys.argv) > 1 else 'before'
models = ('tinyllama', 'smolvla-prefix', 'smolvla-denoise', 'dit-step')
consumers = {}
with (receipt / f'{side}-models.tsv').open('w') as stream:
    table = csv.writer(stream, delimiter='\t', lineterminator='\n')
    table.writerow(('model', 'atlas_ids', 'host_only_ids', 'launches', 'dma_load_bytes', 'dma_store_bytes',
                    'write_bytes', 'read_bytes', 'immutable_parameter_bytes', 'fixed_scale_bytes',
                    'live_scale_bytes', 'compiler_constant_bytes', 'closed_derivation_bytes',
                    'one_time_parameter_bytes', 'unique_weight_panel_bytes', 'ddr_headroom_bytes'))
    for model in models:
        snapshot = json.loads((receipt / f'{side}-{model}-host.json').read_text())
        traffic = json.loads((receipt / f'traffic-{side}-{model}.json').read_text())
        prior = json.loads((Path('receipts/round15') / f'traffic-{model}.json').read_text())
        assert snapshot['deployment_sha256'] == traffic['deployment_sha256']
        if side == 'before':
            assert traffic == prior, model
        count, repeat = snapshot['invocations']
        assert count['launches'] == repeat['launches'] == traffic['launch_count']
        categories = ('immutable_parameter_bytes', 'fixed_scale_bytes', 'live_scale_bytes',
                      'compiler_constant_bytes', 'closed_derivation_bytes')
        headroom = snapshot['driver_window']['bytes'] - snapshot['window_required_bytes'] - snapshot['image_reserve_bytes']
        table.writerow((model, len(traffic['atlas_ids']), len(traffic['host_only_ids']), count['launches'],
                        traffic['dma_load_bytes'], traffic['dma_store_bytes'], count['write_bytes'], count['read_bytes'],
                        *(count.get(key, 0) for key in categories),
                        snapshot['one_time_parameter_load_bytes'], snapshot['unique_weight_panel_bytes'], headroom))

        by_shape = Counter()
        weights = set()
        with (receipt / f'{side}-{model}-staging.tsv').open() as trace:
            for row in csv.DictReader(trace, delimiter='\t'):
                parsed = int(row['bytes_per_call'])
                assert parsed == int(row['writes_per_call']) * int(row['bytes_per_write'])
                by_shape[row['kind']] += parsed
                if row['kind'] == 'weight_panel':
                    weights.add(row['slot'])
        immutable = {'direct', 'weight_panel', 'activation_panel', 'vector_pack', 'bias_pack'}
        assert sum(by_shape[kind] for kind in immutable) == count.get('immutable_parameter_bytes', 0)
        assert sum(by_shape[kind] for kind in by_shape if kind.startswith('derived_')) == count.get('closed_derivation_bytes', 0)
        work = Path('tmp/round16') / side / model
        slots = json.loads((work / 'parameter-map.json').read_text())
        uses = {slot: [] for slot in weights}
        for phase, step in enumerate(slots['steps']):
            for slot in weights.intersection(step['inputs']):
                uses[slot].append((phase, step['target'], [op['op'] for op in step['operations']]))
        parameter_size = sum(item['bytes'] for item in slots['parameters'] if item['name'] in weights)
        returns = json.loads((work / 'compiled/mixed/program.json').read_text())['returns']
        consumers[model] = dict(weight_tensors=len(weights), dense_weight_bytes=parameter_size,
                                weight_panel_bytes=by_shape['weight_panel'],
                                returned_weight_slots=sorted(weights.intersection(returns)),
                                phase_uses=dict(sorted(uses.items())))

(receipt / f'{side}-weight-consumers.json').write_text(json.dumps(consumers, indent=2) + '\n')

with (receipt / f'{side}-tensors.tsv').open('w') as stream:
    ledger = csv.writer(stream, delimiter='\t', lineterminator='\n')
    ledger.writerow(('model', 'tensor', 'slot', 'shape', 'tensor_bytes', 'kind', 'writes_per_call',
                     'bytes_per_write', 'bytes_per_call', 'phase_count'))
    for model in models:
        counts, phases = Counter(), defaultdict(set)
        with (receipt / f'{side}-{model}-staging.tsv').open() as trace:
            for row in csv.DictReader(trace, delimiter='\t'):
                key = tuple(row[field] for field in ('tensor', 'slot', 'shape', 'tensor_bytes', 'kind', 'bytes_per_write'))
                counts[key] += int(row['writes_per_call'])
                phases[key].add(row['phase'])
        for (*tensor, size), count in sorted(counts.items()):
            ledger.writerow((model, *tensor, count, size, count * int(size), len(phases[(*tensor, size)])))
