"""Reconcile sealed two-call counters, staging traces, and image replay ledgers."""
from collections import Counter
import csv
import json
from pathlib import Path

root = Path('receipts/round16')
for model in ('tinyllama', 'smolvla-prefix', 'smolvla-denoise', 'dit-step'):
    host = json.loads((root / f'before-{model}-host.json').read_text())
    traffic = json.loads((root / f'traffic-before-{model}.json').read_text())
    publication = json.loads((root / f'publication-before-{model}.json').read_text())
    assert host['deployment_sha256'] == traffic['deployment_sha256'] == publication['deployment_sha256']
    first, second = host['invocations']
    for key in first.keys() | second.keys():
        if key != 'imem_write_bytes':
            assert first.get(key) == second.get(key), (model, key)
    assert first['launches'] == traffic['launch_count']
    assert first['classified_write_bytes'] == first['write_bytes']
    assert sum(value for key, value in first.items() if key.endswith('_bytes') and key not in {
        'classified_write_bytes', 'write_bytes', 'read_bytes', 'imem_write_bytes'
    }) == first['write_bytes']
    kinds = Counter()
    with (root / f'before-{model}-staging.tsv').open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            count, size = int(row['writes_per_call']), int(row['bytes_per_write'])
            assert count * size == int(row['bytes_per_call'])
            kinds[row['kind']] += count * size
    immutable = {'direct', 'weight_panel', 'activation_panel', 'vector_pack', 'bias_pack'}
    assert sum(kinds[key] for key in immutable) == first['immutable_parameter_bytes']
    assert sum(value for key, value in kinds.items() if key.startswith('derived_')) == first.get('closed_derivation_bytes', 0)
    headroom = host['driver_window']['bytes'] - host['window_required_bytes'] - host['image_reserve_bytes']
    print(model, 'PASS', 'write', first['write_bytes'], 'read', first['read_bytes'],
          'restaged', first['immutable_parameter_bytes'], 'headroom', headroom)
