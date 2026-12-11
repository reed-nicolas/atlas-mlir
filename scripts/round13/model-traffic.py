from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
from atlas_mlir_native.limits import functional_instruction_limit

lane = Path.cwd()
side, name = sys.argv[1:]
out = lane / 'tmp/round13' / side / name
app = out / 'compiled/application'
raw = (app / 'deployment.json').read_bytes()
deployment = json.loads(raw)
publication = json.loads((lane / 'receipts' / f'round13/publication-{side}-{name}.json').read_text())
assert publication['deployment_sha256'] == sha256(raw).hexdigest()
sequences = json.loads((out / 'launch-sequence.json').read_text())
assert [len(seq) for seq in sequences] == [call['launches_per_invocation'] for call in deployment['calls']]
usage = Counter(index for seq in sequences for index in seq)
images = deployment['provider']['images']
assert set(usage) == set(range(len(images)))
if residency := deployment['provider'].get('imem_residency'):
    assert residency['calls'] == [[phase, [images[index]['path'] for index in seq]]
                                   for phase, seq in enumerate(sequences) if seq]
identity = penguin_identity()
binary = Path(identity['binary'])
limit = functional_instruction_limit()


def run(item):
    index, image = item
    relative = Path(image['path'])
    assert relative.parts == ('tiles', str(index), 'program.bin')
    payload = (app / relative).read_bytes()
    assert len(payload) == image['bytes'] and sha256(payload).hexdigest() == image['sha256']
    result = run_program(payload, binary=binary, scratch=out, interlocked=True, timeout=240, vmem_fill=0)
    assert result.halted and result.halt in ('ecall', 'ebreak'), (name, index, result.stop, result.error)
    assert 0 < result.instructions + 2 * bool(residency) <= limit
    counts = Counter()
    bounds = deployment['provider']['window']
    for event in result.dma:
        if event['mem'] == 'dram':
            assert bounds['address'] <= event['addr'] < event['addr'] + event['bytes'] <= bounds['address'] + bounds['bytes']
        counts[event['op']] += event['bytes']
    return dict(index=index, sha256=image['sha256'], launches=usage[index], instructions=result.instructions,
                load_bytes=counts['load'], store_bytes=counts['store'])

with ThreadPoolExecutor(max_workers=4) as pool:
    records = list(pool.map(run, enumerate(images)))
assert sum(usage.values()) == publication['launch_count']
record = dict(**publication, penguin=identity, dma_load_bytes=sum(x['launches'] * x['load_bytes'] for x in records),
              dma_store_bytes=sum(x['launches'] * x['store_bytes'] for x in records), images=records)
(lane / 'receipts' / f'round13/traffic-{side}-{name}.json').write_text(json.dumps(record, indent=2) + '\n')
print(name, len(record['atlas_ids']), len(record['host_only_ids']), record['launch_count'],
      record['dma_load_bytes'], record['dma_store_bytes'], sep='\t')
