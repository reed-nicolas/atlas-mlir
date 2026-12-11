from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from atlas_mlir.deploy_authored import AuthoredStages
from atlas_mlir.deploy import board_settings
from atlas_mlir.deployment_pmu import deploy_memory
from atlas_mlir.toolchain import bin_dir, data_root
from atlas_mlir_native import authored_application
from atlas_mlir_native.export_loader import load_export
from atlas_mlir_native.mixed import compile_mixed

lane = Path.cwd()
side, name = sys.argv[1:]
out = lane / 'tmp/round13' / side / name
out.mkdir(parents=True, exist_ok=True)
stages = AuthoredStages()
source, bundle, _ = stages.admit(lane / 'tmp/round13/saved' / name, out)
print('CAPTURED', name, flush=True)
clock = board_settings('ddr')['clock_hz']
memory = None
if name == 'tinyllama':
    catalog = lane.parents[1] / 'integration/merlin/examples/designs/atlas/sims/fpga-sim.json'
    profile, = [row for row in json.loads(catalog.read_text())['options'] if row['name'] == 'firesim-atlas-tl100']
    profile_path = out / 'profile.json'
    profile_path.write_text(json.dumps(profile) + '\n')
    memory = deploy_memory(profile_path)
    clock = board_settings('ddr', f2_pmu=True)['clock_hz']
mixed = compile_mixed(bundle, out / 'compiled/mixed', design=stages.design, program='forward',
                      authored=True, policy_sha=source.metadata['policy_sha256'], target_memory=memory)
print('COMPILED', name, flush=True)
application = out / 'compiled/application'
layout = authored_application._layout

def record_layout(*args, **kwargs):
    result = layout(*args, **kwargs)
    (out / 'launch-sequence.json').write_text(json.dumps(kwargs['sequences']) + '\n')
    return result

authored_application._layout = record_layout
authored_application.publish_application(mixed, stages.design, application, clock=clock, binaries=bin_dir(),
                                        runtime=data_root() / 'runtime', target_memory=memory)
print('PUBLISHED', name, flush=True)
placements = defaultdict(set)
for step in mixed.manifest['regions']:
    for key in step['operations']:
        op = mixed.adapter.nodes[key]
        placements[step['target']].update(site.data for site in op.attributes.get('prov.original_sites', ()))
raw = (application / 'deployment.json').read_bytes()
deployment = json.loads(raw)
for call in deployment['calls']:
    if call['placement'] != 'accelerator':
        continue
    placements['device'].update(call.get('source_sites', ()))
    placements['device'].update(call.get('source_families', ()))
    placements['device'].update(call.get('elided_sites', ()))
    if site := call.get('fused_producer_site'):
        placements['device'].add(site)
    if folded := call.get('repeated_permutation'):
        placements['device'].add(folded['site'])
summary = dict(name=name, deployment_sha256=sha256(raw).hexdigest(), memory_profile=memory,
               atlas_ids=sorted(placements['device']), host_only_ids=sorted(placements['host'] - placements['device']),
               launch_count=sum(call['launches_per_invocation'] for call in deployment['calls']))
receipt = lane / 'receipts' / f'round13/publication-{side}-{name}.json'
receipt.write_text(json.dumps(summary, indent=2) + '\n')
