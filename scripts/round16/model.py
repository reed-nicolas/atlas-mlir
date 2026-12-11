"""Publish and replay the round-15 compiler's authored routes, recording parameter slots."""
import json
from pathlib import Path
import sys

mode, side, model = sys.argv[1:]
sys.argv[1:] = [side, model]
work = Path('tmp/round16') / side / model


def record(mixed, *args, **kwargs):
    adapter = mixed.adapter
    original_layout = authored_application._layout

    def layout(*args, **kwargs):
        result = original_layout(*args, **kwargs)
        deployment, _, _, _, offsets = result
        steps = []
        for step, region in zip(mixed.graph.steps, mixed.manifest['regions'], strict=True):
            operations = []
            for key in region['operations']:
                op = adapter.nodes[key]
                operations.append(dict(id=key, op=op.name,
                                       sites=[site.data for site in op.attributes.get('prov.original_sites', ())],
                                       inputs=[slots.get(value) for value in op.operands],
                                       outputs=[slots.get(value) for value in op.results]))
            steps.append(dict(target=step.target, inputs=list(step.inputs), outputs=list(step.outputs),
                              operations=operations))
        params = [dict(name=slot, address=deployment['parameters']['address'] + offset,
                       bytes=adapter.constants[slot].nbytes, shape=list(adapter.constants[slot].shape))
                  for slot, offset in offsets.items()]
        (work / 'parameter-map.json').write_text(json.dumps(dict(parameters=params, steps=steps)))
        return result

    slots = {value: key for key, value in adapter.slots.items()}
    authored_application._layout = layout
    try:
        return publish(mixed, *args, **kwargs)
    finally:
        authored_application._layout = original_layout


def run(name):
    path = Path('scripts/round13') / name
    source = path.read_text().replace('tmp/round13', 'tmp/round16').replace('round13/', 'round16/')
    exec(compile(source, str(path), 'exec'), {'__name__': '__main__'})


if mode == 'publish':
    from atlas_mlir_native import authored_application

    publish = authored_application.publish_application
    authored_application.publish_application = record
    run('publish-model.py')
elif mode == 'replay':
    run('model-traffic.py')
else:
    raise ValueError(mode)
