"""Deploy a frozen, completely outlined device entry through the authored kit stages."""
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import operator
import runpy

from . import deployment_gate, deployment_kit, deployment_link
from .deploy import Refusal, check_hashes, digest
from .toolchain import data_root


def supports(source):
    """Select before compilation. Failures after selection never fall back to another provider."""
    from .export_intake import load_saved_program
    import torch

    sites = source.metadata['policy']['sites']
    if not sites:
        return False
    for site in sites.values():
        if site['kind'] != 'linear' or site['activation']['mode'] != 'static':
            return False
        n, k = site['weight']['codes_shape']
        if k % 32 or n % 32:
            return False
    for case in source.fixtures:
        if any(len(rows) != 1 or rows[0].dtype != 'BF16' for rows in (case.inputs, case.outputs)):
            return False
        if any(len(t.shape) != 2 or t.shape[0] != 32 or t.shape[1] % 32
               for t in (case.inputs[0], case.outputs[0])):
            return False
    program, _ = load_saved_program(source)
    allowed = {operator.getitem, torch.ops.atlas.quantize_act.default, torch.ops.atlas.qlinear.default,
               torch.ops.aten.relu.default}
    return all(node.op in ('placeholder', 'output') or node.op == 'call_function' and node.target in allowed
               for node in program.graph.nodes)


def _panels(data):
    import torch

    matrix = torch.frombuffer(bytearray(data), dtype=torch.uint16).reshape(32, -1)
    return tuple(part.contiguous().numpy().tobytes() for part in matrix.split(32, dim=1))


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, record):
    path.write_text(json.dumps(record, indent=2) + '\n')


@dataclass
class PlacedStages:
    design: object
    source: object
    jtag: bool
    fixture: int = 0

    objects = staticmethod(deployment_link.with_simulation_objects)
    bind = staticmethod(deployment_gate.bind)
    link = staticmethod(deployment_link.link)
    package = staticmethod(deployment_kit.package)

    def for_fixture(self, fixture):
        return replace(self, fixture=fixture)

    def admit(self, export, out):
        from atlas_mlir_native.export_capture import capture

        self.source.verify_unchanged()
        capture(data_root(), self.design, export, out / 'capture', fixture=self.fixture)
        return out

    def build(self, out):
        from atlas_mlir_native.authored_application import publish_placed
        from merlin.oot.grading.probe import compile as compile_oot
        from merlin.oot.placement import PlacedProgram
        from merlin.oot.repository import hooks
        from merlin.runtime.device_image import emit_image_call, image_binder, link_image_calls, load_image
        from merlin.verification.numerical import load_program
        from .deploy import board_settings
        from .exactness.penguin_model import penguin_binary

        root, bundle = data_root(), out / 'capture/bundle'
        lowered, compiled = out / 'lowered', out / 'compiled'
        report = hooks.lower(root, bundle, [self.design], lowered, check_level='final',
                             elements=frozenset({'bf16', 'f8E4M3FN'}))
        if not (report['ok'] and report['quantization']['admitted'] and report['programs']['forward']['check']):
            raise Refusal('authored placement did not pass final verification')
        interface = lowered / 'forward/interface.mlir'
        placed = PlacedProgram(interface.read_text(), self.design)
        context = lowered / 'forward/context.json'
        if self.jtag:
            _write(context, dict(_read(context), atlas_placement='onchip'))
        compile_oot(root, interface, compiled / 'image', context=context)
        receipt = compiled / 'image/compile.json'
        linked = compiled / 'linked.mlir'
        image = load_image(receipt, self.design)
        group = image.record.get('connected_image', {})
        if not placed.dispatches or group.get('dispatches') != list(range(len(placed.dispatches))):
            raise Refusal('expected one connected placed image covering every dispatch')
        self.signature = emit_image_call(interface, receipt, linked, design=self.design)
        self.runner = penguin_binary()
        binder = image_binder(root, design=self.design, penguin=self.runner)
        self.invoke = link_image_calls(linked, design=self.design, bind=binder)
        self.image = image
        manifest, = _read(bundle / 'bundle.json')['programs']
        rows = manifest['arguments']
        values = load_program(bundle, 'forward', io_only=True).arguments
        self.arguments = tuple(value.tobytes() for value in values)
        self.live = [row['index'] for row in rows if row['kind'] == 'input']
        self.input_bytes = self.source.fixtures[self.fixture].inputs[0].read_bytes()
        if tuple(self.arguments[i] for i in self.live) != _panels(self.input_bytes):
            raise Refusal('placed live input differs from the selected fixture')
        settings = board_settings('onchip' if self.jtag else 'ddr')
        publish_placed(compiled / 'application', image, receipt, interface, rows, values, self.invoke,
                       clock=settings['clock_hz'], onchip=self.jtag)
        self.hashes = {str(path): digest(path) for path in (
            interface, context, linked, out / 'capture/source.json', bundle / 'bundle.json',
            compiled / 'application/manifest.json', self.runner)}
        self.hashes[str(receipt)] = image.compile_sha256
        for name, entry in manifest['files'].items():
            self.hashes[str(bundle / 'forward' / name)] = entry['sha256']
        for key in ('path', 'abi'):
            device = image.record['device_image']
            self.hashes[str(receipt.parent / device[key])] = device['sha256' if key == 'path' else 'abi_sha256']

    def measure(self, context, out):
        source = _read(out / 'capture/source.json')
        seal = out / 'capture/goldens/seal.json'
        self.hashes[str(seal)] = source['golden_seal_sha256']
        self.hashes[str(seal.with_name('goldens.safetensors'))] = _read(seal)['goldens_sha256']
        check_hashes(self.hashes)
        if (source['fixture'] != self.fixture or source['source_files'] != self.source.inventory
                or source['bundle_sha256'] != digest(out / 'capture/bundle/bundle.json')):
            raise Refusal('placed capture differs from the selected source')
        sites = [r['site'] for r in source['reports'] if r['status'] == 'replaced']
        if set(sites) != set(source['lineage']) or len(sites) != len(source['reports']):
            raise Refusal('placed image must cover every authored site')
        self.sites = sites
        context.update(authored_export=self.source, fixture=self.fixture, authored_hashes=self.hashes,
                       placed=self.image.compile_sha256)
        deployment_link.objects(context)

    def reference(self, context):
        import numpy as np
        import torch
        from safetensors.torch import load_file

        check_hashes(self.hashes)
        out = context['out']
        directory = out / 'capture/goldens'
        seal = _read(directory / 'seal.json')
        case = self.source.fixtures[self.fixture]
        output, = case.outputs
        value = load_file(directory / 'goldens.safetensors')[output.name].view(torch.uint16).numpy()
        expected = seal['cases'][self.fixture]
        if (expected['inputs'] != {t.name: t.sha256() for t in case.inputs}
                or expected['outputs'] != {output.name: sha256(value.tobytes()).hexdigest()}):
            raise Refusal('hardware golden does not match the fixture seal')
        root = out / 'reference'
        root.mkdir()
        np.savez(root / 'expected.npz', output_0=value)
        rules = out / 'target-rules.json'
        _write(rules, dict(units=seal['units'], ipt_variant=seal['ipt_variant'], numerics='rtl',
                           hardware_sources=seal['hardware_sources']))
        _write(root / 'reference.json', dict(
            status='EXPECTED', mode='hardware_fixture', fixture=self.fixture, inventory=self.source.inventory,
            placed_compile_sha256=context['placed'], compiler_arithmetic_or_emitted_program_inputs=False,
            implementation_sha256={'goldens.py': seal['producer_sha256']},
            target_rules_sha256=digest(rules), expected_sha256=digest(root / 'expected.npz'),
            outputs={'output_0': dict(shape=list(value.shape), dtype=str(value.dtype))}))
        context['reference'] = root
        self.expected = value.tobytes()

    def exact(self, context):
        gate = deployment_gate.exact(context)
        return self._check_placed(context, gate)

    def _check_placed(self, context, gate):
        import torch
        from .exactness.goldens import hardware, replay, select_units
        from .exactness.penguin_model import verify_runner

        gate.verify()
        record = _read(gate.receipt)
        image = self.image
        image_sha = sha256(image.code).hexdigest()
        if [item['sha256'] for item in record['instruction_images']] != [image_sha]:
            raise Refusal('application did not execute the placed image')
        hashes = dict(gate.hashes)
        flip = record['byte_flip']
        changed = bytearray(self.input_bytes)
        changed[flip['input_byte_offset']] ^= 128
        mutated = list(self.arguments)
        for port, panel in zip(self.live, _panels(changed), strict=True):
            mutated[port] = panel
        if sha256(changed).hexdigest() != flip['input_after_sha256']:
            raise Refusal('model checker and placed invocation mutated different inputs')
        graph = torch.export.load(self.source.graph_path).module()
        x = torch.frombuffer(changed, dtype=torch.bfloat16).reshape(self.source.fixtures[self.fixture].inputs[0].shape)
        hw = hardware()
        selections = _read(context['out'] / 'target-rules.json')['units']
        units = select_units(hw, graph, self.source.metadata['fx_policy'], selections)
        output = replay(hw, graph, units).run(x)
        independent = output.contiguous().view(torch.uint8).numpy().tobytes()
        if independent == self.expected:
            raise Refusal('placed input mutation did not change the hardware reference')
        runner_sha = verify_runner(self.runner)
        grade = runpy.run_path(str(data_root() / 'tools/check_penguin_image.py'))['check']
        root = context['out'] / 'placed'
        root.mkdir()
        checks = {}

        def check(label, arguments, expected, *, strict=False, mismatch=None):
            summary = grade(image, arguments, _panels(expected), root / label, runner=self.runner, runner_sha256=runner_sha,
                            interlocked=not strict, design=self.design, signature=self.signature)
            if (not summary['completed'] or summary['model']['numerics'] != 'rtl'
                    or summary['model']['hardware'] != 'atlas' or summary['model']['cycles'] <= 0
                    or summary['passed'] != (mismatch is None) or summary['memory_exact'] != summary['passed']
                    or mismatch and summary['actual_memory_sha256'] != checks[mismatch]['expected_memory_sha256']):
                raise Refusal(f'placed {label} failed frame verification')
            path = root / label / 'verification.json'
            hashes[str(path)] = digest(path)
            checks[label] = summary

        expected_dma = Counter((op, port['address'], port['bytes'])
                               for op, role in [('load', 'inputs'), ('store', 'outputs')]
                               for port in image.abi[role])
        runs = {}
        for label, arguments, expected in [('positive', self.arguments, self.expected), ('negative', mutated, independent)]:
            timing = []
            actual = self.invoke(arguments, timing.append)
            run, = timing
            case = record[label]
            output, = case['outputs']
            if (actual != _panels(expected) or sha256(expected).hexdigest() != output['sha256']
                    or run['image_sha256'] != image_sha or run['executable_sha256'] != runner_sha
                    or case['launch_count'] != 1 or case['host_counters']['image_loads'] != 1):
                raise Refusal(f'placed {label} disagrees with the deployed application or independent replay')
            if Counter((d['op'], d['addr'], d['bytes']) for d in run['dma']) != expected_dma:
                raise Refusal('placed DMA traffic differs from the bound ports')
            runs[label] = dict(result=case['result'], cycles=run['cycles'], launches=case['launch_count'],
                               image_loads=case['host_counters']['image_loads'], dma=run['dma'])
            path = root / f'{label}.json'
            _write(path, run)
            hashes[str(path)] = digest(path)
            check(label, arguments, expected)
        check('strict', self.arguments, self.expected, strict=True)
        check('mismatch', mutated, self.expected, mismatch='negative')
        check('corrupt', self.arguments, bytes([self.expected[0] ^ 1]) + self.expected[1:], mismatch='positive')
        gate.verify()
        record['placed'] = dict(fixture=self.fixture, compile_sha256=image.compile_sha256,
                                sites_on_atlas=self.sites, host_ops=[], launch_ceiling=1, runs=runs,
                                units=selections, parameters_sha256=self.source.inventory['export/model.safetensors']['sha256'],
                                image_sha256=image_sha, runner_sha256=runner_sha, connected_image=image.record['connected_image'],
                                checks={name: hashes[str(root / name / 'verification.json')] for name in checks})
        _write(gate.receipt, record)
        hashes[str(gate.receipt)] = digest(gate.receipt)
        return replace(gate, hashes=hashes)
