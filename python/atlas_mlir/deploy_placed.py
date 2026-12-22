"""Deploy a frozen, placed image graph through the authored kit stages."""
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import prod
import runpy

from . import deployment_gate, deployment_kit, deployment_link
from .deploy import Refusal, check_hashes, digest
from .toolchain import data_root

BF16_HALF_ROW_BYTES = 64 // 2


def direct_ports(tensors, ports):
    """Each port carries its fixture tensor unchanged. Otherwise the ports are panels of one logical tensor."""
    return len(ports) == len(tensors) and all(
        (t.dtype.lower(), tuple(t.shape), t.nbytes) == (p.element, tuple(p.shape), p.nbytes)
        for t, p in zip(tensors, ports))


def panel_grid(tensors, ports):
    """Check that equal ports tile one logical (..., N) tensor row-major, the last row and column zero-padded."""
    if len(tensors) != 1:
        raise Refusal('fixture and placed interface disagree')
    tensor, = tensors
    rows, width = prod(tensor.shape[:-1]), tensor.shape[-1]
    height, span = prod(ports[0].shape[:-1]), ports[0].shape[-1]
    if (any(p.element != tensor.dtype.lower() or p.shape != ports[0].shape for p in ports)
            or len(ports) != -(-rows // height) * -(-width // span)):
        raise Refusal('placed panels do not cover the fixture')
    size = tensor.nbytes // (rows * width)
    return rows, width * size, height, span * size


def _panels(buffers, tensors, ports):
    """Map logical fixture bytes to the ordered arguments or returns of the checked entry."""
    import numpy as np

    if direct_ports(tensors, ports):
        return buffers
    rows, width, height, span = panel_grid(tensors, ports)
    data, = buffers
    matrix = np.pad(np.frombuffer(data, dtype=np.uint8).reshape(rows, width), ((0, -rows % height), (0, -width % span)))
    return tuple(matrix[i:i + height, j:j + span].tobytes()
                 for i in range(0, matrix.shape[0], height) for j in range(0, matrix.shape[1], span))


def _join(buffers, tensors, ports):
    """Crop the returned panels back to the logical results. Padded tails are layout, not results."""
    import numpy as np

    if direct_ports(tensors, ports):
        return tuple(buffers)
    rows, width, height, span = panel_grid(tensors, ports)
    parts = [np.frombuffer(b, dtype=np.uint8).reshape(height, span) for b in buffers]
    count = -(-width // span)
    matrix = np.block([parts[i:i + count] for i in range(0, len(parts), count)])
    return (matrix[:rows, :width].tobytes(),)


def lanes_match(launched, engine, raw):
    """Compare each launched call of a lane with an integer port against the captured calls on the same input.

    The captured program computes every live exponent again, so a stale or shifted exponent differs
    from it even when the packed codes agree with their scale.
    """
    import torch

    captured = Counter()
    for node in engine.module.graph.nodes:
        if node.op == 'call_function' and getattr(node.target, 'namespace', None) == 'atlas_contract':
            values = [engine.env[v] for v in (*node.args, node) if isinstance(v, torch.fx.Node)]
            if any(v.dtype == torch.int32 for v in values):
                captured[tuple(map(raw, values[:-1])), raw(values[-1])] += 1
    return Counter(launched) == captured


_LAYOUT = ('aten.cat.default', 'aten.pad.default', 'aten.reshape.default', 'aten.slice.Tensor')


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, record):
    path.write_text(json.dumps(record, indent=2) + '\n')


@dataclass
class PlacedStages:
    provider = 'placed'
    design: object
    source: object
    jtag: bool
    fixture: int = 0
    selection: dict | None = None

    objects = staticmethod(deployment_link.with_simulation_objects)
    bind = staticmethod(deployment_gate.bind)
    link = staticmethod(deployment_link.link)
    package = staticmethod(deployment_kit.package)

    def for_fixture(self, fixture):
        return replace(self, fixture=fixture)

    def admit(self, export, out):
        from atlas_mlir_native.export_capture import capture

        self.source.verify_unchanged()
        capture(data_root(), self.design, export, out / 'capture', fixture=self.fixture, panels=True)
        return out

    def _compile(self, interface, compiled):
        from pathlib import Path
        from merlin.runtime.device_image import load_image
        from . import image_graph

        context = interface.with_name('context.json')
        if self.jtag:
            _write(context, dict(_read(context), atlas_placement='onchip'))
        linked = compiled / 'linked.mlir'
        graph = image_graph.link(interface, compiled, design=self.design, selection=self.selection,
                                 context=context, design_path=Path(_read(context)['designs']['atlas']))
        self.groups = graph['groups']
        regions = graph['host_regions']
        self.identity = digest(compiled / 'image-graph.json')
        self.hashes = {str(compiled / 'image-graph.json'): self.identity}
        for symbol, region in regions.items():
            host = compiled / symbol / 'host.mlir'
            self.hashes[str(host)] = digest(host)
            self.hashes[str(compiled / region['rv64_object'])] = region['rv64_sha256']
            self.hashes[str(compiled / region['native_library'])] = region['native_sha256']
        self.regions = {symbol: set(region['sites']) for symbol, region in regions.items()}
        self.host_sites = set().union(*self.regions.values())
        self.images = {}
        for group in self.groups:
            symbol = group['symbol']
            receipt = compiled / symbol / 'compiled/compile.json'
            image = load_image(receipt, self.design)
            dispatches = image.record.get('connected_image', {}).get('dispatches')
            if dispatches is not None and dispatches != list(range(len(group['indices']))):
                raise Refusal('expected a connected placed image covering its dispatches')
            self.images[symbol] = image, receipt
            self.hashes[str(receipt)] = image.compile_sha256
            self.hashes[str(receipt.with_name('input.mlir'))] = image.record['input_sha256']
            device = image.record['device_image']
            for key in ('path', 'abi'):
                self.hashes[str(receipt.parent / device[key])] = device['sha256' if key == 'path' else 'abi_sha256']
        self.hashes.update({str(path): digest(path) for path in (interface, context, linked)})
        return linked, regions

    def _bind(self, linked, regions):
        """Trace the actual bound calls so the frame grader sees each image's live ports."""
        from merlin.runtime.device_image import image_binder, link_image_calls
        from . import image_graph
        from .exactness.penguin_model import IMAGE_MAX_CYCLES, penguin_binary

        self.runner = penguin_binary()
        binder = image_binder(data_root(), design=self.design, penguin=self.runner, max_cycles=IMAGE_MAX_CYCLES)

        def bind(image, kind):
            invoke = binder(image, kind)

            def run(args, trace):
                timing = []
                results = invoke(args, timing.append)
                launch, = timing
                trace[0].append((image, kind, args, tuple(results), launch))
                return results
            return run

        native = image_graph.native_host_binder(linked.parent, {'host_regions': regions})

        def bind_host(symbol, kind):
            invoke = native(symbol, kind)

            def run(args, trace):
                results = invoke(args)
                trace[1].append((symbol, args, results))
                return results
            return run

        return link_image_calls(linked, design=self.design, bind=bind, bind_host=bind_host)

    def build(self, out):
        from atlas_mlir_native.authored_application import publish_placed
        from atlas_mlir_native.window_panels import window_layout_sites
        from merlin.oot.repository import hooks
        from merlin.runtime.abi import signature
        from merlin.verification.numerical import load_program
        from .deploy import board_settings

        root, bundle = data_root(), out / 'capture/bundle'
        lowered, compiled = out / 'lowered', out / 'compiled'
        report = hooks.lower(root, bundle, [self.design], lowered, check_level='final',
                             elements=frozenset({'bf16', 'f8E4M3FN'}))
        if not (report['ok'] and report['quantization']['admitted'] and report['programs']['forward']['check']):
            raise Refusal('authored placement did not pass final verification')
        source = _read(out / 'capture/source.json')
        self.window_sites = window_layout_sites(source, report['programs']['forward']['forms'])
        interface = lowered / 'forward/interface.mlir'
        linked, regions = self._compile(interface, compiled)
        self.invoke = self._bind(linked, regions)
        manifest, = _read(bundle / 'bundle.json')['programs']
        rows = manifest['arguments']
        values = load_program(bundle, 'forward', io_only=True).arguments
        self.arguments = tuple(value.tobytes() for value in values)
        self.live = [row['index'] for row in rows if row['kind'] == 'input']
        params = signature(linked.read_text())
        self.inputs = [params[i] for i in self.live]
        self.outputs = [p for p in params if p.output]
        case = self.source.fixtures[self.fixture]
        live = _panels(tuple(t.read_bytes() for t in case.inputs), case.inputs, self.inputs)
        if tuple(self.arguments[i] for i in self.live) != live:
            raise Refusal('placed live input differs from the selected fixture')
        settings = board_settings('onchip' if self.jtag else 'ddr')
        publish_placed(compiled / 'application', linked, self.images, regions, rows, values, case,
                       self.identity, clock=settings['clock_hz'], onchip=self.jtag)
        self.hashes.update({str(path): digest(path) for path in (
            out / 'capture/source.json', bundle / 'bundle.json',
            compiled / 'application/manifest.json', self.runner)})
        for name, entry in manifest['files'].items():
            self.hashes[str(bundle / 'forward' / name)] = entry['sha256']

    def _check_rows(self, source, saved):
        """Compare the recorded row programs with those generated again for the calls of the saved graph."""
        import torch
        from atlas_mlir_native.row_capture import row_programs

        try:
            programs = row_programs(self.design, torch.export.load(saved))
        except ValueError as error:
            raise Refusal(str(error)) from error
        if source['row_programs'] != programs:
            raise Refusal('generated row programs differ from the design')

    def _panel_boundaries(self, source, out):
        """Check the materialized panels and the surviving host sites after layout folding."""
        from merlin.compiler.frontend import ir
        from merlin.compiler.placement import outlined

        calls = source['occurrences']
        dispatches = _read(out / 'lowered/forward/context.json')['dispatches']
        tiles = {k for k, call in calls.items() if call['target'] == 'merlin_contract.tile.default'}
        if len(tiles) != sum(d['bound_tile'] for d in dispatches):
            raise Refusal('incomplete placed contraction coverage')
        covered = {}
        separate = self.design.software['programming']['separate_port_types']
        self.lane_ports = {}
        for index, group in enumerate(self.groups):
            _, receipt = self.images[group['symbol']]
            module = ir.parse(receipt.with_name('input.mlir').read_text())
            entry = ir.entry_function(module).body.block
            for dispatch in outlined.dispatches(module):
                types = [str(v.type.element_type) for v in (*dispatch.call.operands, *dispatch.call.results)]
                if set(types) & set(separate):
                    # Each call of such a lane reads launch arguments and returns one launch result.
                    result, = dispatch.call.results
                    self.lane_ports.setdefault(index, []).append((
                        [entry.args.index(v) for v in dispatch.call.operands],
                        list(entry.last_op.operands).index(result), types[-1] in separate))
                covered.setdefault(dispatch.mapping, set()).update(
                    site.data for op in dispatch.block.ops if ir.op_name(op) != "tensor.empty"
                    for site in op.attributes.get("prov.original_sites", ()))
        restores = {k for k, call in calls.items() if call['target'] == 'aten.mul.Tensor'
                    and call['operands'][0] in tiles}
        fixed = {k for k, call in calls.items() if call['target'] == 'atlas_contract.pack_fp8.default'}
        rows = {k for k, call in calls.items() if call['target'] in (
            'atlas_contract.softmax.default', 'atlas_contract.row_span.default')}
        overloads = {row['site']: row['overload'] for row in source['reports']}
        peaks = {k for k in rows if 'softmax' in overloads[calls[k]['site']]}
        exponents = {k for k, call in calls.items() if call['target'] == 'atlas_contract.peak_exponent.default'}
        live = {k for k, call in calls.items() if call['target'] == 'atlas_contract.pack_scaled.default'}
        for mapping, sites in (('pack_fp8', fixed), ('scale', restores), ('peak_exponent', exponents),
                               ('pack_scaled', live), ('peak', peaks), ('exp', peaks),
                               ('sum', rows), ('reciprocal', rows), ('scale', rows)):
            if not sites <= covered.get(mapping, set()):
                raise Refusal(f'missing placed {mapping} computation')
        layout = {k for k, call in calls.items() if call['target'] in (
            *_LAYOUT, 'aten._to_copy.default', 'aten.expand.default', 'aten.view.dtype',
            'aten.add.Tensor', 'aten.mul.Tensor')} - restores
        for row in source['reports']:
            if row['overload'] == 'atlas.quantize_act.default':
                layout.update(source['lineage'][row['site']])
        required = {k for op in source['host_operations'] if op['target'] not in (
            'aten.select.int', 'aten.unsqueeze.default', 'aten._assert_tensor_metadata.default',
            'aten.to.dtype', 'aten.contiguous.default') for k in source['lineage'][op['site']]}
        if not required <= self.host_sites:
            raise Refusal('missing exported host computation')
        return layout

    def measure(self, context, out):
        source = _read(out / 'capture/source.json')
        seal = out / 'capture/goldens/seal.json'
        self.hashes[str(seal)] = source['golden_seal_sha256']
        self.hashes[str(out / 'capture/deployed.pt2')] = source['deployed_sha256']
        self.hashes[str(seal.with_name('goldens.safetensors'))] = _read(seal)['goldens_sha256']
        check_hashes(self.hashes)
        if (source['fixture'] != self.fixture or source['source_files'] != self.source.inventory
                or source['bundle_sha256'] != digest(out / 'capture/bundle/bundle.json')):
            raise Refusal('placed capture differs from the selected source')
        self._check_rows(source, out / 'capture/deployed.pt2')
        # A head of several panels takes the integer maximum of its panel exponents on the host,
        # so its quantizer is counted as a host site.
        maxima = source['host_maxima']
        sites = [r['site'] for r in source['reports'] if r['status'] == 'replaced' and r['site'] not in maxima]
        self.host_ops = source['host_operations'] + [{'site': site, 'target': 'aten.amax.default'} for site in maxima]
        expected_host = {name for op in self.host_ops for name in source['lineage'][op['site']]}
        actual_host = self.host_sites
        self.lane_ports = {}
        self.panel_checks = any(call['target'] == 'atlas_contract.pack_scaled.default'
                                for call in source['occurrences'].values())
        if self.panel_checks:
            layout = self._panel_boundaries(source, out)
            expected_host = expected_host & actual_host
            actual_host = actual_host - (layout - expected_host)
        elif self.window_sites is not None:
            expected_host.update(self.window_sites)
        else:
            # The host may also run the panel layout of an authored site.
            actual_host = actual_host - {name for name, call in source['occurrences'].items()
                                         if call['target'] in _LAYOUT}
        if actual_host != expected_host:
            raise Refusal('outlined host operations differ from capture')
        accounted = sites + [op['site'] for op in self.host_ops]
        if Counter(accounted) != Counter(source['lineage'].keys()) or len(sites) + len(maxima) != len(source['reports']):
            raise Refusal('placed image must cover every authored site')
        self.sites = sites
        context.update(authored_export=self.source, fixture=self.fixture, authored_hashes=self.hashes,
                       placed=self.identity)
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
        tensors = load_file(directory / 'goldens.safetensors')
        values = {}
        for i, output in enumerate(case.outputs):
            value = tensors[output.name]
            if value.dtype == torch.bfloat16:
                value = value.view(torch.uint16)
            elif value.dtype == torch.float32:
                value = value.view(torch.uint32)
            values[f'output_{i}'] = value.numpy()
        expected = seal['cases'][self.fixture]
        if (expected['inputs'] != {t.name: t.sha256() for t in case.inputs}
                or expected['outputs'] != {t.name: sha256(v.tobytes()).hexdigest()
                                           for t, v in zip(case.outputs, values.values(), strict=True)}):
            raise Refusal('hardware golden does not match the fixture seal')
        root = out / 'reference'
        root.mkdir()
        np.savez(root / 'expected.npz', **values)
        rules = out / 'target-rules.json'
        _write(rules, dict(units=seal['units'], ipt_variant=seal['ipt_variant'], numerics='rtl',
                           hardware_sources=seal['hardware_sources']))
        _write(root / 'reference.json', dict(
            status='EXPECTED', mode='hardware_fixture', fixture=self.fixture, inventory=self.source.inventory,
            placed_compile_sha256=context['placed'], compiler_arithmetic_or_emitted_program_inputs=False,
            implementation_sha256={'goldens.py': seal['producer_sha256']},
            target_rules_sha256=digest(rules), expected_sha256=digest(root / 'expected.npz'),
            outputs={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in values.items()}))
        context['reference'] = root
        self.expected = tuple(v.tobytes() for v in values.values())

    def exact(self, context):
        gate = deployment_gate.exact(context)
        return self._check_placed(context, gate)

    def _check_placed(self, context, gate):
        import torch
        from .exactness.goldens import hardware, replay, select_units
        from .exactness.penguin_model import verify_runner
        from .export_intake import load_saved_program

        gate.verify()
        record = _read(gate.receipt)
        images = [image for image, _ in self.images.values()]
        programs = [image.record['device_image']['sha256'] for image in images]
        if [item['sha256'] for item in record['instruction_images']] != programs:
            raise Refusal('application did not execute the placed images')
        loads = sum(a != b for a, b in zip([None, *programs], programs))
        hashes = dict(gate.hashes)
        flip = record['byte_flip']
        fixture = self.source.fixtures[self.fixture]
        program, inputs = load_saved_program(replace(self.source, fixtures=(fixture,)))
        graph = program.module()
        hw = hardware()
        selections = _read(context['out'] / 'target-rules.json')['units']
        units = select_units(hw, graph, self.source.metadata['fx_policy'], selections)
        runner_sha = verify_runner(self.runner)
        grade = runpy.run_path(str(data_root() / 'tools/check_penguin_image.py'))['check']
        root = context['out'] / 'placed'
        root.mkdir()
        checks = {}

        def check(label, i, call, expected, *, mismatch=None):
            image, kind, args, _, _ = call
            directory = root / label / str(i)
            summary = grade(image, args, expected, directory, runner=self.runner, runner_sha256=runner_sha,
                            interlocked=label != 'strict', design=self.design, signature=kind)
            if (not summary['completed'] or summary['model']['numerics'] != 'rtl'
                    or summary['model']['hardware'] != 'atlas' or summary['model']['cycles'] <= 0
                    or summary['passed'] != (mismatch is None) or summary['memory_exact'] != summary['passed']
                    or mismatch and summary['actual_memory_sha256'] != mismatch['expected_memory_sha256']):
                raise Refusal(f'placed {label} failed frame verification')
            path = directory / 'verification.json'
            hashes[str(path)] = digest(path)
            checks.setdefault(label, []).append(hashes[str(path)])
            return summary

        def raw(t):
            return t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()

        runs, scaled, exponents = {}, None, None
        original = []
        arguments = list(self.arguments)
        # A third input scales every floating input by four, so that exponents computed at run time move.
        for label in ('positive', 'negative', *(['scaled'] if self.lane_ports else [])):
            if label != 'positive':
                if label == 'negative':
                    index = flip['input_index']
                    inputs[index].view(torch.uint8).reshape(-1)[flip['input_byte_offset']] ^= flip['xor_mask']
                    if sha256(raw(inputs[index])).hexdigest() != flip['input_after_sha256']:
                        raise Refusal('model checker and placed invocation mutated different inputs')
                else:
                    for value in inputs:
                        if value.is_floating_point():
                            value.mul_(4)
                changed = tuple(map(raw, inputs))
                for port, panel in zip(self.live, _panels(changed, fixture.inputs, self.inputs), strict=True):
                    arguments[port] = panel
            engine = replay(hw, graph, units)
            engine.garbage_collect_values = self.window_sites is None
            expected = tuple(map(raw, torch.utils._pytree.tree_leaves(engine.run(*inputs))))
            if (expected == self.expected) != (label == 'positive'):
                raise Refusal(f'placed {label} hardware replay disagrees with the fixture or mutation')
            trace, hosts = [], []
            actual = self.invoke(arguments, (trace, hosts))
            if self.window_sites is not None:
                from atlas_mlir_native.window_panels import check_boundaries
                if not check_boundaries(engine, [(args, results) for _, args, results in hosts], raw):
                    raise Refusal('linked window boundaries differ from independent replay')
            elif hosts:
                # A region reads the values it first uses and returns those used outside it, as
                # captured. The captured program must itself reproduce the independent replay.
                program = torch.export.load(context['out'] / 'capture/deployed.pt2')
                live = [n.meta['val'] for n in program.graph.nodes if n.name in program.graph_signature.user_inputs]
                engine = torch.fx.Interpreter(program.module(), garbage_collect_values=False)
                captured = engine.run(*(torch.frombuffer(bytearray(arguments[i]), dtype=v.dtype).reshape(v.shape)
                                        for i, v in zip(self.live, live, strict=True)))
                if self.panel_checks:
                    from .image_graph import verify_host_execution

                    verify_host_execution(context['out'] / 'compiled', hosts)
                    launched = [(tuple(trace[i][2][a] for a in operands), trace[i][3][result])
                                for i, ports in self.lane_ports.items() for operands, result, _ in ports]
                    if not lanes_match(launched, engine, raw):
                        raise Refusal('placed lane launches differ from the captured operands or results')
                for symbol, args, results in ([] if self.panel_checks else hosts):
                    names = self.regions[symbol]
                    inside = [n for n in engine.module.graph.nodes if n.name in names]
                    reads = dict.fromkeys(a for n in inside for a in n.all_input_nodes if a.name not in names)
                    if ([raw(engine.env[n]) for n in reads] != list(args) or list(results) != [
                            raw(engine.env[n]) for n in inside if any(u.name not in names for u in n.users)]):
                        raise Refusal('linked host boundaries differ from the captured program')
                if _join(tuple(map(raw, torch.utils._pytree.tree_leaves(captured))), fixture.outputs,
                         self.outputs) != expected:
                    raise Refusal('captured program differs from independent replay')
            if label == 'scaled':
                if _join(actual, fixture.outputs, self.outputs) != expected:
                    raise Refusal('placed scaled input disagrees with independent replay')
                now = [trace[i][3][result] for i, ports in self.lane_ports.items() for _, result, live in ports if live]
                scaled = dict(result='EXACT', lane_results=len(now), moved=sum(a != b for a, b in zip(exponents, now)))
                continue
            exponents = exponents or [trace[i][3][result] for i, ports in self.lane_ports.items()
                                      for _, result, live in ports if live]
            case = record[label]
            runtime = _read(context['out'] / 'exact' / label / case['runtime_path'])
            if (_join(actual, fixture.outputs, self.outputs) != expected
                    or [sha256(x).hexdigest() for x in expected] != [o['sha256'] for o in case['outputs']]
                    or [r['image_sha256'] for r in runtime['launches']] != programs
                    or case['launch_count'] != len(images) or case['host_counters']['image_loads'] != loads):
                raise Refusal(f'placed {label} disagrees with the deployed application or independent replay')
            timings = []
            for i, (image, call) in enumerate(zip(images, trace, strict=True)):
                bound, _, _, results, run = call
                if (bound.compile_sha256 != image.compile_sha256 or run['image_sha256'] != programs[i]
                        or run['executable_sha256'] != runner_sha or run['cycles'] != runtime['launches'][i]['cycles']):
                    raise Refusal(f'placed {label} launch differs from the deployed image')
                expected_dma = Counter()
                for op, role in [('load', 'inputs'), ('store', 'outputs')]:
                    for port in image.abi[role]:
                        size = BF16_HALF_ROW_BYTES if port['layout'] == 'bf16_row' else port['bytes']
                        for offset in range(0, port['bytes'], size):
                            expected_dma[op, port['address'] + offset, size] += 1
                if Counter((d['op'], d['addr'], d['bytes']) for d in run['dma']) != expected_dma:
                    raise Refusal('placed DMA traffic differs from the bound ports')
                timings.append(run)
                frame = check(label, i, call, results)
                if label == 'positive':
                    original.append(results)
                    check('strict', i, call, results)
                    wrong = (bytes([results[0][0] ^ 1]) + results[0][1:], *results[1:])
                    check('corrupt', i, call, wrong, mismatch=frame)
                elif results != original[i]:
                    check('mismatch', i, call, original[i], mismatch=frame)
            runs[label] = dict(result=case['result'], cycles=sum(t['cycles'] for t in timings),
                               launches=case['launch_count'], image_loads=case['host_counters']['image_loads'],
                               dma=[event for t in timings for event in t['dma']])
            path = root / f'{label}.json'
            _write(path, timings)
            hashes[str(path)] = digest(path)
        gate.verify()
        placed = dict(fixture=self.fixture, compile_sha256=self.identity, groups=self.groups,
                      sites_on_atlas=self.sites, host_ops=self.host_ops, launch_ceiling=len(images), runs=runs,
                      units=selections, parameters_sha256=self.source.inventory['export/model.safetensors']['sha256'],
                      runner_sha256=runner_sha, checks=checks)
        if scaled:
            placed['scaled_input'] = scaled
        record['placed'] = placed
        _write(gate.receipt, record)
        hashes[str(gate.receipt)] = digest(gate.receipt)
        return replace(gate, hashes=hashes)
