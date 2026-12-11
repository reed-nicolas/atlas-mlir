"""Measure two invocations of a published driver and attribute its staging writes."""
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from safetensors import safe_open
import torch

from atlas_mlir.exactness import check_model

STAGE = 'ctx->io.write(ctx->io.context,'
PHASE = re.compile(r'^int atlas_phase_(\d+)\(void \*context, const void \*const \*inputs, void \*const \*outputs\) \{', re.M)
FUNCTION = re.compile(r'^\s*(?:static )?int (\w+)\(', re.M)
PURE_TENSOR_OPS = {
    'arith.constant', 'tensor.splat', 'tensor.empty', 'tensor.expand_shape',
    'tensor.collapse_shape', 'tensor.extract_slice', 'tensor.concat',
    'linalg.generic', 'linalg.reduce', 'linalg.transpose', 'linalg.broadcast',
    'linalg.fill', 'atlas.quantize_act', 'atlas.qlinear', 'atlas.qconv2d',
}


def call_args(source, start):
    args, level = [], 0
    for end in range(start, len(source)):
        char = source[end]
        if level == 0 and char in ',)':
            args.append(source[start:end].strip())
            if char == ')':
                return args, end + 1
            start = end + 1
        level += (char == '(') - (char == ')')
    raise ValueError('unterminated generated write')


def trace_origin(data, prior):
    if data == 'ctx->operand':
        panel, offset = re.findall(r'atlas_panel\(ctx->operand, (\w+), stride, (offset \+ \d+u), [^;]+;', prior)[-1]
        return panel + '_panel', [panel], offset
    if data == 'staged':
        _, packing = prior.rsplit('for (size_t first = 0;', 1)
        operands = sorted(set(re.findall(r'\b(?:operand|other)_\d+\b', packing)))
        if operands:
            return 'vector_pack', operands, 'base + first'
        assert re.search(r'staging\.words4\[i\] = 0x[0-9a-f]+u;', packing), packing
        return 'compiler_constant', [], 'base + first'
    if data == '(const uint8_t *)tile':
        operands = re.findall(r'tile\[i\] = (operand_\d+)\[', prior)
        if not operands:
            operands = re.findall(r'(?:bits|raw) = (\w+)\[(?:offset|c)\];', prior)
        operand, = operands
        return 'vector_pack', [operand], '0'
    if data == '(const uint8_t *)tile_bias':
        return 'bias_pack', ['audit_bias'], '0'
    if data == '(const uint8_t *)tile_scale':
        return 'scale', ['audit_scale_lhs', 'audit_scale_rhs'], '0'
    if re.fullmatch(r'\(const uint8_t \*\)mask_\d+', data):
        return 'compiler_constant', [], '0'
    if data in {'zeros', 'pad'}:
        return 'padding', [], '0'
    if data in {'(const uint8_t *)ctx->result', 'maximum'}:
        return 'activation_scratch', [], '0'
    assert re.search(r'\b(?:inputs|operand_\d+|input|source)\b', data), (data, prior)
    return 'direct', [data], '0'


def origin_input(origin, kind, body, function):
    if kind in ('weight_panel', 'activation_panel', 'bias_pack', 'scale'):
        return {'weight': 2, 'activation': 0, 'audit_bias': 4,
                'audit_scale_lhs': 1, 'audit_scale_rhs': 3}[origin]
    if match := re.search(r'\binputs\[(\d+)\]', origin):
        return int(match[1])
    pointer = re.search(r'\b(?:operand_\d+|other_\d+|input|source)\b', origin) or re.fullmatch(r'\w+', origin)
    if pointer:
        match = re.search(rf'\*{pointer[0]}\s*=\s*inputs\[(\d+)\]', body)
        if match:
            return int(match[1])
    if function.startswith('atlas_cast_'):
        return 0
    return None


def instrument(source):
    source = PHASE.sub(lambda match: match[0] + f'\n  audit_phase = {match[1]}u;', source)
    parts, previous, sites = [], 0, []
    functions = list(FUNCTION.finditer(source))
    starts = [function.start() for function in functions]
    for match in re.finditer(re.escape(STAGE), source):
        (address, data, size), end = call_args(source, match.end())
        prior = source[previous:match.start()].rsplit('\n}\n', 1)[-1]
        kind, origins, slot_offset = trace_origin(data, prior)
        left, right = (*(f'(uintptr_t)({origin})' for origin in origins), *['0'] * (2 - len(origins)))
        sliced = f'audit_write(ctx, {address}, {data}, {size}, {len(sites)}u, {left}, {right}, {slot_offset})'
        function = functions[bisect_right(starts, match.start()) - 1]
        body = source[function.start():match.start()]
        inputs = [origin_input(origin, kind, body, function[1]) for origin in origins]
        sites.append(dict(kind=kind, source=data, inputs=inputs,
                          line=source.count('\n', 0, match.start()) + 1))
        parts.extend((source[previous:match.start()], sliced))
        previous = end
    parts.append(source[previous:])
    result = ''.join(parts)
    assert STAGE not in result
    for target, addition in (
        ('const uint16_t *bias = inputs[4];', 'audit_bias = bias;'),
        ('const int32_t *sw = inputs[3];', 'audit_scale_lhs = inputs[1]; audit_scale_rhs = sw;'),
        ('const int32_t *lhs_exp = inputs[1], *rhs_exp = inputs[3];',
         'audit_scale_lhs = lhs_exp; audit_scale_rhs = rhs_exp;'),
    ):
        result = result.replace(target, target + ' ' + addition)
    context = '} atlas_authored_context;'
    hook = """
typedef void (*audit_event)(unsigned, unsigned, uintptr_t, size_t, uintptr_t, uintptr_t, size_t);
static audit_event audit_report;
static unsigned audit_phase;
static const void *audit_bias __attribute__((unused)), *audit_scale_lhs, *audit_scale_rhs;
void audit_bind(audit_event report) { audit_report = report; }
static int audit_write(atlas_authored_context *ctx, size_t address, const uint8_t *source, size_t size,
                       unsigned site, uintptr_t lhs, uintptr_t rhs, size_t offset) {
  audit_report(audit_phase, site, address, size, lhs, rhs, offset);
  return ctx->io.write(ctx->io.context, address, source, size);
}
"""
    assert result.count(context) == 1
    return result.replace(context, context + '\n' + hook), sites


def build_counted(compiled, work, generated, annotated):
    original = check_model.subprocess.run

    def build(command, **kwargs):
        if command[1:] == ['--version']:
            return original(command, **kwargs)
        assert command.count(str(generated)) == 1, command[:4]
        return original([str(annotated) if arg == str(generated) else arg for arg in command], **kwargs)

    check_model.subprocess.run = build
    try:
        return check_model.build_library(compiled, work)
    finally:
        check_model.subprocess.run = original


def count(model, side):
    work = Path('tmp/round16') / side / model
    compiled = work / 'compiled'
    output = Path('receipts/round16')
    app = compiled / 'application'
    deployment_raw = (app / 'deployment.json').read_bytes()
    deployment = json.loads(deployment_raw)
    params = deployment['parameters']
    end = params['address'] + params['bytes']
    metadata = json.loads((work / 'parameter-map.json').read_text())
    steps = metadata['steps']
    inventory = sorted(metadata['parameters'], key=lambda row: row['address'])
    addresses = [row['address'] for row in inventory]
    capture_bundle = json.loads((work / 'capture/bundle/bundle.json').read_text())
    program, = capture_bundle['programs']
    source_names = {f"arg{row['index']}": row.get('target') or row['name'] for row in program['arguments']}
    capture = json.loads((work / 'capture/source.json').read_text())['adapter']['atlas']
    mixed = json.loads((compiled / 'mixed/program.json').read_text())
    for row in program['arguments']:
        slot = f"arg{row['index']}"
        assert mixed['bindings'].get(slot, row['name']) == row['name']
    quantizers = {}
    for call in capture['calls']:
        if call['target'] == 'atlas.quantize_act.default':
            name = call['node_id']
            quantizers[name] = call['literals']
            if reference := capture['quantizer_reference_sites'].get(name):
                quantizers[reference] = call['literals']
    fixed_exponents = {}
    for step in steps:
        for op in step['operations']:
            if op['op'] == 'atlas.quantize_act':
                site, = op['sites']
                contract = quantizers[site]
                if contract['mode'] == 'static':
                    fixed_exponents[op['outputs'][1]] = site
    sizes = {row['name']: row['bytes'] for row in inventory}
    derived = {}
    known = set(sizes)
    for phase, step in enumerate(steps):
        # Record closed dataflow through the supported pure tensor operations.
        ops = step['operations']
        if not all(op['op'] in PURE_TENSOR_OPS for op in ops) or not set(step['inputs']) <= known:
            continue
        if all(op['op'] == 'tensor.empty' for op in ops):
            continue
        for slot in step['outputs']:
            derived[slot] = phase
            known.add(slot)

    def parameter(pointer):
        if not params['address'] <= pointer < end:
            return None
        row = inventory[bisect_right(addresses, pointer) - 1]
        assert pointer < row['address'] + row['bytes'], (row, pointer)
        return row['name']

    generated = app / 'handoff/capsule_combined.c'
    instrumented, sites = instrument(generated.read_text())
    annotated = work / 'capsule-counted.c'
    annotated.write_text(instrumented)
    binary, build = build_counted(compiled, work, generated, annotated)
    lib = ct.CDLL(str(binary.resolve()))
    counter = Counter()
    events = Counter()
    packed_panels = set()
    stage_ports = defaultdict(set)
    staging_uses = defaultdict(set)
    PARAM = ('direct', 'weight_panel', 'activation_panel', 'vector_pack', 'bias_pack')

    def trace(phase, site, dest, size, left, right, offset):
        name = sites[site]['kind']
        sources = tuple(parameter(pointer) for pointer in (left, right) if pointer)
        flags = tuple(value is not None for value in sources)
        input_slots = [steps[phase]['inputs'][i] if i is not None else None for i in sites[site]['inputs']]
        assert all(not source or not slot or source == slot for source, slot in zip(sources, input_slots)), (
            phase, site, sources, input_slots)
        if name == 'scale':
            exponents = steps[phase]['inputs'][1:4:2]
            assert len(exponents) == 2 and len(sources) == 2, (phase, exponents, sources)
            sources = tuple(source or fixed_exponents.get(slot) for source, slot in zip(sources, exponents))
            accumulator = 'fixed_scale' if all(sources) else 'live_scale'
            name = accumulator
        elif name in ('compiler_constant', 'padding'):
            accumulator = name
        elif sources and all(flags):
            assert name in PARAM
            accumulator = 'immutable_parameter'
        elif sources and len(sources) == len(input_slots) and all(
                source is not None or slot in derived for source, slot in zip(sources, input_slots)):
            sources = tuple(source or slot for source, slot in zip(sources, input_slots))
            accumulator = 'closed_derivation'
            name = 'derived_' + name
        elif any(flags):
            accumulator = 'mixed_parameter'
        else:
            accumulator = 'activation'
        counter['classified_write_bytes'] += size
        counter[accumulator + '_bytes'] += size
        staging_uses[dest].add(phase)
        if accumulator != 'activation':
            labels = tuple(value or '<runtime>' for value in sources)
            events[phase, site, name, labels, size] += 1
            stage_ports[phase, site].add(dest)
        if accumulator == 'immutable_parameter' and name == 'weight_panel':
            packed_panels.add((left, offset, size))

    csr = deployment['host_map']['csr_address']

    def csr_read(_, address):
        if address == csr + 4:
            return counter['launches']
        assert address == csr + 8
        return 5

    def csr_write(_, address, value):
        if address == csr + 24:
            assert value == 1
            counter['launches'] += 1
        elif address >= deployment['host_map']['imem_address'] and address < (
                deployment['host_map']['imem_address'] + deployment['host_map']['imem_bytes']):
            counter['imem_write_bytes'] += 4
        else:
            counter['start_control_write_bytes'] += 4

    def write(_, address, source, size):
        counter['write_bytes'] += size
        if address < end and address + size > params['address']:
            counter['parameter_section_write_bytes'] += size
        return 0

    def read(_, address, destination, size):
        ct.memset(destination, 0, size)
        counter['read_bytes'] += size
        return 0

    events_callback = ct.CFUNCTYPE(None, ct.c_uint, ct.c_uint, ct.c_size_t, ct.c_size_t,
                                   ct.c_size_t, ct.c_size_t, ct.c_size_t)
    callback_types = (
        ct.CFUNCTYPE(ct.c_uint32, ct.c_void_p, ct.c_size_t),
        ct.CFUNCTYPE(None, ct.c_void_p, ct.c_size_t, ct.c_uint32),
        ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t),
        ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t),
    )
    window = check_model.FixedWindow(deployment['window']['address'], deployment['window_required_bytes'])
    try:
        address, digest = params['address'], sha256()
        with (app / 'handoff/parameters.bin').open('rb') as stream:
            while chunk := stream.read(1 << 20):
                ct.memmove(address, chunk, len(chunk))
                address += len(chunk)
                digest.update(chunk)
        assert address == end and digest.hexdigest() == params['sha256']
        with safe_open(Path('tmp/round16/saved') / model / 'fx/fixtures.safetensors', framework='pt') as fixture:
            for row in deployment['inputs']:
                tensor = fixture.get_tensor(f"case_0.input_{row['index']}")
                data = tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                assert len(data) == row['bytes'], row
                ct.memmove(row['address'], data, len(data))
        hooks = [sig(fn) for sig, fn in zip(callback_types, (csr_read, csr_write, write, read), strict=True)]
        callback = events_callback(trace)
        lib.audit_bind.argtypes = [events_callback]
        lib.audit_bind.restype = None
        lib.audit_bind(callback)
        lib.model_bind.argtypes = list(callback_types)
        lib.model_bind.restype = lib.model_run.restype = ct.c_int
        assert lib.model_bind(*hooks) == 0
        before, invocations = Counter(), []
        for invocation in range(2):
            status = lib.model_run()
            assert status == 0, (status, counter)
            assert counter['classified_write_bytes'] == counter['write_bytes'], counter
            assert counter['parameter_section_write_bytes'] == 0
            invocations.append(dict(counter - before))
            before = counter.copy()
            if invocation == 0:
                first_events = events.copy()
            else:
                assert events == first_events + first_events
        expected = sum(call['launches_per_invocation'] for call in deployment['calls'])
        assert all(item['launches'] == expected for item in invocations), invocations
        assert all(invocations[0].get(key, 0) == invocations[1].get(key, 0)
                   for key in invocations[0] | invocations[1] if key != 'imem_write_bytes')
    finally:
        window.close()
    summary = dict(model=model, side=side,
                   deployment_sha256=sha256(deployment_raw).hexdigest(),
                   driver_sha256=build['generated_source_sha256'],
                   counted_driver_sha256=sha256(instrumented.encode()).hexdigest(),
                   one_time_parameter_load_bytes=params['bytes'], parameter_address=params['address'],
                   driver_window=deployment['window'], window_required_bytes=deployment['window_required_bytes'],
                   image_reserve_bytes=deployment['window_image_reserve_bytes'],
                   unique_weight_panels=len(packed_panels),
                   unique_weight_panel_bytes=sum(size for _, _, size in packed_panels),
                   invocations=invocations)
    with (output / f'{side}-{model}-staging.tsv').open('w') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        shapes = {row['name']: 'x'.join(map(str, row['shape'])) or 'scalar' for row in inventory}
        writer.writerow(('phase', 'original_sites', 'kind', 'tensor', 'slot', 'shape', 'tensor_bytes', 'writes_per_call',
                         'bytes_per_write', 'bytes_per_call', 'distinct_destinations', 'shared_destinations',
                         'first_destination', 'write_site'))
        for (phase, site, kind, names, size), repetitions in sorted(events.items()):
            assert repetitions % len(invocations) == 0
            count = repetitions // len(invocations)
            offsets = stage_ports[phase, site]
            writer.writerow((phase, ','.join(dict.fromkeys(site for op in steps[phase]['operations'] for site in op['sites'])),
                             kind, ','.join(source_names.get(name, name) for name in names), ','.join(names),
                             ','.join(shapes.get(name, '') for name in names),
                             ','.join(str(sizes.get(name, '')) for name in names), count, size, count * size,
                             len(offsets), sum(len(staging_uses[dest]) > 1 for dest in offsets), hex(min(offsets)), site))
    (output / f'{side}-{model}-host.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    count(*sys.argv[1:])
