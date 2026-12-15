"""A region image joins fallthrough fragments behind one gate that fails closed."""
import dataclasses
import json
import re
import shutil
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

DRAM_BASE = 0x9000_0000

S, T, P = '!atlas.virtual_state', '!atlas.virtual_bf16', '!atlas.virtual_spill'
SIZE = 2048
X, Y, Z, W = (DRAM_BASE + n * SIZE for n in range(4))
CONTROL = DRAM_BASE + 65536
SIDE = 195584
NOP = 0x00000013


def program(body, *, output, side=False, argument=False, contract=None):
    attributes = [f'atlas.input_dram_base = {DRAM_BASE} : i64', f'atlas.output_dram_base = {output} : i64',
                  f'atlas.output_dram_bytes = {SIZE} : i64']
    attributes += ['atlas.contraction_side_frame'] * side + [f'atlas.control_dram_base = {CONTROL} : i64'] * argument
    module = '' if contract is None else (f'attributes {{atlas.dram_contract = {{name = "input-{contract}", '
                                          f'words = [{{address = {X} : i64, value = {contract} : i64}}]}}}} ')
    return (f'module {module}{{ func.func @fragment({"%n: i32" * argument}) -> {S} attributes {{{", ".join(attributes)}}} {{\n'
            f'    %start = "atlas.virtual_start"() : () -> {S}\n    %size = arith.constant {SIZE} : i32\n'
            + '\n'.join(f'    {line}' for line in body) + '\n}}\n')


def address(name, value):
    return f'%{name} = arith.constant {value - (1 << 32) if value >= 1 << 31 else value} : i32'


def double(source, destination):
    return [address('from', source), address('to', destination),
            f'%loaded, %tile = "atlas.virtual_dma_load_bf16"(%start, %from, %size) : ({S}, i32, i32) -> ({S}, {T})',
            f'%twice = "atlas.virtual_vpu_binary"(%tile, %tile) {{kind = "add"}} : ({T}, {T}) -> {T}',
            f'%stored = "atlas.virtual_dma_store_bf16"(%loaded, %twice, %to, %size) : ({S}, {T}, i32, i32) -> {S}',
            f'return %stored : {S}']


def total(first, second, destination):
    return [address('one', first), address('two', second), address('to', destination),
            f'%a, %left = "atlas.virtual_dma_load_bf16"(%start, %one, %size) : ({S}, i32, i32) -> ({S}, {T})',
            f'%b, %right = "atlas.virtual_dma_load_bf16"(%a, %two, %size) : ({S}, i32, i32) -> ({S}, {T})',
            f'%sum = "atlas.virtual_vpu_binary"(%left, %right) {{kind = "add"}} : ({T}, {T}) -> {T}',
            f'%stored = "atlas.virtual_dma_store_bf16"(%b, %sum, %to, %size) : ({S}, {T}, i32, i32) -> {S}',
            f'return %stored : {S}']


def one_branch(both):
    skip = (f'"atlas.virtual_dma_store_bf16"(%skip, %tile, %to, %size) : ({S}, {T}, i32, i32) -> {S}' if both
            else f'"atlas.virtual_slot_load"(%skip, %slot) {{kind = "lhu", byte_offset = 2 : i32}} : ({S}, {P}) -> ({S}, i32)')
    return [address('from', X), address('to', Y), '%zero = arith.constant 0 : i32',
            f'%slot = "atlas.virtual_slot"() {{kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch"}} : () -> {P}',
            f'%loaded, %tile = "atlas.virtual_dma_load_bf16"(%start, %from, %size) : ({S}, i32, i32) -> ({S}, {T})',
            f'%saved = "atlas.virtual_save"(%loaded, %slot, %tile) : ({S}, {P}, {T}) -> {S}',
            f'%read, %lane = "atlas.virtual_slot_load"(%saved, %slot) {{kind = "lhu", byte_offset = 0 : i32}} : ({S}, {P}) -> ({S}, i32)',
            '%taken = arith.cmpi ne, %lane, %zero : i32',
            f'cf.cond_br %taken, ^write(%read : {S}), ^skip(%read : {S})',
            f'^write(%write: {S}):',
            f'%wrote = "atlas.virtual_dma_store_bf16"(%write, %tile, %to, %size) : ({S}, {T}, i32, i32) -> {S}',
            f'cf.br ^done(%wrote : {S})',
            f'^skip(%skip: {S}):',
            (f'%skipped = {skip}' if both else f'%skipped, %unused = {skip}'),
            f'cf.br ^done(%skipped : {S})',
            f'^done(%end: {S}):',
            f'return %end : {S}']


def scatter(destination, *, resident=False):
    from atlas_mlir_native.float_virtual import Builder

    lines = [side('contraction_side')] if resident else []
    b = Builder(lines)
    b.slot('scratch')
    b.save('scratch', b.dma_load(b.constant(X), SIZE))
    b.loop('lanes', 4, [], lambda index, _: b.store('scratch', index, b.constant(0), 2) or [])
    b.dma_store(b.constant(destination), b.restore('side' if resident else 'scratch'), SIZE)
    return [line.strip() for line in lines] + [f'return {b.state} : {S}']


def side(purpose):
    return (f'%side = "atlas.virtual_slot"() {{kind = "bf16", pinned = true, purpose = "{purpose}", '
            f'slot_word = {SIDE} : i32, words = 512 : i32}} : () -> {P}')


def pinned(purpose, destination):
    slot = side(purpose)
    if purpose == 'contraction_side_init':
        return [slot, address('from', X), address('to', destination),
                f'%loaded, %tile = "atlas.virtual_dma_load_bf16"(%start, %from, %size) : ({S}, i32, i32) -> ({S}, {T})',
                f'%stored = "atlas.virtual_dma_store_bf16"(%loaded, %tile, %to, %size) : ({S}, {T}, i32, i32) -> {S}',
                f'%saved = "atlas.virtual_save"(%stored, %side, %tile) : ({S}, {P}, {T}) -> {S}',
                f'return %saved : {S}']
    return [slot, address('to', destination),
            f'%restored, %tile = "atlas.virtual_restore"(%start, %side) : ({S}, {P}) -> ({S}, {T})',
            f'%stored = "atlas.virtual_dma_store_bf16"(%restored, %tile, %to, %size) : ({S}, {T}, i32, i32) -> {S}',
            f'return %stored : {S}']


def side_on_branch(both):
    skip = [f'%other = "atlas.virtual_save"(%skip, %side, %tile) : ({S}, {P}, {T}) -> {S}',
            f'cf.br ^done(%other : {S})'] if both else [f'cf.br ^done(%skip : {S})']
    return [side('contraction_side_init'), address('from', X), address('to', Y), '%zero = arith.constant 0 : i32',
            f'%slot = "atlas.virtual_slot"() {{kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch"}} : () -> {P}',
            f'%loaded, %tile = "atlas.virtual_dma_load_bf16"(%start, %from, %size) : ({S}, i32, i32) -> ({S}, {T})',
            f'%stored = "atlas.virtual_dma_store_bf16"(%loaded, %tile, %to, %size) : ({S}, {T}, i32, i32) -> {S}',
            f'%kept = "atlas.virtual_save"(%stored, %slot, %tile) : ({S}, {P}, {T}) -> {S}',
            f'%read, %lane = "atlas.virtual_slot_load"(%kept, %slot) {{kind = "lhu", byte_offset = 0 : i32}} : ({S}, {P}) -> ({S}, i32)',
            '%taken = arith.cmpi ne, %lane, %zero : i32',
            f'cf.cond_br %taken, ^save(%read : {S}), ^skip(%read : {S})',
            f'^save(%write: {S}):',
            f'%saved = "atlas.virtual_save"(%write, %side, %tile) : ({S}, {P}, {T}) -> {S}',
            f'cf.br ^done(%saved : {S})',
            f'^skip(%skip: {S}):', *skip,
            f'^done(%end: {S}):',
            f'return %end : {S}']


@pytest.fixture(scope='module')
def target():
    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.tile_abi import TileABI

    design = deployment_design(None)
    return dict(design=design, geometry=TileABI.selected(design, bin_dir()), binaries=bin_dir())


def body(make, **options):
    """A test lowering that builds `make(operand firsts, result first)` at the given slot spans."""
    return lambda operands, results, geometry: program(make([first for first, _ in operands], results[0][0]),
                                                      output=results[0][0], **options)


LOWERINGS = {
    'double': body(lambda reads, at: double(reads[0], at)),
    'total': body(lambda reads, at: total(reads[0], reads[1], at)),
    'twice': body(lambda reads, at: total(reads[0], reads[0], at)),
    'stray': body(lambda reads, at: double(W, at)),
    'sum': body(lambda reads, at: total(Y, W, at)),
    'direct': body(lambda reads, at: total(Y, X, at)),
    'once': body(lambda reads, at: one_branch(False)),
    'both': body(lambda reads, at: one_branch(True)),
    'init': body(lambda reads, at: pinned('contraction_side_init', at), side=True),
    'reader': body(lambda reads, at: pinned('contraction_side', at), side=True),
    'spill': body(lambda reads, at: scatter(at)),
    'late': body(lambda reads, at: scatter(at, resident=True), side=True),
    'side-once': body(lambda reads, at: side_on_branch(False), side=True),
    'side-both': body(lambda reads, at: side_on_branch(True), side=True),
    'argument': body(lambda reads, at: double(reads[0], at), argument=True),
    'one': body(lambda reads, at: double(reads[0], at), contract=1),
    'two': body(lambda reads, at: double(reads[0], at), contract=2),
}
@pytest.fixture(scope='module', autouse=True)
def synthetic():
    """Lower the test implementations to the synthetic bodies and every other one as production does."""
    from atlas_mlir_native import region_image

    production = region_image._source

    def source(program, claims, operands, results, geometry):
        (_, name), = region_image._operations(program.manifest, claims['context_index'])
        if name in LOWERINGS:
            return LOWERINGS[name]([span for _, span in operands], [span for _, span in results], geometry)
        return production(program, claims, operands, results, geometry)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(region_image, '_source', source)
        yield


PLAN = {'x': (X, X + SIZE), 'y': (Y, Y + SIZE), 'z': (Z, Z + SIZE), 'w': (W, W + SIZE)}
PAIR = ('double x:y', 'double y:z')


def merlin(*rows, shape=(1024,), shapes=None):
    """deployment.json and linked program, one 'implementation reads:writes' row per call.

    An implementation named host runs on the host; every other row is a device call.
    """
    from atlas_mlir_native.families import vpu_family
    from xdsl.dialects import builtin
    from xdsl.ir import Block

    names = [row.split()[0] for row in rows]
    slots = [row.split(None, 1)[1].split(':') if ' ' in row else ['', ''] for row in rows]
    targets = ['host' if name == 'host' else 'device' for name in names]
    regions = [dict(target=kind, operations=[f'op{i}'], inputs=reads.split(), outputs=writes.split())
               for i, (kind, (reads, writes)) in enumerate(zip(targets, slots))]
    instructions = [dict(key=f'op{i}', target=kind, op=name, reads=region['inputs'], writes=region['outputs'])
                    for i, (kind, name, region) in enumerate(zip(targets, names, regions))]
    written = {slot for region in regions for slot in region['outputs']}
    program = dict(regions=regions, instructions=instructions, bindings=[],
                   inputs=list(dict.fromkeys(s for r in regions for s in r['inputs'] if s not in written)))
    calls = [dict(placement='host' if kind == 'host' else 'accelerator', context_index=i)
             for i, kind in enumerate(targets)]
    adapter = SimpleNamespace(nodes={}, slots={}, vpu_matches={}, vpu_literal=lambda op: None)

    def value(slot, dtype):
        element = getattr(builtin, {'u8': 'i8', 'bool': 'i1'}.get(dtype, dtype))
        kind = builtin.TensorType(element, (shapes or {}).get(slot, shape))
        return adapter.slots.setdefault(slot, Block(arg_types=[kind]).args[0])

    for call, inst in zip(calls, instructions):
        row = vpu_family(inst['op'])
        if row is None:
            continue
        call.update(family=row.name, source_sites=[inst['key']])
        src, dst = row.cast[:2] if row.cast else ('bf16', 'bf16')
        op = Mock(attributes={'prov.original_sites': [SimpleNamespace(data=inst['key'])]},
                  inputs=[value(slot, src) for slot in inst['reads']],
                  results=[value(slot, dst) for slot in inst['writes']])
        adapter.nodes[inst['key']] = op
        adapter.vpu_matches[op] = row, [op]
    return dict(deployment=dict(calls=calls), program=SimpleNamespace(manifest=program, adapter=adapter))


@pytest.fixture(scope='module')
def build(target, tmp_path_factory):
    from atlas_mlir_native.region_image import lower

    built = {}

    def make(call, *, rows=PAIR, plan=PLAN, last=False):
        slots = rows[call].split(None, 1)[1].replace(':', ' ').split()
        key = (call, rows[call], last, tuple(plan.get(slot) for slot in slots))
        if key not in built:
            built[key] = lower(**merlin(*rows), call=call, plan=plan,
                               out=tmp_path_factory.mktemp(rows[call].split()[0]) / 'work', last=last, **target)
        return built[key]
    return make


def gate(target, rows=PAIR, **overrides):
    return dict(parameters=[], window=(DRAM_BASE, 1 << 20), cap=128_000_000,
                **merlin(*rows), **target) | overrides


def pair(build, *, last=True):
    return [build(0), build(1, last=last)]


def refused(fragments, target, message, **overrides):
    from atlas_mlir_native.region_image import Refused, link

    with pytest.raises(Refused, match=message):
        link(fragments, **gate(target, **overrides))


def launch(image, memory, base, destination):
    from penguin_application import execute

    rows = [dict(word_u32=word) for (word,) in struct.iter_unpack('<I', image)]
    return execute(dict(instructions=rows), bytes(memory), base, destination)[0]


def exact_and_mutated(region, values, expected, tmp_path):
    memory = bytearray(4 * SIZE)
    memory[:SIZE] = struct.pack(f'<{len(values)}H', *values)
    expected = struct.pack(f'<{len(values)}H', *expected)
    actual = launch(region.image, memory, DRAM_BASE, tmp_path / 'exact')
    assert actual[Z - DRAM_BASE:Z - DRAM_BASE + SIZE] == expected
    memory[5] ^= 0x01
    mutated = launch(region.image, memory, DRAM_BASE, tmp_path / 'mutated')
    assert mutated[Z - DRAM_BASE:Z - DRAM_BASE + SIZE] != expected


VALUES = [0x3f80 | (index % 128) | (index % 3 == 0) << 15 for index in range(SIZE // 2)]


def test_two_fragments_run_exact_and_a_one_byte_mutation_mismatches(build, target, tmp_path):
    from atlas_mlir_native.region_image import link

    exact_and_mutated(link(pair(build), **gate(target)), VALUES, [value + 0x100 for value in VALUES], tmp_path)


def test_a_read_outside_the_bound_ports_is_refused(build, target):
    from atlas_mlir_native.region_image import link

    rows = ('double x:y', 'stray y:z')
    reader = build(1, rows=rows, last=True)
    refused([build(0, rows=rows), reader], target, 'outside its bound ports', rows=rows)
    cleared = json.loads(reader.receipt) | dict(loads=[])
    forged = dataclasses.replace(reader, receipt=json.dumps(cleared, sort_keys=True))
    refused([build(0, rows=rows), forged], target, 'receipt differs from its proofs', rows=rows)
    link(pair(build), **gate(target))


def test_a_byte_written_on_one_branch_only_is_refused(build, target):
    from atlas_mlir_native.region_image import link

    once, both = ('once x:y', 'double y:z'), ('both x:y', 'double y:z')
    refused([build(0, rows=once), build(1, rows=once, last=True)], target,
            'fragment 0 does not always write byte .* of its result y', rows=once)
    link([build(0, rows=both), build(1, rows=both, last=True)], **gate(target, rows=both))


def test_a_pinned_slot_needs_an_initializer_and_no_write_between(build, target):
    from atlas_mlir_native.region_image import link

    rows, spill = ('init x:y', 'double x:w', 'reader :z'), ('init x:y', 'spill x:w', 'reader :z')
    first, keep, reader = build(0, rows=rows), build(1, rows=rows), build(2, rows=rows, last=True)
    refused([first, build(1, rows=spill), reader], target, 'may write pinned VMEM', rows=spill)
    refused([keep, reader], target, 'no earlier fragment initializes', rows=rows)
    late = ('init x:y', 'double x:w', 'late :z')
    refused([first, keep, build(2, rows=late, last=True)], target, 'may write pinned VMEM .* before reading it', rows=late)
    link([first, keep, reader], **gate(target, rows=rows))


def test_a_pinned_slot_saved_on_one_branch_only_is_refused(build, target, tmp_path):
    from atlas_mlir_native.region_image import link

    once, both = ('side-once x:y', 'reader :z'), ('side-both x:y', 'reader :z')
    refused([build(0, rows=once), build(1, rows=once, last=True)], target, 'no earlier fragment initializes',
            rows=once)
    region = link([build(0, rows=both), build(1, rows=both, last=True)], **gate(target, rows=both))
    skipped = [0] + VALUES[1:]
    exact_and_mutated(region, skipped, skipped, tmp_path)


def test_a_chain_of_stream_images_at_planned_slots_matches_the_three_run_alone(target, tmp_path):
    from atlas_mlir_native.families import vpu_family
    from atlas_mlir_native.region_image import link, lower
    from atlas_mlir_native.vpu_image import compile_stream_image

    tiles, span = 2, 2 * SIZE
    names = ('aten.mul.Tensor', 'aten.add.Tensor', 'aten.silu.default')
    rows = [vpu_family(name) for name in names]
    x, w1, w2, y, z, o = (DRAM_BASE + n * span for n in range(6))
    operands, results = [(x, w1), (y, w2), (z,)], [y, z, o]
    values = {at: struct.pack(f'<{span // 2}H', *((0x3c00 + index * seed % 0x500) | (index * seed % 7 == 0) << 15
                                                   for index in range(span // 2)))
              for at, seed in ((x, 37), (w1, 101), (w2, 59))}
    alone = dict(values)
    for row, firsts, result in zip(rows, operands, results):
        image, (inputs, outputs) = compile_stream_image(row, tiles, out=tmp_path / f'{row.name}-alone', **target)
        base = inputs[0]['address']
        memory = bytearray(outputs[-1]['address'] + SIZE - base)
        for n, slot in enumerate(inputs):
            tile = n // len(firsts) * SIZE
            at = slot['address'] - base
            memory[at:at + SIZE] = alone[firsts[n % len(firsts)]][tile:tile + SIZE]
        after = launch(image, memory, base, tmp_path / f'{row.name}-run')
        alone[result] = b''.join(after[slot['address'] - base:][:SIZE] for slot in outputs)

    chain = tuple(f'{name} {slots}' for name, slots in zip(names, ('x w1:y', 'y w2:z', 'z:o')))
    plan = {name: (at, at + span) for name, at in (('x', x), ('w1', w1), ('w2', w2), ('y', y), ('z', z), ('o', o))}
    linked = merlin(*chain, shape=(span // 2,))
    pieces = [lower(**linked, call=call, plan=plan, out=tmp_path / row.name, last=row is rows[-1], **target)
              for call, row in enumerate(rows)]
    region = link(pieces, **gate(target, **linked))
    memory = bytearray(6 * span)
    for at in (x, w1, w2):
        memory[at - DRAM_BASE:at - DRAM_BASE + span] = values[at]
    actual = launch(region.image, memory, DRAM_BASE, tmp_path / 'region')
    assert all(actual[at - DRAM_BASE:][:span] == alone[at] for at in results)
    memory[5] ^= 0x01
    mutated = launch(region.image, memory, DRAM_BASE, tmp_path / 'mutated')
    assert mutated[o - DRAM_BASE:][:span] != alone[o]


def test_overlapping_output_windows_are_refused(build, target):
    from atlas_mlir_native.region_image import link

    rows = ('double x:y', 'double x:u')
    again = build(1, rows=rows, plan=PLAN | {'u': (Y, Y + SIZE)}, last=True)
    refused([build(0), again], target, 'must not overlap', rows=rows)
    link(pair(build), **gate(target))


def test_each_fragment_keeps_the_call_and_slots_it_was_lowered_from(build, target):
    from atlas_mlir_native.region_image import link

    rows, other = ('double x:y', 'double x:w', 'double y:z'), ('double x:y', 'double x:w', 'double w:z')
    a, c, d = build(0, rows=rows), build(1, rows=rows), build(2, rows=rows, last=True)
    moved = build(2, rows=rows, plan=PLAN | {'y': (W, W + SIZE)}, last=True)
    refused([c, a, moved], target, 'fragment 1 lowers call 0, out of the Merlin dispatch order', rows=rows)
    refused([a, c, moved], target, 'fragment 2 reads y at .*, not where producer fragment 0 writes it', rows=rows)
    refused([a, c, d], target, 'slots that differ from call 2', rows=other)
    hosted = merlin(*rows)['deployment']
    hosted['calls'][1]['placement'] = 'host'
    refused([a, c, d], target, 'deployment calls differ from the linked program', rows=rows, deployment=hosted)
    refused([a, build(2, rows=other, last=True)], target, 'skips a device call', rows=other)
    refused([a, d], target, 'skips a device call', rows=rows)
    link([a, c, d], **gate(target, rows=rows))


def test_each_fragment_keeps_the_linked_operation_it_was_lowered_from(build, target, tmp_path):
    from atlas_mlir_native.region_image import Refused, link, lower

    good = pair(build)
    refused(good, target, r"fragment 1 was lowered from operations \[\['op1', 'double'\]\], not those of call 1",
            rows=('double x:y', 'twice y:z'))
    renamed = merlin(*PAIR)
    renamed['program'].manifest['regions'][1]['operations'] = ['op7']
    renamed['program'].manifest['instructions'][1]['key'] = 'op7'
    refused(good, target, 'fragment 1 was lowered from operations', **renamed)
    with pytest.raises(Refused, match=r"call 0 operations \[\['op0', 'unknown'\]\] have no lowering"):
        lower(**merlin('unknown x:y', 'double y:z'), call=0, plan=PLAN, out=tmp_path / 'none', last=False, **target)
    link(good, **gate(target))


def test_a_same_footprint_replacement_is_refused_whatever_the_compile_directory_holds(target, tmp_path):
    from atlas_mlir_native.region_image import Fragment, link, lower

    adds, muls = ((f'{name} x w:y', 'aten.silu.default y:z') for name in ('aten.add.Tensor', 'aten.mul.Tensor'))
    add, silu = (lower(**merlin(*adds), call=call, plan=PLAN, out=tmp_path / f'add{call}', last=call == 1, **target)
                 for call in (0, 1))
    mul = lower(**merlin(*muls), call=0, plan=PLAN, out=tmp_path / 'mul', last=False, **target)
    assert mul.image != add.image and json.loads(mul.member)['operands'] == json.loads(add.member)['operands']
    replacement = lambda name: LOWERINGS.get('twice')
    with pytest.raises(TypeError):
        lower(**merlin(*adds), call=0, plan=PLAN, out=tmp_path / 'resolver', last=False, lowering=replacement,
              **target)
    with pytest.raises(TypeError):
        link([add, silu], **gate(target, rows=adds), lowering=replacement)

    def directory(name, machine, virtual):
        work = tmp_path / name
        shutil.copytree(machine.work, work)
        shutil.copy(virtual.work / 'virtual.mlir', work / 'virtual.mlir')
        (work / 'member.json').write_text(add.member)
        return work
    for name, virtual in (('mul-record', mul), ('mul-machine-add-source', add)):
        forged = Fragment(directory(name, mul, virtual), mul.image, mul.receipt, add.member)
        refused([forged, silu], target, 'fragment 0 is not the image of call 0 at its recorded slots', rows=adds)
    stale = Fragment(directory('add-image-mul-machine', mul, mul), add.image, add.receipt, add.member)
    assert link([stale, silu], **gate(target, rows=adds)) == link([add, silu], **gate(target, rows=adds))


def test_deployment_context_and_placement_match_the_linked_regions_exactly(build, target, tmp_path):
    from atlas_mlir_native.region_image import Refused, link, lower

    crossed = (PAIR[0], 'host w:u', PAIR[1])
    refused([build(0), build(2, rows=crossed, last=True)], target, 'crosses a host call', rows=crossed)
    rows = (*PAIR, 'host z:w')
    for index, field, value in ((0, 'context_index', None), (2, 'placement', None), (0, 'context_index', False),
                                (1, 'context_index', True), (1, 'context_index', 1.0), (1, 'context_index', '1'),
                                (0, 'placement', 'Accelerator'), (0, 'placement', 'device'), (1, 'placement', ''),
                                (2, 'placement', 'cpu'), (2, 'placement', 'Host'), (2, 'placement', 'accelerator')):
        deployment = merlin(*rows)['deployment']
        if value is None:
            del deployment['calls'][index][field]
        else:
            deployment['calls'][index][field] = value
        refused(pair(build), target, 'deployment calls differ from the linked program regions', rows=rows,
                deployment=deployment)
        with pytest.raises(Refused, match='deployment calls differ from the linked program regions'):
            lower(deployment, merlin(*rows)['program'], call=0, plan=PLAN, out=tmp_path / 'never', last=False,
                  **target)
    link(pair(build), **gate(target, rows=rows))


def test_an_unbound_load_of_another_members_bytes_is_refused(build, target):
    from atlas_mlir_native.region_image import link

    rows = ('double x:y', 'double x:w', 'sum y:z')
    a, c = build(0, rows=rows), build(1, rows=rows)
    refused([a, c, build(2, rows=rows, last=True)], target, f'fragment 2 reads byte {W:#x} outside its bound ports',
            rows=rows)
    rows = ('double x:y', 'double x:w', 'total y w:z')
    link([a, c, build(2, rows=rows, last=True)], **gate(target, rows=rows))


def test_a_member_may_load_a_declared_region_input_directly(build, target):
    from atlas_mlir_native.region_image import link

    rows = ('double x:y', 'direct y:z')
    link([build(0, rows=rows), build(1, rows=rows, last=True)], **gate(target, rows=rows))


def test_empty_reversed_and_non_integer_slot_spans_are_refused(build, target, tmp_path):
    from atlas_mlir_native.region_image import Fragment, Refused, link, lower

    rows = ('double x:y', 'total y x:z')
    direct = build(1, rows=rows, last=True)
    for index, span in enumerate(((Y + SIZE, Y), (Y, Y), (Y, float(Y + SIZE)), (True, Y))):
        with pytest.raises(Refused, match='slot y needs a nonempty integer DRAM span'):
            lower(**merlin(*rows), call=1, plan=PLAN | {'y': span},
                  out=tmp_path / f'lower{index}', last=True, **target)
        record = json.loads(direct.member)
        record['operands'][0] = ['y', *span]
        work = shutil.copytree(direct.work, tmp_path / f'forged{index}')
        member = json.dumps(record, sort_keys=True)
        (work / 'member.json').write_text(member)
        refused([build(0), Fragment(work, direct.image, direct.receipt, member)], target,
                'slot y needs a nonempty integer DRAM span', rows=rows)
    link([build(0), direct], **gate(target, rows=rows))


def test_timing_premises_from_outside_a_fragment_are_refused(build, target):
    rows = ('one x:y', 'two y:z')
    refused([build(0, rows=rows), build(1, rows=rows, last=True)], target, 'timing proof assumes input-dram-contract',
            rows=rows)


def test_exits_arguments_bytes_and_bound_are_checked(build, target):
    from atlas_mlir_native.region_image import Refused, admit, link

    good, entry = pair(build), ('argument x:y', 'double y:z')
    refused([build(0, last=True), good[1]], target, 'does not fall through')
    refused(pair(build, last=False), target, 'does not complete the region')
    refused([build(0, rows=entry), good[1]], target, 'entry arguments', rows=entry)
    image = bytearray(b''.join(piece.image for piece in good))
    image[4] ^= 0x01
    with pytest.raises(Refused, match='joined bytes differ'):
        admit(bytes(image), good, **gate(target))
    region = link(good, **gate(target))
    refused(good, target, 'exceeds', cap=region.launch_instruction_bound - 1)
    assert link(good, **gate(target, cap=region.launch_instruction_bound)) == region
    from atlas_mlir_native.options import CodegenOptions, codegen_options

    with codegen_options(CodegenOptions(execution_instruction_limit=region.launch_instruction_bound - 1)):
        refused(good, target, 'exceeds', cap=128_000_000)


def test_an_exit_that_neither_falls_through_nor_completes_is_refused(build, target, monkeypatch):
    from atlas_mlir_native import region_image

    built = [*pair(build), *(build(0, rows=(row,)) for row in ('once x:y', 'spill x:w', 'side-both x:y'))]
    assert all(json.loads(piece.receipt)['unmarked_exits'] == 0 for piece in built)
    proved = region_image._proved
    digest = json.loads(built[0].receipt)['image_sha256']

    def past_the_end(work, binaries):
        receipt = json.loads(proved(work, binaries))
        return json.dumps(receipt | dict(unmarked_exits=int(receipt['image_sha256'] == digest)), sort_keys=True)

    monkeypatch.setattr(region_image, '_proved', past_the_end)
    first, second = built[:2]
    forged = dataclasses.replace(first, receipt=past_the_end(first.work, target['binaries']))
    refused([forged, second], target, 'fragment 0 has 1 exits that neither fall through nor complete')


def test_the_exit_stall_keeps_the_join_inside_every_issue_floor(build, target, tmp_path):
    from atlas_mlir_native.region_image import Fragment, Refused, _proved
    from atlas_mlir_native.vpu_image import _tool_module

    floors = _tool_module('check_delay_floors')
    rows = ('init x:y', 'double y:z')
    first, second = build(0, rows=rows), build(1, rows=rows, last=True)
    words = list(struct.unpack(f'<{len(first.image) // 4}I', first.image))
    names = [name for name, _ in floors._decode(target['design'], first.image)]
    exit_ = next(at for at, name in enumerate(names) if name == 'JAL' and floors.redirect_target(
        at, len(words), floors._operands('atlas.jump', words[at], {'kind': 'jal'})['offset']) == len(words))
    producer = max(at for at, name in enumerate(names[:exit_]) if name == 'VSTORE')
    stalls = [at for at in range(producer, exit_) if names[at] == 'DELAY']
    assert names[exit_ - 1] == 'DELAY' and len(stalls) == 2
    check = lambda image: floors.check_image(target['design'], image + second.image)
    assert check(first.image) == []
    pad = list(words)
    pad[exit_ - 1] = NOP
    assert check(struct.pack(f'<{len(pad)}I', *pad)) == []
    for at in stalls:
        words[at] = NOP
    late = check(struct.pack(f'<{len(words)}I', *words))
    assert late and all(record['word'] == producer and record['block_end'] == len(words) for record in late)
    drained = tmp_path / 'drained'
    shutil.copytree(first.work, drained)
    machine = (drained / 'machine.mlir').read_text()
    machine, count = re.subn(r'"atlas\.delay"\((%\d+)\) <\{cycles = \d+ : i32\}> \{atlas\.reason = "(?:atlas\.complete waits'
                             r'|a fallthrough exit)[^"]*", ',
                             r'"atlas.alu_imm"(\1) <{dst = 0 : i32, immediate = 0 : i32, kind = "addi", src = 0 : i32}> {',
                             machine)
    assert count == 2
    (drained / 'machine.mlir').write_text(machine)
    with pytest.raises(Refused, match='fails its proofs: .*atlas.complete waits'):
        _proved(drained, target['binaries'])
    refused([Fragment(drained, struct.pack(f'<{len(words)}I', *words), first.receipt, first.member), second], target,
            'fragment 0 is not the image of call 0 at its recorded slots', rows=rows)


@pytest.mark.parametrize('implementation', [
    'aten.to.dtype', 'vpu.bf16_to_f32', 'vpu.u8_to_i64', 'vpu.i32_to_f32', 'vpu.i64_to_f32', 'vpu.f32_to_bool',
])
def test_cast_stream_matches_independent_reference(implementation, target, tmp_path):
    import numpy as np
    from atlas_mlir_native.families import vpu_family
    from atlas_mlir_native.reference_eval.evaluator import Tensor, _convert
    from atlas_mlir_native.region_image import link, lower

    src, dst, policy = vpu_family(implementation).cast
    types = dict(f32='<u4', bf16='<u2', u8='u1', i32='<i4', i64='<i8', bool='?')
    count = SIZE // min(np.dtype(types[t]).itemsize for t in (src, dst))
    data = np.frombuffer(np.random.default_rng(9).bytes(count * np.dtype(types[src]).itemsize), types[src]).copy()
    data[0] = 0
    expected = _convert(Tensor(data, src), dst, cast_policy=policy).raw.tobytes()
    rows = (f'{implementation} x:y',)
    start = X + data.nbytes + SIZE
    plan = {'x': (X, X + data.nbytes), 'y': (start, start + len(expected))}
    linked = merlin(*rows, shape=(count,))
    piece = lower(**linked, call=0, plan=plan, out=tmp_path / 'piece', last=True, **target)
    region = link([piece], **gate(target, **linked))
    memory = bytearray(data.tobytes() + bytes([0xa5]) * (SIZE + len(expected)))
    actual = launch(region.image, memory, X, tmp_path / 'exact')
    assert any(expected) and actual[start - X:] == expected
    memory[data.itemsize - 1] ^= 1
    mutated = launch(region.image, memory, X, tmp_path / 'mutated')
    assert mutated[start - X:] != expected


@pytest.mark.parametrize('implementation', [
    'vpu.fp32_add', 'vpu.fp32_sub', 'vpu.fp32_mul', 'vpu.fp32_mul_one',
    'vpu.fp32_rotary', 'vpu.fp32_integral_exp2',
])
def test_scalar_stream_needs_typed_ports(implementation, target, tmp_path):
    from atlas_mlir_native.families import vpu_family
    from atlas_mlir_native.region_image import Refused, lower
    from atlas_mlir_native.vpu_image import stream_source

    row = vpu_family(implementation)
    with pytest.raises(Refused, match='typed'):
        lower(**merlin(f'{implementation} {" ".join(row.inputs)}:y'), call=0, plan=PLAN,
              out=tmp_path / 'piece', last=True, **target)
    with pytest.raises(ValueError, match='pointwise sequence'):
        stream_source(row, 1, target['geometry'])


@pytest.mark.parametrize('call, reason', [
    ('aten.add.Tensor x:y', '2 operands'),
    ('aten.silu.default x w:y', '1 operand'),
    ('aten.silu.default x:y z', '1 result'),
    ('aten.silu.default x:', '1 result'),
    ('aten.to.dtype x:y', 'slot x needs 4096 logical bytes, got 2048'),
    ('vpu.bf16_to_f32 x:y', 'slot y needs 4096 logical bytes, got 2048'),
    ('vpu.fp32_rotary x y z w:o', 'typed'),
    ('vpu.fp32_mul x:y', 'typed'),
])
def test_stream_refuses_unbound_ports_before_compiling(call, reason, target, tmp_path):
    from atlas_mlir_native.region_image import Refused, lower

    with pytest.raises(Refused, match=reason):
        lower(**merlin(call), call=0, plan=PLAN | {'o': (W + SIZE, W + 2 * SIZE)},
              out=tmp_path / 'piece', last=True, **target)
    assert not (tmp_path / 'piece').exists()


@pytest.mark.parametrize('implementation, spans, reason', [
    ('aten.mul.Tensor', (SIZE, 2 * SIZE, 2 * SIZE), 'broadcast'),
    ('aten.silu.default', (SIZE - 2, SIZE - 2), 'whole'),
    ('aten.to.dtype', (SIZE, SIZE // 2), 'whole'),
    ('aten.to.dtype', (SIZE, SIZE), 'element count'),
    ('vpu.bf16_to_f32', (SIZE, SIZE), 'element count'),
    ('aten.to.dtype', (1 << 29, 1 << 28), 'source limit'),
    ('vpu.bf16_to_f32', (1 << 25, 1 << 26), 'multiple slices'),
])
def test_stream_refuses_incompatible_extents(implementation, spans, reason):
    from atlas_mlir_native.region_image import Refused, stream_lowering

    from atlas_mlir_native.options import CodegenOptions, codegen_options

    with codegen_options(CodegenOptions(execution_instruction_limit=1_000_000)), pytest.raises(Refused, match=reason):
        stream_lowering(implementation)([(0, size) for size in spans[:-1]], [(X, X + spans[-1])], None)


def test_cast_result_feeds_a_second_cast_at_its_planned_address(target, tmp_path):
    from atlas_mlir_native.region_image import link, lower

    rows = ('vpu.bf16_to_f32 x:y', 'aten.to.dtype y:z')
    plan = {'x': (X, Y), 'y': (Y, W), 'z': (W, W + SIZE)}
    pieces = [lower(**merlin(*rows), call=i, plan=plan, out=tmp_path / str(i), last=i == 1, **target)
              for i in range(2)]
    region = link(pieces, **gate(target, rows=rows))
    source = struct.pack(f'<{len(VALUES)}H', *VALUES)
    actual = launch(region.image, source + bytes(3 * SIZE), X, tmp_path / 'pair')
    assert actual[SIZE:3 * SIZE] == struct.pack(f'<{len(VALUES)}I', *(x << 16 for x in VALUES))
    assert actual[3 * SIZE:] == source


def test_checked_cast_cannot_drop_its_status_port():
    from atlas_mlir_native import exact_float_device as exact, float_virtual
    from atlas_mlir_native.families import vpu_family

    row = vpu_family('aten.to.dtype')
    checked = dataclasses.replace(row, cast=(*row.cast[:2], exact.OPS[row.name][2]))
    plan = exact.prepare_source_plan(exact.cast_request(checked, 1024), io_memory_base=X)
    assert plan.requires_preflight
    with pytest.raises(ValueError, match='full-domain cast'):
        float_virtual.virtual_program(plan, cast_output=Z)


@pytest.mark.parametrize('entry', ['lower', 'gate'])
@pytest.mark.parametrize('case, reason', [
    ('short_cast', 'slot x needs 49152 logical bytes, got 4096'),
    ('masked_broadcast', 'identity'), ('missing_map', 'identity'), ('projected_map', 'identity'),
    ('channel_broadcast', 'operand maps'),
    ('literal', 'literal'), ('missing_types', 'typed SSA'), ('swapped_slots', 'slot w differs'),
    ('wrong_site', 'matching typed source'), ('view', 'forwarded view'),
])
def test_stream_checks_source_ports_before_compilation(case, reason, entry, target, tmp_path, monkeypatch):
    from atlas_mlir_native import region_image as ri

    if case == 'short_cast':
        linked = merlin('aten.to.dtype x:y', shape=(1, 8, 24, 64))
        sizes = (4096, 2048)
    elif case == 'channel_broadcast':
        linked = merlin('aten.add.Tensor x w:y', shape=(1, 512, 1, 512), shapes={'w': (1, 512, 1, 1)})
        linked['deployment']['calls'][0]['source_operand_maps'] = [[0, 1, 2, 3], [0, 1, 2, None]]
        sizes = (512 * 1024, 1024, 512 * 1024)
    else:
        shapes = {'w': (1, 1, 1024, 1024)} if case in ('masked_broadcast', 'missing_map') else {}
        linked = merlin('aten.add.Tensor x w:y', shape=(1, 12, 1024, 1024), shapes=shapes)
        sizes = (24 << 20,) * 3
    call = linked['deployment']['calls'][0]
    manifest = linked['program'].manifest
    region = manifest['regions'][0]
    if case in ('masked_broadcast', 'projected_map'):
        call['source_operand_maps'] = [[0, 1, 2, 3], [0, None, 2, 3]]
    elif case == 'literal':
        call['source_literal'] = {'operand': 1, 'dtype': 'bf16', 'bits': 0x3f80}
    elif case == 'missing_types':
        linked['program'] = manifest
    elif case == 'swapped_slots':
        region['inputs'] = ['w', 'x']
    elif case == 'wrong_site':
        call['source_sites'] = ['other']
    elif case == 'view':
        manifest['affine_views'] = {'w': {}}

    plan = {}
    start = X
    for slot, size in zip(region['inputs'] + region['outputs'], sizes, strict=True):
        plan[slot] = (start, start + size)
        start += size

    def unexpected(*args, **kwargs):
        pytest.fail('unproved ports reached compilation')

    monkeypatch.setattr(ri, 'fragment', unexpected)
    with pytest.raises(ri.Refused, match=reason):
        if entry == 'lower':
            ri.lower(**linked, call=0, plan=plan, out=tmp_path / 'never', last=True, **target)
        else:
            operands, results = ([[slot, *plan[slot]] for slot in region[key]]
                                 for key in ('inputs', 'outputs'))
            member = json.dumps(dict(call=0, last=True, operations=ri._operations(manifest, 0),
                                     operands=operands, results=results))
            (tmp_path / 'member.json').write_text(member)
            ri.link([ri.Fragment(tmp_path, b'', '', member)], **linked, **target,
                    parameters=[], window=(X, start - X), cap=128_000_000)


def test_feature_streams_fall_through_at_their_typed_ports(target, tmp_path):
    from atlas_mlir_native.region_image import Refused, admit, link, lower

    shape = (1, 24, 512)
    span = 24 * 512 * 2
    linked = merlin('aten.mul.Tensor x scale:y', 'aten.add.Tensor y bias:z',
                    shape=shape, shapes={'scale': (1, 1, 512), 'bias': (1, 1, 512)})
    for call in linked['deployment']['calls']:
        call['source_operand_maps'] = [[0, 1, 2], [0, None, 2]]
    start = X + 2 * SIZE
    plan = {'scale': (X, X + 1024), 'bias': (Y, Y + 1024),
            **{name: (start + i * span, start + (i + 1) * span) for i, name in enumerate('xyz')}}
    pieces = [lower(**linked, call=i, plan=plan, out=tmp_path / str(i), last=i == 1, **target)
              for i in range(2)]
    options = gate(target, **linked)
    region = link(pieces, **options)
    assert region.launch_instruction_bound == 2 + sum(json.loads(p.receipt)['instruction_bound'] for p in pieces)
    with pytest.raises(Refused, match='exceeds'):
        link(pieces, **(options | dict(cap=region.launch_instruction_bound - 1)))
    with pytest.raises(Refused, match='joined bytes'):
        admit(bytes([region.image[0] ^ 1]) + region.image[1:], pieces, **options)
    linked['deployment']['calls'][1]['source_operand_maps'][1][1] = 1
    with pytest.raises(Refused, match='operand maps'):
        link(pieces, **options)

    def encode(values):
        return b''.join(struct.pack('<f', v)[2:] for v in values)

    scale = [1 + j % 3 for j in range(512)]
    bias = [2 + j % 5 for j in range(512)]
    x = [1 + i % 17 for i in range(24 * 512)]
    y = [v * scale[i % 512] for i, v in enumerate(x)]
    z = [v + bias[i % 512] for i, v in enumerate(y)]
    memory = bytearray(2 * SIZE + 3 * span)
    for name, values in zip(('scale', 'bias', 'x'), (scale, bias, x)):
        first, end = plan[name]
        memory[first - X:end - X] = encode(values)
    actual = launch(region.image, memory, X, tmp_path / 'joined')
    assert actual[-2 * span:] == encode(y + z)
    stats = json.loads((tmp_path / 'joined' / 'stats.json').read_text())
    assert stats['total_instructions'] <= region.instruction_bound
    assert stats['dram_read_bytes'] == 2 * (span + 1024)
    assert stats['dram_write_bytes'] == 2 * span
    memory[start - X + 1] ^= 1
    mutated = launch(region.image, memory, X, tmp_path / 'mutated')
    assert mutated[-span:] != encode(z)


@pytest.mark.parametrize("keep, limit, stride", [
    (True, None, None), (False, None, None), (True, 1000, None),
    (False, None, 1), (False, None, 2),
])
def test_published_broadcast_chain(target, tmp_path, keep, limit, stride):
    import ctypes
    from pathlib import Path

    import torch
    from m2m import convert
    from merlin.compiler.frontend import ir
    from merlin.compiler.frontend.prepare import FrontendProgram

    from atlas_mlir.exactness import check_model
    from atlas_mlir.toolchain import data_root
    from atlas_mlir_native.authored_application import publish_application
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.mixed import MixedProgram, _describe
    from atlas_mlir_native.mixed_authored import AuthoredSource
    from atlas_mlir_native.model_import import decompositions
    from atlas_mlir_native.options import CodegenOptions, codegen_options
    from atlas_mlir_native.soc import SOC

    class ScaleShift(torch.nn.Module):
        def forward(self, x, scale, bias):
            if stride:
                bias = bias[:, 1536:1536 + 512 * stride:stride].unsqueeze(1)
            y = x * scale
            z = y + bias
            return (y, z) if keep else (z,)

    x = (torch.arange(24 * 512).reshape(1, 24, 512) % 17 + 1).bfloat16()
    side = torch.arange(512).reshape(1, 1, 512)
    bias = torch.arange(6 * 512).reshape(1, -1) if stride else side
    inputs = x, (side % 3 + 1).bfloat16(), (bias % 5 + 2).bfloat16()
    joined = limit is None and stride != 2
    model = ScaleShift()
    saved = torch.export.export(model, inputs)
    text = ir.print_generic(convert(saved, inputs, decompositions=decompositions("chip_bf16")).module)
    path = tmp_path / "program.mlir"
    path.write_text(text)
    base = SOC.memory_region("ddr").base
    start = target["geometry"].input_base
    memory = dict(profile="test", agfi="test", profile_sha256="0" * 64, base=base,
                  capacity_bytes=start - base + 2**21, evidence="small application window")
    design, binaries = target["design"], target["binaries"]
    app = tmp_path / "application"
    with codegen_options(CodegenOptions(execution_instruction_limit=limit)):
        selection = ImageSelection(design, binaries, target_memory=memory)
        prepared = FrontendProgram.from_prepared_ir("forward", text)
        adapter = AuthoredSource(path, arguments=(), values=(), receipt={"atlas": {"calls": []}},
                                 image_selection=selection, prepared=prepared, views=True)
        info = _describe(adapter, authored=True, views=True)
        assert [cmd["target"] for cmd in info["instructions"]] == ["device", "device"]
        if stride:
            slot = info["instructions"][1]["reads"][1]
            assert info["affine_views"][slot] == dict(base=adapter.inputs[2], offset=1536, strides=[0, 0, stride])
        if joined:
            region, = info["regions"]
            assert region["operations"] == [cmd["key"] for cmd in info["instructions"]]
            assert region["outputs"] == adapter.returns
            edge, = info["dispatch_search"]["selected_edges"]
            assert edge["operand"] == 0 and edge["value"] == ("op:3:0" if stride else "op:0:0")
            assert tuple(region["operations"]) in adapter.chains
        else:
            assert not adapter.chains and len(info["regions"]) == 2
        if limit:
            assert any("instruction budget" in why or "exceeds 1000" in why
                       for key, why in selection._refusals.items() if key[0] == "broadcast")
        publish_application(MixedProgram(adapter, info, "test"), design, app, clock=1, binaries=binaries,
                            target_memory=memory, runtime=data_root() / "runtime")
    deployment = json.loads((app / "deployment.json").read_text())
    if joined:
        call, = deployment["calls"]
        assert [m["family"] for m in call["members"]] == ["mul", "add"]
        assert call["dma_bytes_per_invocation"] == 100352
    images, plans = [], {}
    for image in deployment["provider"]["images"]:
        raw = (app / image["path"]).read_bytes()
        assert image["sha256"] == check_model.digest(raw) and len(raw) == image["bytes"] <= 32768 * 4
        images.append(raw)
        plans[image["sha256"]] = json.loads((app / Path(image["path"]).parent / "execution_plan.json").read_text())
    library = ctypes.CDLL(str(check_model.build_library(tmp_path, tmp_path)[0]))

    def encode(tensor):
        return tensor.view(torch.int16).numpy().tobytes()

    payload = bytearray(deployment["window_required_bytes"])
    for row, tensor in zip(deployment["inputs"], inputs, strict=True):
        offset = row["address"] - start
        payload[offset:offset + row["bytes"]] = encode(tensor)
    expected = [encode(v) for v in model(*inputs)]
    window = check_model.FixedWindow(start, memory["capacity_bytes"] - (start - base))
    try:
        for label, verdict in (("positive", "EXACT"), ("negative", "MISMATCH")):
            if label == "negative":
                payload[deployment["inputs"][0]["address"] - start + 1] ^= 128
            result = check_model.run_case(label, bytes(payload), library, deployment, images, plans, expected,
                                          tmp_path / label, atlas_root=data_root())
            assert result["result"] == verdict and result["launch_count"] == (1 if joined else 2)
            assert sum(count for _, count in result["launch_trace"]) == result["total_instructions"]
            for index, retired in result["launch_trace"]:
                bound = deployment["provider"]["images"][index]["launch_instruction_bound"]
                assert 0 < retired <= bound <= (limit or 128_000_000)
            assert len(result["outputs"]) == len(expected)
            assert all(o["role"] == "public_output" and o["exact"] == (label == "positive")
                       for o in result["outputs"])
            assert result["dma"]["bytes"] == dict(load=51200 if joined else 98304, store=49152)
    finally:
        window.close()
