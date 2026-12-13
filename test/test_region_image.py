"""A region image joins fallthrough fragments behind one gate that fails closed."""
import dataclasses
import json
import os
import re
import shutil
import struct

import pytest

DRAM_BASE = 0x9000_0000

pytestmark = pytest.mark.skipif(not (os.environ.get('ATLAS_PENGUIN_ROOT') and os.environ.get('ATLAS_OOT_BIN_DIR')),
                                reason='select penguin-perfmodel and Atlas tools')

S, T, P = '!atlas.virtual_state', '!atlas.virtual_bf16', '!atlas.virtual_spill'
SIZE = 2048
X, Y, Z, W = (DRAM_BASE + n * 8192 for n in range(4))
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


@pytest.fixture(scope='module')
def build(target, tmp_path_factory):
    from atlas_mlir_native.region_image import fragment

    built = {}

    def make(name, body, *, output, last=False, **options):
        key = (name, last)
        if key not in built:
            built[key] = fragment(program(body, output=output, **options), tmp_path_factory.mktemp(name) / 'work',
                                  last=last, **target)
        return built[key]
    return make


def gate(target, **overrides):
    return dict(inputs=[(X, X + SIZE)], parameters=[], cap=128_000_000, **target) | overrides


def pair(build, *, last=True):
    return [build('a', double(X, Y), output=Y), build('b', double(Y, Z), output=Z, last=last)]


def refused(fragments, target, message, **overrides):
    from atlas_mlir_native.region_image import Refused, link

    with pytest.raises(Refused, match=message):
        link(fragments, **gate(target, **overrides))


def exact_and_mutated(region, values, expected, tmp_path):
    from penguin_application import execute

    rows = [dict(word_u32=word) for (word,) in struct.iter_unpack('<I', region.image)]
    memory = bytearray(3 * 8192 + SIZE)
    memory[:SIZE] = struct.pack(f'<{len(values)}H', *values)
    expected = struct.pack(f'<{len(values)}H', *expected)
    actual, _ = execute(dict(instructions=rows), bytes(memory), DRAM_BASE, tmp_path / 'exact')
    assert actual[Z - DRAM_BASE:Z - DRAM_BASE + SIZE] == expected
    memory[5] ^= 0x01
    mutated, _ = execute(dict(instructions=rows), bytes(memory), DRAM_BASE, tmp_path / 'mutated')
    assert mutated[Z - DRAM_BASE:Z - DRAM_BASE + SIZE] != expected


VALUES = [0x3f80 | (index % 128) | (index % 3 == 0) << 15 for index in range(SIZE // 2)]


def test_two_fragments_run_exact_and_a_one_byte_mutation_mismatches(build, target, tmp_path):
    from atlas_mlir_native.region_image import link

    exact_and_mutated(link(pair(build), **gate(target)), VALUES, [value + 0x100 for value in VALUES], tmp_path)


def test_a_read_of_an_unwritten_byte_is_refused(build, target):
    from atlas_mlir_native.region_image import link

    reader = build('w', double(W, Z), output=Z, last=True)
    refused([build('a', double(X, Y), output=Y), reader], target, 'which no earlier fragment always writes')
    cleared = json.loads(reader.receipt) | dict(loads=[])
    forged = dataclasses.replace(reader, receipt=json.dumps(cleared, sort_keys=True))
    refused([build('a', double(X, Y), output=Y), forged], target, 'receipt differs from its proofs')
    link(pair(build), **gate(target))


def test_a_byte_written_on_one_branch_only_is_refused(build, target):
    from atlas_mlir_native.region_image import link

    refused([build('once', one_branch(False), output=Y), pair(build)[1]], target, 'which no earlier fragment always writes')
    link([build('both', one_branch(True), output=Y), pair(build)[1]], **gate(target))


def test_a_pinned_slot_needs_an_initializer_and_no_write_between(build, target):
    from atlas_mlir_native.region_image import link

    first = build('init', pinned('contraction_side_init', Y), output=Y, side=True)
    keep = build('keep', double(X, W), output=W)
    reader = build('reader', pinned('contraction_side', Z), output=Z, side=True, last=True)
    refused([first, build('spill', scatter(W), output=W), reader], target, 'may write pinned VMEM')
    refused([keep, reader], target, 'no earlier fragment initializes')
    late = build('late', scatter(Z, resident=True), output=Z, side=True, last=True)
    refused([first, late], target, 'may write pinned VMEM .* before reading it')
    link([first, keep, reader], **gate(target))


def test_a_pinned_slot_saved_on_one_branch_only_is_refused(build, target, tmp_path):
    from atlas_mlir_native.region_image import link

    reader = build('reader', pinned('contraction_side', Z), output=Z, side=True, last=True)
    refused([build('side-once', side_on_branch(False), output=Y, side=True), reader], target,
            'no earlier fragment initializes')
    region = link([build('side-both', side_on_branch(True), output=Y, side=True), reader], **gate(target))
    skipped = [0] + VALUES[1:]
    exact_and_mutated(region, skipped, skipped, tmp_path)


def test_timing_premises_from_outside_a_fragment_are_refused(build, target):
    refused([build('one', double(X, Y), output=Y, contract=1), build('two', double(Y, Z), output=Z, last=True, contract=2)],
            target, 'timing proof assumes input-dram-contract')


def test_exits_arguments_bytes_and_bound_are_checked(build, target):
    from atlas_mlir_native.region_image import Refused, admit, link

    good = pair(build)
    refused([build('a', double(X, Y), output=Y, last=True), good[1]], target, 'does not fall through')
    refused(pair(build, last=False), target, 'does not complete the region')
    refused([build('argument', double(X, Y), output=Y, argument=True), good[1]], target, 'entry arguments')
    image = bytearray(b''.join(piece.image for piece in good))
    image[4] ^= 0x01
    with pytest.raises(Refused, match='joined bytes differ'):
        admit(bytes(image), good, **gate(target))
    region = link(good, **gate(target))
    refused(good, target, 'exceeds', cap=region.launch_instruction_bound - 1)
    assert link(good, **gate(target, cap=region.launch_instruction_bound)) == region


def test_an_exit_that_neither_falls_through_nor_completes_is_refused(build, target, monkeypatch):
    from atlas_mlir_native import region_image

    built = [*pair(build), build('once', one_branch(False), output=Y), build('spill', scatter(W), output=W),
             build('side-both', side_on_branch(True), output=Y, side=True)]
    assert all(json.loads(piece.receipt)['unmarked_exits'] == 0 for piece in built)
    proved = region_image._proved

    def past_the_end(work, binaries):
        receipt = json.loads(proved(work, binaries))
        return json.dumps(receipt | dict(unmarked_exits=int(work == built[0].work)), sort_keys=True)

    monkeypatch.setattr(region_image, '_proved', past_the_end)
    first, second = built[:2]
    forged = dataclasses.replace(first, receipt=past_the_end(first.work, target['binaries']))
    refused([forged, second], target, 'fragment 0 has 1 exits that neither fall through nor complete')


def test_the_exit_stall_keeps_the_join_inside_every_issue_floor(build, target, tmp_path):
    from atlas_mlir_native.region_image import Fragment
    from atlas_mlir_native.vpu_image import _tool_module

    floors = _tool_module('check_delay_floors')
    first, second = build('init', pinned('contraction_side_init', Y), output=Y, side=True), pair(build)[1]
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
    refused([Fragment(drained, struct.pack(f'<{len(words)}I', *words), first.receipt), second], target,
            'fails its proofs: .*atlas.complete waits')
