"""Completed panels retain exact output and avoid the final DRAM round trip."""
from collections import Counter
from dataclasses import replace
import re
from penguin_model import run_at

import pytest

from atlas_mlir_native.already_quantized import prepare_source
from atlas_mlir_native.binding import DRAM_BASE
from atlas_mlir_native.exponent_restoration import guard_record
from atlas_mlir_native.quantized_loop import execution_layout, virtual_source
from atlas_mlir_native.restoration_budget import instruction_bound
from atlas_mlir_native.options import CodegenOptions, codegen_options
from test_already_quantized import source_request
from test_exponent_restoration import compile_fixture
from test_quantized_prefix_reuse import memory_fixture


@pytest.mark.parametrize('m,n,k,inline', [
    (64, 65, 2048, True), (128, 65, 768, True),
    (225, 35, 3073, False), (128, 65, 5632, False),
    (128, 35, 4096, True), (128, 35, 4097, False)])
def test_guard_receipt_names_every_emitted_factor_loop(m, n, k, inline):
    with codegen_options(CodegenOptions(io_memory_bytes=67108864)):
        plan = prepare_source(source_request(m=m, n=n, k=k, batch=()))
        layout = execution_layout(plan, operand_reuse='panel-cache')
        virtual = virtual_source(plan, layout)
        record = guard_record(plan, layout)
        rows = layout['operand_reuse_panel_m_tiles']
        if inline:
            assert record['schema'] == 'atlas.exponent_restoration_guards.v2'
            guards = record['guards']
            assert len(guards) == rows
            assert 'restore_m_header' not in virtual
        else:
            assert record['schema'] == 'atlas.exponent_restoration_guard.v1'
            guards = [record]
            assert 'restore_m_header' in virtual
        assert len(guards) == virtual.count('atlas.exponent_restoration_guard =')
        labels = set(re.findall(r'^\s*\^(\w+)\(', virtual, re.MULTILINE))
        for guard in guards:
            for key in ('guard_block', 'vector_block', 'scalar_block', 'factor_body',
                        'factor_done', 'join_block', 'factor_header'):
                assert guard[key] in labels


@pytest.mark.parametrize('m,n,k,row_scales', [
    (128, 35, 4096, False), (128, 35, 4097, False), (97, 35, 257, True), (225, 65, 768, False), (225, 35, 3073, False)])
def test_penguin_panels_preserve_all_memory_and_late_rejection(tmp_path, m, n, k, row_scales):
    with codegen_options(CodegenOptions( io_memory_bytes=67108864, execution_instruction_limit=128000000)):
        source = source_request(m=m, n=n, k=k, batch=())
        if row_scales:
            source = replace(source, nodes=tuple(replace(node, type=replace(node.type, shape=(m, 1)))
                             if node.id == 'sx' else node for node in source.nodes))
        plan = prepare_source(source)
        programs = []
        for policy in ('wide-cache', 'panel-cache'):
            layout = execution_layout(plan, operand_reuse=policy)
            virtual = virtual_source(plan, layout)
            machine, physical = compile_fixture(virtual, pipeline='optimized')
            assert instruction_bound(virtual, machine, physical)['admitted']
            binary = b''.join(row['word_u32'].to_bytes(4, 'little') for row in physical['instructions'])
            assert len(binary) <= 131072
            programs.append(binary)
        initial = memory_fixture(plan, layout)
        initial.extend(bytes([0xa5]) * (-len(initial) % 4096))
        for rejected in (False, True):
            if rejected:
                offset = layout['exponent_addresses'][1] - DRAM_BASE + ((n-1)//32*512 + (n-1)%32)*4
                initial[offset:offset+4] = (1000).to_bytes(4, 'little')
            outputs = []
            for program in programs:
                run, actual = run_at(program, DRAM_BASE, initial, interlocked=True, scratch=tmp_path)
                assert run.halted and run.halt == 'ecall', (run.stop, run.halt, run.error)
                start = layout['output_addresses'][0] - DRAM_BASE
                status = layout['status_address'] - DRAM_BASE
                end = status + layout['status_bytes']
                assert actual[:start] == initial[:start] and actual[end:] == initial[end:]
                assert bool(int.from_bytes(actual[status:status+4], 'little')) == rejected
                outputs.append(actual)
            assert outputs[0] == outputs[1]


@pytest.mark.parametrize('m,n,k,row_scales', [
    (33, 35, 1025, False), (97, 65, 2049, True), (128, 65, 257, True)])
def test_exact_output_and_executed_dma_counts(tmp_path, m, n, k, row_scales):
    source = source_request(m=m, n=n, k=k, batch=())
    if row_scales:
        source = replace(source, nodes=tuple(
            replace(node, type=replace(node.type, shape=(m, 1)))
            if node.id == 'sx' else node for node in source.nodes))
    with codegen_options(CodegenOptions(io_memory_bytes=67108864,
                                       execution_instruction_limit=128000000)):
        plan = prepare_source(source)
        outputs = []
        for policy in ('wide-cache', 'panel-cache'):
            layout = execution_layout(plan, operand_reuse=policy)
            virtual = virtual_source(plan, layout)
            machine, physical = compile_fixture(virtual, pipeline='optimized')
            assert instruction_bound(virtual, machine, physical)['admitted']
            binary = b''.join(row['word_u32'].to_bytes(4, 'little')
                              for row in physical['instructions'])
            assert len(binary) <= 131072
            initial = memory_fixture(plan, layout)
            initial.extend(bytes([0xa5]) * (-len(initial) % 4096))
            run, actual = run_at(binary, DRAM_BASE, initial, interlocked=True, scratch=tmp_path)
            assert run.halted and run.halt == 'ecall', (run.stop, run.halt, run.error)
            start = layout['output_addresses'][0] - DRAM_BASE
            status = layout['status_address'] - DRAM_BASE
            end = status + layout['status_bytes']
            assert actual[:start] == initial[:start] and actual[end:] == initial[end:]
            assert int.from_bytes(actual[status:status + 4], 'little') == 0
            outputs.append(actual)
            if policy == 'panel-cache':
                counts = Counter(row['op'] for row in run.dma)
                mc, nc, kc = ((value + 31) // 32 for value in (m, n, k))
                rows = layout['operand_reuse_panel_m_tiles']
                width = layout['operand_reuse_panel_k_tiles']
                phases = (kc + width - 1) // width
                # A once per row, W once per row panel, two exponent pages
                # per completed tile, and only *intermediate* partial reloads.
                reads = mc * kc + (mc // rows) * nc * kc
                reads += (2 + phases - 1) * mc * nc
                assert counts['load'] == reads
                assert counts['store'] == phases * mc * nc + 1  # sticky status
        assert outputs[0] == outputs[1]
