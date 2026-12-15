"""Shared declared geometry for retained prefix-transfer regression controls."""
from dataclasses import replace
from atlas_mlir_native.options import codegen_options, current_codegen_options


def options():
    return codegen_options(replace(current_codegen_options(), io_memory_bytes=67108864,
                                   execution_instruction_limit=128000000, exponent_page_cache=True))


def cycle(physical, layout, memory, *, functional=False):
    from types import SimpleNamespace
    from penguin_model import penguin_identity, run_at

    before = penguin_identity()

    binary = b''.join(row['word_u32'].to_bytes(4, 'little') for row in physical['instructions'])
    base = layout['input_addresses'][0]
    run, actual = run_at(binary, base, memory, interlocked=True, vmem_fill=0xcd,
                         max_cycles=100_000_000 if functional else 2_000_000)
    if functional:
        assert run.instructions <= 1_000_000
    assert before == penguin_identity()
    begin = layout['output_addresses'][0] - base
    end = layout['status_address'] - base + layout['status_bytes']
    assert actual[:begin] == memory[:begin]
    assert actual[end:] == memory[end:]
    assert run.halted and run.halt == 'ecall', (run.stop, run.halt, run.error)
    assert all(row['bytes'] % 32 == 0 for row in run.dma)
    beats = {op: sum(row['bytes'] // 32 for row in run.dma if row['op'] == op) for op in ('load', 'store')}
    return actual, SimpleNamespace(load_beats=beats['load'], store_beats=beats['store'], cycles=run.cycles)
