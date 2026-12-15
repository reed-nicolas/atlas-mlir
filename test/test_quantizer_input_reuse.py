"""Dynamic groups reuse loaded tiles across finite scale selection."""
from dataclasses import replace

import pytest

from atlas_mlir_native.activation_quantize_device import prepare_plan, virtual_program
from atlas_mlir_native.binding import DRAM_BASE
from atlas_mlir_native.options import codegen_options, current_codegen_options
from atlas_mlir_native.restoration_budget import instruction_bound
from test_activation_quantize_device import dynamic_source, host_reference
from test_exponent_restoration import compile_fixture


@pytest.mark.parametrize('pipeline', ['mandatory', 'optimized'])
@pytest.mark.parametrize('width', [32,64,96,128,256,512,1024,2048])
def test_exact_group_codes_exponents_guards_and_read_traffic(tmp_path, pipeline, width):
    from penguin_application import execute

    source = dynamic_source(shape=(3,width), reduce='token', rule='nc')
    with codegen_options(replace(current_codegen_options(), io_memory_bytes=1048576)):
        plan = prepare_plan(source)
        virtual = virtual_program(plan)
        machine, program = compile_fixture(virtual, pipeline=pipeline)
        assert instruction_bound(virtual, machine, program)['admitted']
    special = (0,0x8000,1,0x807f,0x7f80,0xff80,0x7fc1,0xffa3)
    raw = bytearray()
    for index in range(plan.count):
        row, lane = divmod(index, width)
        value = (special[lane] if row == 0 and lane < len(special) else
                 (0x3b00 + row*128 + lane%128) | ((lane%3 == 0) << 15))
        raw.extend(value.to_bytes(2,'little'))
    expected_codes, expected_exponents = host_reference(source, bytes(raw))
    memory = bytearray([0xa5])*(plan.workspace_bytes+64)
    memory[:len(raw)] = raw
    actual, stats = execute(program, memory, DRAM_BASE, tmp_path / 'run')
    code_at, exponent_at = plan.code_address-DRAM_BASE, plan.exponent_address-DRAM_BASE
    assert actual[:len(raw)] == raw
    assert actual[code_at:code_at+len(expected_codes)] == expected_codes
    assert actual[exponent_at:exponent_at+len(expected_exponents)] == expected_exponents
    assert actual[plan.workspace_bytes:] == bytes([0xa5])*64
    single_tile = width <= 1024 and width & (width-1) == 0
    assert stats['dram_read_bytes'] == len(raw)*(1 if single_tile else 2)


@pytest.mark.parametrize('pipeline', ['mandatory', 'optimized'])
def test_finite_peak_across_nonfinite_tiles(tmp_path, pipeline):
    from penguin_application import execute

    source = dynamic_source(shape=(7, 96), reduce='token', rule='nc')
    plan = prepare_plan(source)
    virtual = virtual_program(plan)
    machine, program = compile_fixture(virtual, pipeline=pipeline)
    assert instruction_bound(virtual, machine, program)['admitted']

    finite = [0x3f80] * 32
    exceptional = [0x7f80, 0xff80, 0x7fc1, 0xffa3] * 8
    hidden_peak = [0xc200] + exceptional[1:]
    larger_peak = [0x4400] + finite[1:]
    subnormal = [0x807f] + exceptional[1:]
    words = (hidden_peak + finite + exceptional +
             finite + exceptional + hidden_peak +
             exceptional * 3 +
             hidden_peak + larger_peak + finite +
             exceptional + subnormal + exceptional +
             [0x7f80] + finite[1:] + finite * 2 +
             [0xff80] + finite[1:] + finite * 2)
    raw = b''.join(word.to_bytes(2, 'little') for word in words)
    codes, exponents = host_reference(source, raw)
    memory = bytearray([0xa5]) * (plan.workspace_bytes + 64)
    memory[:len(raw)] = raw
    actual, stats = execute(program, memory, DRAM_BASE, tmp_path / 'run')
    assert actual[:len(raw)] == raw
    assert actual[plan.code_address - DRAM_BASE:plan.exponent_address - DRAM_BASE] == codes
    assert actual[plan.exponent_address - DRAM_BASE:plan.workspace_bytes] == exponents.ljust(plan.exponent_bytes, b'\0')
    assert actual[plan.workspace_bytes:] == bytes([0xa5]) * 64
    assert stats['dram_read_bytes'] == 2 * len(raw)


@pytest.mark.parametrize('groups,width,pipeline', [
    (1, 28960, 'mandatory'), (1, 29088, 'mandatory'), (1, 29792, 'optimized'),
    (175, 160, 'mandatory'), (181, 160, 'optimized'),
])
def test_multitile_scan_fits_default_instruction_limit(groups, width, pipeline):
    from atlas_mlir_native.activation_quantize_device import prove_plan

    source = dynamic_source(shape=(groups, width), reduce='token', rule='nc')
    with codegen_options(replace(current_codegen_options(), io_memory_bytes=1048576)):
        _, _, _, proof, _ = prove_plan(prepare_plan(source), _pipeline=pipeline)
    assert proof['instruction_bound'] <= proof['max_instructions'] == 1_000_000


@pytest.mark.parametrize('pipeline', ['mandatory', 'optimized'])
def test_reuse_preserves_instruction_refusals(pipeline):
    from atlas_mlir_native.activation_quantize_device import prove_plan
    from merlin.compiler.semantic.target_binding import NativeCompilationError

    with codegen_options(replace(current_codegen_options(), io_memory_bytes=1048576)):
        source = dynamic_source(shape=(2, 3, 5408), reduce='head_block', rows=2, rule='nc')
        with pytest.raises(NativeCompilationError, match='instruction bound exceeds'):
            prove_plan(prepare_plan(source), _pipeline=pipeline)


@pytest.mark.parametrize('pipeline,steps,size', [('mandatory', 10585, 1768), ('optimized', 10242, 1720)])
def test_reuse_preserves_caller_limits(pipeline, steps, size):
    from atlas_mlir_native.activation_quantize_device import prove_plan
    from merlin.compiler.semantic.target_binding import NativeCompilationError

    plan = prepare_plan(dynamic_source(shape=(3, 96), reduce='token', rule='nc'))
    options = replace(current_codegen_options(), execution_instruction_limit=steps, program_size_limit_bytes=size)
    with codegen_options(options):
        _, _, program, proof, _ = prove_plan(plan, _pipeline=pipeline)
        assert proof['instruction_bound'] < steps
        assert len(program['instructions']) * 4 < size
    with codegen_options(replace(options, execution_instruction_limit=steps - 1)):
        with pytest.raises(NativeCompilationError, match='instruction bound exceeds'):
            prove_plan(plan, _pipeline=pipeline)
    with codegen_options(replace(options, program_size_limit_bytes=size - 4)):
        with pytest.raises(NativeCompilationError, match='policy limit'):
            prove_plan(plan, _pipeline=pipeline)
