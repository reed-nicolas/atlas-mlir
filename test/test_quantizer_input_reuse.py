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
        source = dynamic_source(shape=(2, 3, 5408), reduce='block', rows=2, rule='nc')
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


@pytest.mark.parametrize('pipeline', ['mandatory', 'optimized'])
@pytest.mark.parametrize('shape,rule,values', [
    ((2, 3, 16), 'nc', [0x3f80] * 3 + [0x4400] + [0x3f80] * 2),
    ((2, 3, 48), 'ref', [0x3f80] * 2 + [0x4200] + [0x3f80] * 3),
    ((2, 3, 96), 'ref', [0x3f80] * 2 + [0x4200] + [0x3f80] * 3),
    ((2, 3, 96), 'nc', [0x3f80] * 3 + [0x4400] + [0x3f80] * 2),
    ((3, 5, 96), 'ref', [0x3f80, 0x7f80, 0xc200, 0xff80, 0x807f] * 3),
    ((2, 3, 5408), 'nc', [0x3f80] * 3 + [0x4400] + [0x3f80] * 2),
])
def test_head_block_stops_at_each_head(tmp_path, pipeline, shape, rule, values):
    from atlas_mlir_native.activation_quantize_device import prove_plan
    from penguin_application import execute

    source = dynamic_source(shape=shape, reduce='head_block', rows=2, rule=rule)
    raw = b''.join(word.to_bytes(2, 'little') * shape[-1] for word in values)
    with codegen_options(replace(current_codegen_options(), io_memory_bytes=1048576)):
        plan = prepare_plan(source)
        _, _, program, proof, _ = prove_plan(plan, _pipeline=pipeline)
        codes, exponents = host_reference(source, raw)
    assert proof['instruction_bound'] <= proof['max_instructions'] == 1_000_000
    memory = bytearray([0xa5]) * (plan.workspace_bytes + 64)
    memory[:len(raw)] = raw
    actual, stats = execute(program, memory, DRAM_BASE, tmp_path / 'run')
    assert actual == raw + codes + exponents.ljust(plan.exponent_bytes, b'\0') + bytes([0xa5]) * 64
    expected_reads = {16: 576, 48: 1472}.get(shape[-1], 2 * len(raw))
    assert stats['dram_read_bytes'] == expected_reads


@pytest.mark.parametrize('pipeline', ['mandatory', 'optimized'])
@pytest.mark.parametrize('shape,rows,budget', [
    ((2, 3, 16), 2, 4000),
    ((8, 9, 4), 8, 13000),
    ((4, 5, 264), 4, 1_000_000),
    ((2, 10, 32), 4, 1_000_000),
])
def test_head_block_live_lanes(tmp_path, pipeline, shape, rows, budget):
    from atlas_mlir_native.activation_quantize_device import prove_plan
    from penguin_application import execute

    source = dynamic_source(shape=shape, reduce='head_block', rows=rows, rule='nc')
    with codegen_options(replace(current_codegen_options(), io_memory_bytes=1048576,
                                 execution_instruction_limit=budget)):
        plan = prepare_plan(source)
        virtual, _, program, proof, _ = prove_plan(plan, _pipeline=pipeline)
        assert proof['instruction_bound'] <= proof['max_instructions'] == budget
        words = [0x3f80] * plan.count
        words[1] = 0x4400
        if shape[-1] == 16:
            words[plan.group_elements + 2] = 0x4400
        if rows == 4 and shape[-1] == 32:
            words[plan.group_elements:2 * plan.group_elements] = [0x7f80] * plan.group_elements
            words[2 * plan.group_elements:plan.head_elements] = [0xff80] * (2 * shape[-1])
            words[plan.head_elements - 1] = 0x807f
        if plan.group_elements > 992:
            assert '^full_chunk_lane(' in virtual
            words[991] = 0x7f80
            words[plan.head_elements + 991] = 0xc200
            words[2 * plan.head_elements + 992] = 0xff80
            words[2 * plan.head_elements + plan.group_elements - 1] = 0x4400
        raw = b''.join(word.to_bytes(2, 'little') for word in words)
        codes, exponents = host_reference(source, raw)
    memory = bytearray([0xa5]) * (plan.workspace_bytes + 64)
    memory[:len(raw)] = raw
    actual, _ = execute(program, memory, DRAM_BASE, tmp_path / 'run')
    assert actual == raw + codes + exponents.ljust(plan.exponent_bytes, b'\0') + bytes([0xa5]) * 64


@pytest.mark.parametrize('pipeline', ['mandatory', 'optimized'])
@pytest.mark.parametrize('width,limit,scan', [(16, None, 'all live words'), (96, 2048, 'exceptional tiles')])
def test_head_block_publication(tmp_path, pipeline, width, limit, scan):
    import ctypes
    from pathlib import Path

    from atlas_mlir_native import vector_quantize
    from penguin_application import Application

    root = Path(__file__).resolve().parents[1]
    source = dynamic_source(shape=(2, 3, width), reduce='head_block', rows=2, rule='nc')
    with codegen_options(replace(current_codegen_options(), native_pipeline=pipeline,
                                 program_size_limit_bytes=limit, io_memory_bytes=1048576)):
        record = prepare_plan(source).record()
        out = tmp_path / 'compiled'
        manifest = vector_quantize.compile_source(None, source, target_source=root, destination=out, limits=None)
        package = vector_quantize.prepare_c_package(source, out, 'quant', target_source=root)
    assert manifest['lowering_pipeline'] == pipeline
    if limit is not None:
        assert (out / 'program.bin').stat().st_size <= limit
    assert package.description['quantizer_engine'] == record['engine'] == 'vector'
    assert package.description['scalar_correction'] == record['exceptional_correction']
    assert scan in record['exceptional_correction']

    for name, data in package.files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    combined = tmp_path / 'combined'
    combined.mkdir()
    (combined / 'probe_combined.c').write_text('#include "quant.c"\n#include "runtime/atlas_host.c"\n')
    (combined / 'probe_combined.h').write_text("""
#include "quant.h"
typedef struct {
  quant_context region;
  quant_source_context source;
  uint8_t workspace[QUANT_WORKSPACE_BYTES];
} probe_context;
static int probe_bind(probe_context *ctx, atlas_host *host, atlas_tile_memory_io io, size_t polls) {
  return quant_bind(&ctx->region, host, io, ctx->workspace, sizeof(ctx->workspace), polls) ||
         quant_source_bind(&ctx->source, &ctx->region, NULL, 0);
}
static int probe_run(probe_context *ctx, const void *const *inputs, void *const *outputs) {
  return quant_source_dispatch(&ctx->source, inputs, outputs);
}
""")
    raw = b''.join(word.to_bytes(2, 'little') * width for word in [0x3f80] * 3 + [0x4400] + [0x3f80] * 2)
    codes, exponents = host_reference(source, raw)
    guard = bytes([0xa5]) * 64
    argument = ctypes.create_string_buffer(raw, len(raw))
    outputs = [ctypes.create_string_buffer(b'\xa5' * n, n) for n in (len(codes) + 64, len(exponents) + 64)]
    app = Application(tmp_path, 'probe', tmp_path / 'runtime-run',
                      base=DRAM_BASE - 64, size=record['workspace_bytes'] + 128)
    app.invoke([argument], outputs)
    assert len(app.stats) == 1
    uploaded = b''.join(app.words[i].to_bytes(4, 'little') for i in range(len(app.words)))
    assert uploaded == (out / 'program.bin').read_bytes()
    assert argument.raw == raw
    assert [value.raw for value in outputs] == [codes + guard, exponents + guard]
    assert app.memory == guard + raw + codes + exponents.ljust(record['exponent_bytes'], b'\0') + guard
