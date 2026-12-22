"""The two live quantization lanes through the ordinary virtual Atlas IR.

`peak_exponent` reduces each BF16 tile to the exponent of its largest finite
magnitude. Vector extrema handle 1,024 lanes at a time, and a tile that holds
an infinity or a NaN takes a counted finite-only scan. `pack_scaled` packs each
tile with the signed exponent read from its second port. Every port owns one
2,048-byte slot. The standard compiler owns resource placement, waits,
scheduling, and contracts.
"""
from .scalar_ssa import ScalarBuilder

STATE = '!atlas.virtual_state'
BF16 = '!atlas.virtual_bf16'
FP8 = '!atlas.virtual_fp8'
SLOT = '!atlas.virtual_spill'
PORT = 2048        # one device slot per port
CELL = 32          # the DMA unit that carries one i32
ABSENT = -1 << 31  # a tile with no finite nonzero value


def _port(index, address, dtype):
    size = {"bf16": dict(bytes=PORT), "fp8_e4m3fn": dict(bytes=PORT // 2), "i32": dict(bytes=CELL, logical_bytes=4)}
    return dict(index=index, address=address, dtype=dtype, layout="row_major", **size[dtype])


def _abi(entry, base, inputs, outputs):
    from .memory_windows import dma_span_in_window

    if base % PORT or not dma_span_in_window(base, PORT * (len(inputs) + len(outputs))):
        raise ValueError("live quantization requires an aligned DMA window")
    ports = [_port(n, base + PORT * n, dtype) for n, dtype in enumerate(inputs)]
    results = [_port(n, base + PORT * (len(inputs) + n), dtype) for n, dtype in enumerate(outputs)]
    return {"schema": "atlas.oot.tile-abi.v1", "entry": entry, "inputs": ports, "outputs": results}


class Builder(ScalarBuilder):
    def __init__(self):
        super().__init__([])

    def emit(self, text):
        self.lines.append('    ' + text)

    def op(self, name, operands, types, results, attrs=''):
        names = [f'%quant{self.serial + index}' for index in range(len(results))]
        self.serial += len(results)
        prefix = ', '.join(names) + ' = ' if names else ''
        attributes = ' {' + attrs + '}' if attrs else ''
        result_type = results[0] if len(results) == 1 else '(' + ', '.join(results) + ')'
        self.emit(f'{prefix}"atlas.{name}"({", ".join(operands)}){attributes} : ({", ".join(types)}) -> {result_type}')
        return names[0] if len(names) == 1 else names

    def cmp(self, pred, lhs, rhs):
        return self.value(f'arith.cmpi {pred}, {lhs}, {rhs} : i32', 'i1')

    def slot(self, kind, words):
        return self.op('virtual_slot', [], [], [SLOT],
                       f'kind = "{kind}", words = {words} : i32, slot_word = -1 : i32, purpose = "scratch"')

    def save(self, state, slot, value, dtype):
        return self.op('virtual_save', [state, slot, value], [STATE, SLOT, dtype], [STATE])

    def load(self, state, slot, kind, index=None):
        operands, types = [state, slot], [STATE, SLOT]
        if index is not None:
            operands.append(index)
            types.append('i32')
        return self.op('virtual_slot_load', operands, types, [STATE, 'i32'],
                       f'kind = "{kind}", byte_offset = 0 : i32')

    def module(self, state, abi):
        self.emit(f'return {state} : {STATE}')
        first, last = abi["outputs"][0], abi["outputs"][-1]
        attrs = (f'atlas.input_dram_base = {abi["inputs"][0]["address"]} : i64, '
                 f'atlas.output_dram_base = {first["address"]} : i64, '
                 f'atlas.output_dram_bytes = {last["address"] + last["bytes"] - first["address"]} : i64')
        return ('module {\n  func.func @activation_quantizer() -> ' + STATE + ' attributes {' + attrs + '} {\n'
                + '\n'.join(self.lines) + '\n  }\n}\n')


def exponent(b, maximum):
    """floor(log2) of a finite BF16 magnitude, counting the leading bit of a subnormal."""
    zero = b.constant(0)
    encoded = b.binary('shr', maximum, b.constant(7))
    highest, residual = zero, maximum
    for bits in (4, 2, 1):
        high = b.compare('uge', residual, b.constant(1 << bits))
        residual = b.select(b.binary('shr', residual, b.constant(bits)), residual, high)
        highest = b.binary('add', highest, b.select(b.constant(bits), zero, high))
    selected = b.select(b.binary('sub', encoded, b.constant(127)), b.binary('sub', highest, b.constant(133)),
                        b.compare('ne', encoded, zero))
    return b.select(selected, b.constant(ABSENT), b.compare('ne', maximum, zero))


def peaks(entry, base, count):
    """One counted loop over `count` BF16 tiles, each storing its exponent in the matching result cell."""
    abi = _abi(entry, base, ["bf16"] * count, ["i32"] * count)
    b = Builder()
    c, add = b.constant, lambda lhs, rhs: b.binary('add', lhs, rhs)
    state = b.op('virtual_start', [], [], [STATE])
    scratch, cell = b.slot('bf16', 512), b.slot('fp8', 256)
    zeros = b.op('virtual_raw_pack_fp8', [b.op('virtual_vpu_splat', [], [], [BF16], 'bits = 0 : i32'), c(127)],
                 [BF16, 'i32'], [FP8])
    state = b.save(state, cell, zeros, FP8)
    b.emit(f'cf.br ^tile({state}, {c(0)}, {c(base)}, {c(abi["outputs"][0]["address"])} : {STATE}, i32, i32, i32)')
    b.emit(f'^tile(%ts: {STATE}, %ti: i32, %tip: i32, %top: i32):')
    more = b.cmp('ult', '%ti', c(count))
    b.emit(f'cf.cond_br {more}, ^body(%ts : {STATE}), ^finish(%ts : {STATE})')
    b.emit(f'^body(%bs: {STATE}):')
    ds, tile = b.op('virtual_dma_load_bf16', ['%bs', '%tip', c(PORT)], [STATE, 'i32', 'i32'], [STATE, BF16])
    extrema = []
    for kind in ('max', 'min'):
        row = b.op('virtual_vpu_reduce', [tile], [BF16], [BF16], f'kind = "row_{kind}"')
        ds = b.save(ds, scratch, b.op('virtual_vpu_reduce', [row], [BF16], [BF16], f'kind = "col_{kind}"'), BF16)
        ds, value = b.load(ds, scratch, 'lhu')
        extrema.append(b.binary('and', value, c(0x7fff)))
    vmax, vmin = extrema
    absmax = b.select(vmin, vmax, b.compare('ult', vmax, vmin))
    exceptional = b.cmp('uge', absmax, c(0x7f80))
    b.emit(f'cf.cond_br {exceptional}, ^exception({ds} : {STATE}), ^join({ds}, {absmax} : {STATE}, i32)')
    b.emit(f'^exception(%es: {STATE}):')
    es = b.save('%es', scratch, tile, BF16)
    b.emit(f'cf.br ^lane({es}, {c(0)}, {c(0)} : {STATE}, i32, i32)')
    b.emit(f'^lane(%ls: {STATE}, %li: i32, %lm: i32):')
    more = b.cmp('ult', '%li', c(1024))
    b.emit(f'cf.cond_br {more}, ^lane_body(%ls : {STATE}), ^join(%ls, %lm : {STATE}, i32)')
    b.emit(f'^lane_body(%lbs: {STATE}):')
    ls, val = b.load('%lbs', scratch, 'lhu', '%li')
    val = b.binary('and', val, c(0x7fff))
    update = b.binary('and', b.compare('ult', '%lm', val), b.compare('ult', val, c(0x7f80)))
    b.emit(f'cf.br ^lane({ls}, {add("%li", c(1))}, {b.select(val, "%lm", update)} : {STATE}, i32, i32)')
    b.emit(f'^join(%js: {STATE}, %jm: i32):')
    state = b.op('virtual_slot_store', ['%js', cell, exponent(b, '%jm'), c(0)], [STATE, SLOT, 'i32', 'i32'], [STATE],
                 'kind = "sw", byte_offset = 0 : i32')
    state, word = b.op('virtual_restore', [state, cell], [STATE, SLOT], [STATE, FP8])
    state = b.op('virtual_dma_store_fp8', [state, word, '%top', c(CELL)], [STATE, FP8, 'i32', 'i32'], [STATE])
    b.emit(f'cf.br ^tile({state}, {add("%ti", c(1))}, {add("%tip", c(PORT))}, {add("%top", c(PORT))} : '
           f'{STATE}, i32, i32, i32)')
    b.emit(f'^finish(%final: {STATE}):')
    return b.module('%final', abi), abi


def packs(entry, base, inputs, calls):
    """Pack each (tile port, exponent port) pair of `calls`; `inputs` names the type of every port."""
    abi = _abi(entry, base, inputs, ["fp8_e4m3fn"] * len(calls))
    b = Builder()
    c = b.constant
    state = b.op('virtual_start', [], [], [STATE])
    cell, scales = b.slot('fp8', 256), {}
    for _, port in calls:
        if port in scales:
            continue
        state, word = b.op('virtual_dma_load_fp8', [state, c(abi["inputs"][port]["address"]), c(CELL)],
                           [STATE, 'i32', 'i32'], [STATE, FP8])
        state, value = b.load(b.save(state, cell, word, FP8), cell, 'lw')
        value = b.select(c(-127), value, b.compare('slt', value, c(-127)))
        value = b.select(c(127), value, b.compare('slt', c(127), value))
        scales[port] = b.binary('add', value, c(127))
    for n, (source, port) in enumerate(calls):
        # Each raw pack materializes its scratch address in its own block.
        b.emit(f'cf.br ^pack{n}({state} : {STATE})')
        b.emit(f'^pack{n}(%ps{n}: {STATE}):')
        state, tile = b.op('virtual_dma_load_bf16', [f'%ps{n}', c(abi["inputs"][source]["address"]), c(PORT)],
                           [STATE, 'i32', 'i32'], [STATE, BF16])
        codes = b.op('virtual_raw_pack_fp8', [tile, scales[port]], [BF16, 'i32'], [FP8])
        state = b.op('virtual_dma_store_fp8', [state, codes, c(abi["outputs"][n]["address"]), c(PORT // 2)],
                     [STATE, FP8, 'i32', 'i32'], [STATE])
    return b.module(state, abi), abi
