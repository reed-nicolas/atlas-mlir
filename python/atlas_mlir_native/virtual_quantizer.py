"""The two live quantization lanes through the ordinary virtual Atlas IR.

`peak_exponent` reduces each BF16 tile to the exponent of its largest finite
magnitude. Vector extrema handle 1,024 lanes at a time, and a tile that holds
an infinity or a NaN takes a counted finite-only scan. `pack_scaled` packs each
tile with the signed exponent read from its second port. Every port owns one
2,048-byte slot. The standard compiler owns resource placement, waits,
scheduling, and contracts.
"""
from itertools import accumulate

from .scalar_ssa import ScalarBuilder

STATE = '!atlas.virtual_state'
BF16 = '!atlas.virtual_bf16'
FP8 = '!atlas.virtual_fp8'
SLOT = '!atlas.virtual_spill'
PORT = 2048        # one device slot per port
CELL = 32          # the DMA unit that carries one i32
ABSENT = -1 << 31  # a tile with no finite nonzero value


def _port(index, address, dtype, layout="row_major"):
    size = {"bf16": dict(bytes=PORT), "fp8_e4m3fn": dict(bytes=PORT // 2), "i32": dict(bytes=CELL, logical_bytes=4)}
    return dict(index=index, address=address, dtype=dtype, layout=layout, **size[dtype])


def _abi(entry, base, inputs, outputs, layout="row_major"):
    from .memory_windows import dma_span_in_window

    if base % PORT or not dma_span_in_window(base, PORT * (len(inputs) + len(outputs))):
        raise ValueError("live quantization requires an aligned DMA window")
    ports = [_port(n, base + PORT * n, dtype, layout) for n, dtype in enumerate(inputs)]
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
        first, last = (end(abi["outputs"], key=lambda port: port["address"]) for end in (min, max))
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


def peaks(entry, base, chains):
    """Store the exponent of the largest finite magnitude of each chain of BF16 tiles, one tile after another.

    `chains` gives the number of tiles in each chain, in port order. A chain keeps its largest magnitude in a
    register and stores the exponent after its last tile. The largest magnitude does not depend on the order of
    the words, so each tile is read as a product or a lane stores it, and the host does not turn it between them.
    """
    abi = _abi(entry, base, ["bf16"] * sum(chains), ["i32"] * len(chains), "bf16_column_halves")
    b = Builder()
    c, add = b.constant, lambda lhs, rhs: b.binary('add', lhs, rhs)
    state = b.op('virtual_start', [], [], [STATE])
    scratch, cell = b.slot('bf16', 512), b.slot('fp8', 256)
    zeros = b.op('virtual_raw_pack_fp8', [b.op('virtual_vpu_splat', [], [], [BF16], 'bits = 0 : i32'), c(127)],
                 [BF16, 'i32'], [FP8])
    state = b.save(state, cell, zeros, FP8)
    ends = dict(zip(accumulate(chains), abi["outputs"], strict=True))
    held = None
    for n, source in enumerate(abi["inputs"]):
        ds, tile = b.op('virtual_dma_load_bf16', [state, c(source["address"]), c(PORT)], [STATE, 'i32', 'i32'],
                        [STATE, BF16])
        extrema = []
        for kind in ('max', 'min'):
            row = b.op('virtual_vpu_reduce', [tile], [BF16], [BF16], f'kind = "row_{kind}"')
            ds = b.save(ds, scratch, b.op('virtual_vpu_reduce', [row], [BF16], [BF16], f'kind = "col_{kind}"'), BF16)
            ds, value = b.load(ds, scratch, 'lhu')
            extrema.append(b.binary('and', value, c(0x7fff)))
        vmax, vmin = extrema
        absmax = b.select(vmin, vmax, b.compare('ult', vmax, vmin))
        finite = b.cmp('ult', absmax, c(0x7f80))
        b.emit(f'cf.cond_br {finite}, ^join{n}({ds}, {absmax} : {STATE}, i32), ^exception{n}({ds} : {STATE})')
        b.emit(f'^exception{n}(%es{n}: {STATE}):')
        es = b.save(f'%es{n}', scratch, tile, BF16)
        b.emit(f'cf.br ^lane{n}({es}, {c(0)}, {c(0)} : {STATE}, i32, i32)')
        b.emit(f'^lane{n}(%ls{n}: {STATE}, %li{n}: i32, %lm{n}: i32):')
        more = b.cmp('ult', f'%li{n}', c(1024))
        b.emit(f'cf.cond_br {more}, ^lane_body{n}(%ls{n} : {STATE}), ^join{n}(%ls{n}, %lm{n} : {STATE}, i32)')
        b.emit(f'^lane_body{n}(%lbs{n}: {STATE}):')
        ls, val = b.load(f'%lbs{n}', scratch, 'lhu', f'%li{n}')
        val = b.binary('and', val, c(0x7fff))
        update = b.binary('and', b.compare('ult', f'%lm{n}', val), b.compare('ult', val, c(0x7f80)))
        b.emit(f'cf.br ^lane{n}({ls}, {add(f"%li{n}", c(1))}, {b.select(val, f"%lm{n}", update)} : {STATE}, i32, i32)')
        b.emit(f'^join{n}(%js{n}: {STATE}, %jm{n}: i32):')
        state = f'%js{n}'
        # Magnitudes order as their exponents do, and a tile with no finite value holds zero.
        held = f'%jm{n}' if held is None else b.select(f'%jm{n}', held, b.compare('ult', held, f'%jm{n}'))
        if n + 1 in ends:
            state = b.op('virtual_slot_store', [state, cell, exponent(b, held), c(0)],
                         [STATE, SLOT, 'i32', 'i32'], [STATE], 'kind = "sw", byte_offset = 0 : i32')
            state, word = b.op('virtual_restore', [state, cell], [STATE, SLOT], [STATE, FP8])
            state = b.op('virtual_dma_store_fp8', [state, word, c(ends[n + 1]["address"]), c(CELL)],
                         [STATE, FP8, 'i32', 'i32'], [STATE])
            held = None
    return b.module(state, abi), abi


def packs(entry, base, inputs, calls):
    """Pack each (tile port, exponent port) pair of `calls`; `inputs` names the type of every port.

    Heads that share a tile have a scale each, so their packs follow the one load of that tile.
    """
    abi = _abi(entry, base, inputs, ["fp8_e4m3fn"] * len(calls))
    b = Builder()
    c = b.constant
    state = b.op('virtual_start', [], [], [STATE])
    cell, scales = b.slot('fp8', 256), {}
    for port in dict.fromkeys(port for _, port in calls):
        state, word = b.op('virtual_dma_load_fp8', [state, c(abi["inputs"][port]["address"]), c(CELL)],
                           [STATE, 'i32', 'i32'], [STATE, FP8])
        state, value = b.load(b.save(state, cell, word, FP8), cell, 'lw')
        value = b.select(c(-127), value, b.compare('slt', value, c(-127)))
        value = b.select(c(127), value, b.compare('slt', c(127), value))
        scales[port] = b.binary('add', value, c(127))
    order = list(dict.fromkeys(source for source, _ in calls))
    loaded = None
    for n, (source, port) in sorted(enumerate(calls), key=lambda row: order.index(row[1][0])):
        # Each raw pack materializes its scratch address in its own block.
        b.emit(f'cf.br ^pack{n}({state} : {STATE})')
        b.emit(f'^pack{n}(%ps{n}: {STATE}):')
        state = f'%ps{n}'
        if source != loaded:
            state, tile = b.op('virtual_dma_load_bf16', [state, c(abi["inputs"][source]["address"]), c(PORT)],
                               [STATE, 'i32', 'i32'], [STATE, BF16])
            loaded = source
        codes = b.op('virtual_raw_pack_fp8', [tile, scales[port]], [BF16, 'i32'], [FP8])
        state = b.op('virtual_dma_store_fp8', [state, codes, c(abi["outputs"][n]["address"]), c(PORT // 2)],
                     [STATE, FP8, 'i32', 'i32'], [STATE])
    return b.module(state, abi), abi
