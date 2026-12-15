"""Counted full-tile quantization through the ordinary virtual Atlas IR.

A launch owns complete reduction groups. Vector extrema and PACK handle 1,024
lanes at a time; exceptional tiles use an indexed, counted finite-only scan.
The standard compiler owns resource placement, waits, scheduling and contracts.
"""
from math import gcd

from .scalar_ssa import ScalarBuilder
from .families import QUANTIZE_ROW
from .vpu_image import LOW, TileReduction, _pointwise, handoff_masks

STATE = '!atlas.virtual_state'
BF16 = '!atlas.virtual_bf16'
FP8 = '!atlas.virtual_fp8'
SLOT = '!atlas.virtual_spill'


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

    def load(self, state, slot, index=None):
        operands, types = [state, slot], [STATE, SLOT]
        if index is not None:
            operands.append(index)
            types.append('i32')
        return self.op('virtual_slot_load', operands, types, [STATE, 'i32'],
                       'kind = "lhu", byte_offset = 0 : i32')

    def scan(self, label, state, slot, tile, count, maximum, limit=None, pairs=False, offset=None):
        state = self.save(state, slot, tile, BF16)
        mask = self.constant(0x7fff) if offset is not None else None

        def merge(maximum, value):
            value = self.binary("and", value, mask or self.constant(0x7fff))
            update = self.binary("and", self.compare("ult", maximum, value),
                                 self.compare("ult", value, limit or self.constant(0x7f80)))
            return self.select(value, maximum, update)

        step = 2 if offset is not None else 1

        def lane(state, index, maximum):
            if not pairs:
                state, value = self.load(state, slot, index)
                return state, [merge(maximum, value)]
            if offset is not None:
                delta = self.binary("shl", index, self.constant(1))
                index = self.binary("add", offset, delta)
            for i in range(step):
                word = index
                if offset is not None:
                    word = self.binary("and", self.binary("add", index, self.constant(i)), self.constant(511))
                state, pair = self.op('virtual_slot_load', [state, slot, word], [STATE, SLOT, 'i32'],
                                      [STATE, 'i32'], 'kind = "lw", byte_offset = 0 : i32')
                maximum = merge(maximum, pair)
                maximum = merge(maximum, self.binary('shr', pair, self.constant(16)))
            return state, [maximum]

        trips = count // (2 * step) if pairs else count
        if offset is not None and trips == 1:
            state, (maximum,) = lane(state, self.constant(0), maximum)
        else:
            state, (maximum,) = self.loop(label, state, trips, [(maximum, "i32")], lane)
        return state, maximum

    def extrema_masks(self, state, scratch):
        masks = []
        dropped = self.splat(LOW)
        for low, high, *_ in handoff_masks():
            state = self.save(state, scratch, dropped, BF16)
            state = self.op("virtual_slot_store", [state, scratch, self.constant(low | (high << 16))],
                            [STATE, SLOT, "i32"], [STATE], 'kind = "sw", byte_offset = 0 : i32')
            state, mask = self.op("virtual_restore", [state, scratch], [STATE, SLOT], [STATE, BF16])
            masks.append(mask)
        return state, masks

    def loop(self, label, state, count, carry, body):
        if not count:
            return state, [value for value, _ in carry]
        index, entry, body_state, done = (f"%{label}_{name}" for name in ("i", "entry", "body", "done"))
        args = [f"%{label}_{i}" for i in range(len(carry))]
        types = [kind for _, kind in carry]

        def backedge(state, iv, values):
            operands = ", ".join([state, iv, *values])
            signature = ", ".join([STATE, "i32", *types])
            self.emit(f"cf.br ^{label}({operands} : {signature})")

        backedge(state, self.constant(0), [value for value, _ in carry])
        signature = ", ".join([f"{entry}: {STATE}", f"{index}: i32",
                               *(f"{arg}: {kind}" for arg, kind in zip(args, types, strict=True))])
        self.emit(f"^{label}({signature}):")
        more = self.cmp("ult", index, self.constant(count))
        self.emit(f"cf.cond_br {more}, ^{label}_body({entry} : {STATE}), ^{label}_done({entry} : {STATE})")
        self.emit(f"^{label}_body({body_state}: {STATE}):")
        state, values = body(body_state, index, *args)
        backedge(state, self.binary("add", index, self.constant(1)), values)
        self.emit(f"^{label}_done({done}: {STATE}):")
        return done, args

    def load_bf16(self, state, address, lanes):
        return self.op("virtual_dma_load_bf16", [state, address, self.constant(2 * lanes)],
                       [STATE, "i32", "i32"], [STATE, BF16])

    def pack(self, state, tile, dst, lanes, scale):
        codes = self.op("virtual_raw_pack_fp8", [tile, scale], [BF16, "i32"], [FP8])
        return self.op("virtual_dma_store_fp8", [state, codes, dst, self.constant(lanes)],
                       [STATE, FP8, "i32", "i32"], [STATE])

    def splat(self, bits):
        return self.op("virtual_vpu_splat", [], [], [BF16], f"bits = {bits} : i32")

    def combine(self, kind, lhs, rhs):
        return self.value(_pointwise(kind, (lhs, rhs)), BF16)

    def clear_exponents(self, state, slot, zero):
        codes = self.op("virtual_raw_pack_fp8", [zero, self.constant(127)], [BF16, "i32"], [FP8])
        return self.save(state, slot, codes, FP8)


def exponent(b, maximum, rule):
    """Select the authored signed exponent, preserving finite subnormals."""
    zero = b.constant(0)
    encoded = b.binary('shr', maximum, b.constant(7))
    normal = b.binary('sub', encoded, b.constant(135))
    highest, residual = zero, maximum
    for bits in (4, 2, 1):
        high = b.compare('uge', residual, b.constant(1 << bits))
        residual = b.select(b.binary('shr', residual, b.constant(bits)), residual, high)
        highest = b.binary('add', highest, b.select(b.constant(bits), zero, high))
    selected = b.select(normal, b.binary('sub', highest, b.constant(141)), b.compare('ne', encoded, zero))
    nonzero = b.compare('ne', maximum, zero)
    selected = b.select(selected, zero, nonzero)
    if rule == 'nc':
        normal_bump = b.compare('uge', b.binary('and', maximum, b.constant(127)), b.constant(97))
        # The finite subnormal branch uses only highest bits 0..6; mask the
        # speculative normal-path value too so every SSA shift is proven.
        power = b.binary('shl', b.constant(1), b.binary('and', highest, b.constant(7)))
        threshold = b.binary('sub', b.binary('shl', power, b.constant(3)), power)
        subnormal_bump = b.compare('ult', threshold, b.binary('shl', maximum, b.constant(2)))
        bump = b.select(normal_bump, subnormal_bump, b.compare('ne', encoded, zero))
        selected = b.binary('add', selected, b.binary('and', bump, nonzero))
    return selected, clamp_exponent(b, selected)


def clamp_exponent(b, selected):
    clamped = b.select(b.constant(-127), selected, b.compare('slt', selected, b.constant(-127)))
    clamped = b.select(b.constant(127), clamped, b.compare('slt', b.constant(127), clamped))
    return clamped


def finite_max(b, reduction, masks, scratch, label, state, tile, lanes, maximum, *, pairs=False):
    state, absolute = reduction.handoff(state, scratch, reduction.tile(tile), masks)
    limit = b.constant(0x7f80)
    exceptional = b.cmp('uge', absolute, limit)
    b.emit(f'cf.cond_br {exceptional}, ^{label}exception({state} : {STATE}), ^{label}fast({state} : {STATE})')
    b.emit(f'^{label}fast(%{label}fast_state: {STATE}):')
    absolute = b.select(absolute, maximum, b.compare('ult', maximum, absolute))
    b.emit(f'cf.br ^{label}join(%{label}fast_state, {absolute} : {STATE}, i32)')
    b.emit(f'^{label}exception(%{label}es: {STATE}):')
    state, finite = b.scan(label + 'lane', f'%{label}es', scratch, tile, lanes, maximum, limit, pairs=pairs)
    b.emit(f'cf.br ^{label}join({state}, {finite} : {STATE}, i32)')
    b.emit(f'^{label}join(%{label}js: {STATE}, %{label}jm: i32):')
    return f'%{label}js', f'%{label}jm'


def split_heads(p):
    b = Builder()
    state = b.op('virtual_start', [], [], [STATE])
    # Local constants keep outer-loop invariants out of the counted lane
    # loop's live set; hoisting them caused scalar spills above the 1M cap.
    c, add = b.constant, lambda lhs, rhs: b.binary('add', lhs, rhs)
    full, tail = divmod(p.head_elements, p.group_elements)
    if p.count // p.row_elements > 256:
        raise ValueError('ordinary virtual quantizer exponent body exceeds one slot')
    scratch, exponent_slot = b.slot('bf16', 512), b.slot('fp8', 256)
    zero = b.splat(0)
    state = b.clear_exponents(state, exponent_slot, zero)
    if p.head_elements % 32 == 0:
        state, masks = b.extrema_masks(state, scratch)
        reduction = TileReduction(b, QUANTIZE_ROW)

    def reduce_group(state, src, size, label, seed):
        lanes = size if size <= 1024 else gcd(1024, size)

        if size == lanes:
            state, tile = b.load_bf16(state, src, lanes)
            state, maximum = finite_max(b, reduction, masks, scratch, label, state, tile, lanes, seed, pairs=True)
            return state, maximum

        def reduce_tile(state, index, pointer, maximum):
            state, tile = b.load_bf16(state, pointer, lanes)
            state, maximum = finite_max(b, reduction, masks, scratch, label, state, tile, lanes,
                                        maximum, pairs=True)
            return state, [add(pointer, c(lanes * 2)), maximum]

        state, (_, maximum) = b.loop(label + 'amax', state, size // lanes,
                                     [(src, 'i32'), (seed, 'i32')], reduce_tile)
        return state, maximum

    def store_exponent(state, exp, absolute):
        index = b.binary('and', absolute, c(255))
        return b.op('virtual_slot_store', [state, exponent_slot, exp, index], [STATE, SLOT, 'i32', 'i32'], [STATE],
                    'kind = "sw", byte_offset = 0 : i32')

    def finish(state):
        state, exptile = b.op('virtual_restore', [state, exponent_slot], [STATE, SLOT], [STATE, FP8])
        state = b.op('virtual_dma_store_fp8', [state, exptile, c(p.exponent_address), c(p.exponent_bytes)],
                     [STATE, FP8, 'i32', 'i32'], [STATE])
        b.emit(f'return {state} : {STATE}')
        attrs = (f'atlas.input_dram_base = {p.io_memory_base} : i64, atlas.output_dram_base = {p.code_address} : i64, '
                 f'atlas.output_dram_bytes = {p.workspace_bytes - p.input_bytes} : i64')
        return 'module {\n  func.func @activation_quantizer() -> ' + STATE + ' attributes {' + attrs + '} {\n' + '\n'.join(b.lines) + '\n  }\n}\n'

    if p.head_elements % 32 == 0:
        # Traverse whole rows common to both block lengths with one counted body.
        span = gcd(p.group_elements, tail)
        lanes = span if span <= 1024 else gcd(1024, span)
        rows = span // p.row_elements
        chunks = p.head_elements // span

        def chunk(state, index, src, row, first, used, peak):
            state, maximum = reduce_group(state, src, span, 'part_', peak)
            used = add(used, c(1))
            end = b.binary('or', b.compare('eq', used, c(p.group_elements // span)),
                           b.compare('eq', index, c(chunks - 1)))
            done = b.cmp('ne', end, c(0))
            b.emit(f'cf.cond_br {done}, ^publish({state} : {STATE}), ^resume({state} : {STATE})')
            b.emit(f'^publish(%publish_state: {STATE}):')
            exp, _ = exponent(b, maximum, p.attrs['rule'])
            # Bias the signed exponent (-141 through 120) so zero marks a continuation row.
            state = store_exponent('%publish_state', add(exp, c(256)), first)
            b.emit(f'cf.br ^resume({state} : {STATE})')
            b.emit(f'^resume(%resume_state: {STATE}):')
            row = add(row, c(rows))
            return '%resume_state', [add(src, c(2 * span)), row, b.select(row, first, end),
                                     b.select(c(0), used, end), b.select(c(0), maximum, end)]

        def head(state, index, base, row):
            carry = [(base, 'i32'), (row, 'i32'), (row, 'i32'), (c(0), 'i32'), (c(0), 'i32')]
            state, (_, row, _, _, _) = b.loop('chunk', state, chunks, carry, chunk)
            return state, [add(base, c(2 * p.head_elements)), row]

        state, _ = b.loop('head', state, p.count // p.head_elements,
                          [(c(p.io_memory_base), 'i32'), (c(0), 'i32')], head)

        def encode(state, index, src, dst, row, previous):
            state, marker = b.op('virtual_slot_load', [state, exponent_slot, b.binary('and', row, c(255))],
                                 [STATE, SLOT, 'i32'], [STATE, 'i32'], 'kind = "lw", byte_offset = 0 : i32')
            exp = b.select(b.binary('sub', marker, c(256)), previous, b.compare('ne', marker, c(0)))

            def store(state, i):
                return store_exponent(state, exp, add(row, i)), []

            if rows == 1:
                state = store_exponent(state, exp, row)
            else:
                state, _ = b.loop('broadcast', state, rows, [], store)
            scale = add(clamp_exponent(b, exp), c(127))

            def pack(state, i, src, dst):
                state, tile = b.load_bf16(state, src, lanes)
                state = b.pack(state, tile, dst, lanes, scale)
                return state, [add(src, c(2 * lanes)), add(dst, c(lanes))]

            if lanes == span:
                state, _ = pack(state, None, src, dst)
            else:
                state, _ = b.loop('pack', state, span // lanes, [(src, 'i32'), (dst, 'i32')], pack)
            return state, [add(src, c(2 * span)), add(dst, c(span)), add(row, c(rows)), exp]

        state, _ = b.loop('encode', state, p.count // span,
                          [(c(p.io_memory_base), 'i32'), (c(p.code_address), 'i32'), (c(0), 'i32'), (c(0), 'i32')], encode)
        return finish(state)

    alignment = gcd(32, p.head_elements)

    def window_max(state, start, size, label):
        # Load aligned windows but inspect only the words belonging to this block.
        def window(state, pos, count, maximum, name):
            # The largest possible prefix is 32 minus the head alignment.
            lanes = min(p.count, (count + 63 - alignment) // 32 * 32)
            index = b.binary('shr', pos, c(5))
            last = c((p.count - lanes) // 32)
            index = b.select(index, last, b.compare('ule', index, last))
            src = add(c(p.io_memory_base), b.binary('shl', index, c(6)))
            state, tile = b.load_bf16(state, src, lanes)
            offset = b.binary('sub', b.binary('shr', pos, c(1)), b.binary('shl', index, c(4)))
            state, maximum = b.scan(name, state, scratch, tile, count, maximum, c(0x7f80), pairs=True, offset=offset)
            return state, maximum, tile if lanes == 32 else None

        def chunk(state, index, pos, maximum):
            state, maximum, _ = window(state, pos, 992, maximum, label + 'chunk_lane')
            return state, [add(pos, c(992)), maximum]

        chunks, rest = divmod(size, 992)
        state, (_, maximum) = b.loop(label + 'chunk', state, chunks, [(start, 'i32'), (c(0), 'i32')], chunk)
        cached = None
        if rest:
            state, maximum, cached = window(state, add(start, c(chunks * 992)), rest, maximum, label + 'rest_lane')
        return state, maximum, cached if not chunks else None

    def window_pack(state, start, size, label, scale, cached):
        first = b.binary('shr', start, c(5))
        last = b.binary('shr', add(start, c(size - 1)), c(5))
        prefix = b.binary('shr', b.binary('and', start, c(31)), c(2))

        def encode(state, index, merge):
            src = add(c(p.io_memory_base), b.binary('shl', index, c(6)))
            dst = add(c(p.code_address), b.binary('shl', index, c(5)))
            if merge and cached is not None:
                tile = cached
            else:
                state, tile = b.load_bf16(state, src, 32)
            codes = b.op('virtual_raw_pack_fp8', [tile, scale], [BF16, 'i32'], [FP8])
            if merge:
                state = b.save(state, packed, codes, FP8)

                def read(state, slot, offset):
                    return b.op('virtual_slot_load', [state, slot], [STATE, SLOT], [STATE, 'i32'],
                                f'kind = "lw", byte_offset = {offset} : i32')

                for offset in range(0, 32 - alignment, 4):
                    state, old = read(state, previous, offset)
                    state, new = read(state, packed, offset)
                    value = b.select(old, new, b.compare('ult', c(offset // 4), prefix))
                    state = b.op('virtual_slot_store', [state, packed, value], [STATE, SLOT, 'i32'],
                                 [STATE], f'kind = "sw", byte_offset = {offset} : i32')
                state, codes = b.op('virtual_restore', [state, packed], [STATE, SLOT], [STATE, FP8])
            state = b.save(state, previous, codes, FP8)
            return b.op('virtual_dma_store_fp8', [state, codes, dst, c(32)], [STATE, FP8, 'i32', 'i32'], [STATE])

        state = encode(state, first, True)

        def rest(state, index):
            pos = add(first, add(index, c(1)))
            active = b.cmp('ule', pos, last)
            b.emit(f'cf.cond_br {active}, ^{label}write({state} : {STATE}), ^{label}next({state} : {STATE})')
            b.emit(f'^{label}write(%{label}ws: {STATE}):')
            limit = c(p.count // 32 - 1)
            pos = b.select(pos, limit, b.compare('ule', pos, limit))
            state = encode(f'%{label}ws', pos, False)
            b.emit(f'cf.br ^{label}next({state} : {STATE})')
            b.emit(f'^{label}next(%{label}ns: {STATE}):')
            return f'%{label}ns', []

        state, _ = b.loop(label + 'rest', state, (size + 31 - alignment) // 32, [], rest)
        return state

    # A finer offset needs at least 16 heads of 17 rows, beyond one exponent slot.
    if p.head_elements % 4:
        raise ValueError('head boundaries must be word aligned')
    previous, packed = b.slot('fp8', 256), b.slot('fp8', 256)
    state, blank = b.op('virtual_restore', [state, exponent_slot], [STATE, SLOT], [STATE, FP8])
    state = b.save(state, previous, blank, FP8)

    def block(state, start, row, size, label):
        state, maximum, cached = window_max(state, start, size, label)
        exp, clamped = exponent(b, maximum, p.attrs['rule'])
        scale = add(clamped, c(127))

        def store(state, index, row):
            state = store_exponent(state, exp, row)
            return state, [add(row, c(1))]

        rows = size // p.row_elements
        if rows <= 8:
            for i in range(rows):
                state = store_exponent(state, exp, add(row, c(i)))
            row = add(row, c(rows))
        else:
            state, (row,) = b.loop(label + 'exponent', state, rows, [(row, 'i32')], store)

        state = window_pack(state, start, size, label, scale, cached)
        return state, [add(start, c(size)), row]

    def complete(state, index, start, row):
        return block(state, start, row, p.group_elements, 'full_')

    def head(state, index, start, row):
        if full == 1:
            state, (_, row) = complete(state, None, start, row)
        else:
            state, (_, row) = b.loop('block', state, full, [(start, 'i32'), (row, 'i32')], complete)
        state, (_, row) = block(state, add(start, c(p.head_elements - tail)), row, tail, 'tail_')
        return state, [add(start, c(p.head_elements)), row]

    state, _ = b.loop('head', state, p.count // p.head_elements, [(c(0), 'i32'), (c(0), 'i32')], head)
    return finish(state)


def program(p, *, group_scan=False):
    if (p.width != 2 or any(n % 32 for n in (p.count, p.group_elements))
            or (p.count % p.group_elements and not p.split_heads)):
        raise ValueError('ordinary virtual quantizer body requires complete aligned BF16 groups')
    if p.split_heads:
        return split_heads(p)
    b = Builder()
    state = b.op('virtual_start', [], [], [STATE])
    # Local constants keep outer-loop invariants out of the counted lane
    # loop's live set; hoisting them caused scalar spills above the 1M cap.
    c, add = b.constant, lambda lhs, rhs: b.binary('add', lhs, rhs)
    groups = p.count // p.group_elements
    # Smaller aligned groups use one prefix tile; non-full tails retain an
    # integral counted tile size, while authored full groups use 1,024 lanes.
    lanes = gcd(1024, p.group_elements)
    scratch, exponent_slot = b.slot('bf16', 512), b.slot('fp8', 256)
    # Hoist the complete one-tile dynamic input above both counted loops. Its
    # SSA value dominates reduction and encoding; the allocator owns retention.
    # Multi-tile groups retain their counted traversal and bounded footprint.
    single_tile = p.group_elements == lanes
    cache_input = p.attrs['mode'] == 'dynamic' and single_tile
    zero = b.splat(0)
    state = b.clear_exponents(state, exponent_slot, zero)
    if p.attrs['mode'] == 'dynamic':
        state, masks = b.extrema_masks(state, scratch)
    b.emit(f'cf.br ^group({state}, {c(0)}, {c(p.io_memory_base)}, {c(p.code_address)} : {STATE}, i32, i32, i32)')
    b.emit(f'^group(%gs: {STATE}, %gi: i32, %gip: i32, %gop: i32):')
    more = b.cmp('ult', '%gi', c(groups))
    b.emit(f'cf.cond_br {more}, ^group_body(%gs : {STATE}), ^finish(%gs : {STATE})')
    b.emit(f'^group_body(%gbs: {STATE}):')
    if p.attrs['mode'] == 'dynamic' and not single_tile and not group_scan:
        reduction = TileReduction(b, QUANTIZE_ROW)

        def reduce_tile(state, index, pointer, maximum):
            state, tile = b.load_bf16(state, pointer, lanes)
            state, maximum = finite_max(b, reduction, masks, scratch, '', state, tile, lanes, maximum)
            return state, [add(pointer, c(lanes * 2)), maximum]

        state, (_, maximum) = b.loop('amax', '%gbs', p.group_elements // lanes,
                                     [('%gip', 'i32'), (c(0), 'i32')], reduce_tile)
        exp, clamped = exponent(b, maximum, p.attrs['rule'])
    elif p.attrs['mode'] == 'dynamic':
        reduction = TileReduction(b, QUANTIZE_ROW)
        if cache_input:
            state, cached_tile = b.load_bf16('%gbs', '%gip', lanes)
            extrema = reduction.tile(cached_tile)
        else:
            def reduce_tile(state, index, pointer, minimum, maximum):
                state, tile = b.load_bf16(state, pointer, lanes)
                return state, [add(pointer, c(lanes * 2)), *reduction.combine((minimum, maximum), tile)]

            state, (_, *extrema) = b.loop('amax', '%gbs', p.group_elements // lanes,
                                          [('%gip', 'i32'), (zero, BF16), (zero, BF16)], reduce_tile)
        state, absolute = reduction.handoff(state, scratch, extrema, masks)
        exceptional = b.cmp('uge', absolute, c(0x7f80))
        b.emit(f'cf.cond_br {exceptional}, ^exception({state} : {STATE}), ^fast({state} : {STATE})')
        b.emit(f'^fast(%fast_state: {STATE}):')
        b.emit(f'cf.br ^scale(%fast_state, {absolute} : {STATE}, i32)')
        b.emit(f'^exception(%es: {STATE}):')
        if cache_input:
            state, finite = b.scan('lane', '%es', scratch, cached_tile, lanes, c(0))
        else:
            def scan_tile(state, index, pointer, maximum):
                state, tile = b.load_bf16(state, pointer, lanes)
                state, maximum = b.scan('lane', state, scratch, tile, lanes, maximum)
                return state, [add(pointer, c(lanes * 2)), maximum]

            state, (_, finite) = b.loop('scan_tile', '%es', p.group_elements // lanes,
                                         [('%gip', 'i32'), (c(0), 'i32')], scan_tile)
        b.emit(f'cf.br ^scale({state}, {finite} : {STATE}, i32)')
        b.emit(f'^scale(%ss: {STATE}, %sm: i32):')
        exp, clamped = exponent(b, '%sm', p.attrs['rule'])
        state = '%ss'
    else:
        exp, clamped, state = c(p.attrs['static_exp']), c(max(-127, min(127, p.attrs['static_exp']))), '%gbs'
    scale = add(clamped, c(127))
    exp_count = 1 if p.attrs['mode'] == 'static' or p.attrs['reduce'] in ('tensor', 'head') else p.group_elements // p.row_elements
    if groups * exp_count > 256:
        raise ValueError('ordinary virtual quantizer exponent body exceeds one slot')
    absolute = '%gi'
    if exp_count != 1:
        b.emit(f'cf.br ^exponent({state}, {c(0)} : {STATE}, i32)')
        b.emit(f'^exponent(%xs: {STATE}, %xi: i32):')
        more = b.cmp('ult', '%xi', c(exp_count))
        b.emit(f'cf.cond_br {more}, ^exponent_body(%xs : {STATE}), ^encode_start(%xs : {STATE})')
        b.emit(f'^exponent_body(%xbs: {STATE}):')
        state, absolute = '%xbs', c(0)
        for bit in range(exp_count.bit_length()):
            if exp_count & (1 << bit):
                term = b.binary('shl', '%gi', c(bit)) if bit else '%gi'
                absolute = add(absolute, term)
        absolute = add(absolute, '%xi')
    index = b.binary('and', absolute, c(255))
    state = b.op('virtual_slot_store', [state, exponent_slot, exp, index], [STATE, SLOT, 'i32', 'i32'], [STATE],
                 'kind = "sw", byte_offset = 0 : i32')
    if exp_count == 1:
        b.emit(f'cf.br ^encode_start({state} : {STATE})')
    else:
        ni = add('%xi', c(1))
        b.emit(f'cf.br ^exponent({state}, {ni} : {STATE}, i32)')
    b.emit(f'^encode_start(%start_encode: {STATE}):')
    if single_tile:
        b.emit(f'cf.br ^encode_body(%start_encode : {STATE})')
    else:
        b.emit(f'cf.br ^encode(%start_encode, {c(0)}, %gip, %gop : {STATE}, i32, i32, i32)')
        b.emit(f'^encode(%cs: {STATE}, %ci: i32, %cip: i32, %cop: i32):')
        more = b.cmp('ult', '%ci', c(p.group_elements // lanes))
        b.emit(f'cf.cond_br {more}, ^encode_body(%cs : {STATE}), ^group_end(%cs : {STATE})')
    b.emit(f'^encode_body(%cbs: {STATE}):')
    if not cache_input:
        state, tile = b.op('virtual_dma_load_bf16', ['%cbs', '%gip' if single_tile else '%cip', c(lanes * 2)],
                           [STATE, 'i32', 'i32'], [STATE, BF16])
    else:
        state, tile = '%cbs', cached_tile
    codes = b.op('virtual_raw_pack_fp8', [tile, scale], [BF16, 'i32'], [FP8])
    state = b.op('virtual_dma_store_fp8', [state, codes, '%gop' if single_tile else '%cop', c(lanes)],
                 [STATE, FP8, 'i32', 'i32'], [STATE])
    if single_tile:
        b.emit(f'cf.br ^group_end({state} : {STATE})')
    else:
        ni, np, no = add('%ci', c(1)), add('%cip', c(lanes * 2)), add('%cop', c(lanes))
        b.emit(f'cf.br ^encode({state}, {ni}, {np}, {no} : {STATE}, i32, i32, i32)')
    b.emit(f'^group_end(%ges: {STATE}):')
    gi, ip, op = add('%gi', c(1)), add('%gip', c(p.group_elements * 2)), add('%gop', c(p.group_elements))
    b.emit(f'cf.br ^group(%ges, {gi}, {ip}, {op} : {STATE}, i32, i32, i32)')
    b.emit(f'^finish(%final: {STATE}):')
    state, exptile = b.op('virtual_restore', ['%final', exponent_slot], [STATE, SLOT], [STATE, FP8])
    state = b.op('virtual_dma_store_fp8', [state, exptile, c(p.exponent_address), c(p.exponent_bytes)],
                 [STATE, FP8, 'i32', 'i32'], [STATE])
    b.emit(f'return {state} : {STATE}')
    attrs = (f'atlas.input_dram_base = {p.io_memory_base} : i64, atlas.output_dram_base = {p.code_address} : i64, '
             f'atlas.output_dram_bytes = {p.workspace_bytes - p.input_bytes} : i64')
    return 'module {\n  func.func @activation_quantizer() -> ' + STATE + ' attributes {' + attrs + '} {\n' + '\n'.join(b.lines) + '\n  }\n}\n'
