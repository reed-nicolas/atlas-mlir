"""Lower proved dense byte transfers to Atlas virtual operations."""

from math import gcd


def _ragged_transpose_words(rows, columns=32):
    """Pack the requested output rows from cached, padded 32x32 XLU tiles.

    Each part names a cached tile and an aligned little-endian source word,
    followed by its signed bit shift and destination mask. No padding byte
    contributes to a logical output word, including words crossing rows.
    """
    for destination in range(0, columns * rows, 4):
        parts = {}
        for byte in range(4):
            column, row = divmod(destination + byte, rows)
            tile, lane = divmod(row, 32)
            offset = column * 32 + lane
            key = (tile, offset // 4 * 4, (byte - offset % 4) * 8)
            parts[key] = parts.get(key, 0) | (255 << (byte * 8))
        yield destination, tuple((*key, mask) for key, mask in parts.items())


def _ragged_transpose_tile_words(rows, tile_rows):
    """Splice four columns of one transposed tile into a dense slab."""
    for column in range(4):
        first, end = column * rows, column * rows + tile_rows
        for destination in range(first // 4 * 4, (end + 3) // 4 * 4, 4):
            parts, written = {}, 0
            for byte in range(4):
                row = destination + byte - first
                if not 0 <= row < tile_rows:
                    continue
                offset = column * 32 + row
                key = (offset // 4 * 4, (byte - offset % 4) * 8)
                mask = 255 << (byte * 8)
                parts[key] = parts.get(key, 0) | mask
                written |= mask
            yield destination, tuple((*key, mask) for key, mask in parts.items()), written


def virtual_transfers(segments, *, input_addresses, output_address, output_bytes,
                      io_memory_base, size_limit=None):
    """Build byte transport from typed virtual DMA, slots, XLU and counted CFG.

    The caller supplies checked affine transfer segments and physical buffers.
    Allocation, instruction timing, DMA waits and all six source contracts are
    produced by the common compiler. Scratch locations remain virtual.
    """
    import itertools

    state, tile, spill = "!atlas.virtual_state", "!atlas.virtual_fp8", "!atlas.virtual_spill"
    signed = lambda n: n if n < 2**31 else n - 2**32
    budget = f"atlas.program_size_limit_bytes = {size_limit} : i64, " if size_limit is not None else ""
    lines = ["module {", f" func.func @layout() -> {state} attributes {{{budget}atlas.input_dram_base = {io_memory_base} : i64, atlas.output_dram_base = {output_address} : i64, atlas.output_dram_bytes = {output_bytes} : i64}} {{",
             f'  %s0 = "atlas.virtual_start"() : () -> {state}']
    current = "%s0"
    serial = 0

    def fresh(prefix):
        nonlocal serial
        serial += 1
        return f"%{prefix}{serial}"

    def constant(n):
        v = fresh("c")
        lines.append(f"  {v} = arith.constant {signed(n)} : i32")
        return v

    def add(base, n):
        if not n:
            return base
        rhs, value = constant(n), fresh("p")
        lines.append(f"  {value} = arith.addi {base}, {rhs} : i32")
        return value

    def slot(kind="fp8", words=256):
        value = fresh("slot")
        lines.append(f'  {value} = "atlas.virtual_slot"() {{kind = "{kind}", words = {words} : i32, slot_word = -1 : i32, purpose = "scratch"}} : () -> {spill}')
        return value

    # Slots are declared in the entry block and receive addresses from spilling.
    source_slot, output_slot, transpose_slot = slot(), slot(), slot()
    ragged_rows = max((segment["output_row_bytes"] for segment in segments
                       if segment["mode"] == "ragged_xlu"), default=0)
    slab_words = (8 * ragged_rows + 255) // 256 * 256
    slab_slot = slot("raw", slab_words) if ragged_rows else None

    def load(address, size=32):
        nonlocal current
        n, token, value = constant(size), fresh("s"), fresh("tile")
        lines.append(f'  {token}, {value} = "atlas.virtual_dma_load_fp8"({current}, {address}, {n}) : ({state}, i32, i32) -> ({state}, {tile})')
        current = token
        return value

    def store(value, address, size=32):
        nonlocal current
        n, token = constant(size), fresh("s")
        lines.append(f'  {token} = "atlas.virtual_dma_store_fp8"({current}, {value}, {address}, {n}) : ({state}, {tile}, i32, i32) -> {state}')
        current = token

    def save(value, memory):
        nonlocal current
        token = fresh("s")
        lines.append(f'  {token} = "atlas.virtual_save"({current}, {memory}, {value}) : ({state}, {spill}, {tile}) -> {state}')
        current = token

    def restore(memory):
        nonlocal current
        token, value = fresh("s"), fresh("tile")
        lines.append(f'  {token}, {value} = "atlas.virtual_restore"({current}, {memory}) : ({state}, {spill}) -> ({state}, {tile})')
        current = token
        return value

    def scalar_copy(source_memory, source_offset, target_memory, target_offset, width=1,
                    source_index=None, target_index=None):
        nonlocal current
        token, value = fresh("s"), fresh("byte")
        kind = {1: "lbu", 2: "lhu", 4: "lw"}[width]
        index, index_type = (f", {source_index}", ", i32") if source_index is not None else ("", "")
        lines.append(f'  {token}, {value} = "atlas.virtual_slot_load"({current}, {source_memory}{index}) {{kind = "{kind}", byte_offset = {source_offset} : i32}} : ({state}, {spill}{index_type}) -> ({state}, i32)')
        current = token
        token = fresh("s")
        kind = {1: "sb", 2: "sh", 4: "sw"}[width]
        index, index_type = (f", {target_index}", ", i32") if target_index is not None else ("", "")
        lines.append(f'  {token} = "atlas.virtual_slot_store"({current}, {target_memory}, {value}{index}) {{kind = "{kind}", byte_offset = {target_offset} : i32}} : ({state}, {spill}, i32{index_type}) -> {state}')
        current = token

    def scalar_word(memory, offset, index=None):
        nonlocal current
        token, value = fresh("s"), fresh("word")
        operand, index_type = (f", {index}", ", i32") if index is not None else ("", "")
        lines.append(f'  {token}, {value} = "atlas.virtual_slot_load"({current}, {memory}{operand}) {{kind = "lw", byte_offset = {offset} : i32}} : ({state}, {spill}{index_type}) -> ({state}, i32)')
        current = token
        return value

    def put_word(value, offset, memory=None, index=None):
        nonlocal current
        token = fresh("s")
        memory = output_slot if memory is None else memory
        operand, index_type = (f", {index}", ", i32") if index is not None else ("", "")
        lines.append(f'  {token} = "atlas.virtual_slot_store"({current}, {memory}, {value}{operand}) {{kind = "sw", byte_offset = {offset} : i32}} : ({state}, {spill}, i32{index_type}) -> {state}')
        current = token

    def binary(kind, left, right):
        result = fresh("word")
        lines.append(f"  {result} = arith.{kind} {left}, {right} : i32")
        return result

    def xlu_tile(sp, source_row_bytes, rows=32):
        # Partial source rows never read outside the complete source matrix.
        # The existing strided assembly serves both aligned and ragged paths.
        if rows == 32 and source_row_bytes == 32:
            value = load(sp, 1024)
            save(value, output_slot)
        else:
            rows_per_window = max(1, (1024 - 32) // source_row_bytes + 1)
            for first_row in range(0, rows, rows_per_window):
                count = min(rows_per_window, rows - first_row)
                size = (count - 1) * source_row_bytes + 32
                loaded = load(add(sp, first_row * source_row_bytes), size)
                save(loaded, source_slot)
                if first_row == 0:
                    save(loaded, output_slot)
                    save(loaded, transpose_slot)
                for row in range(first_row, first_row + count):
                    for word in range(8):
                        scalar_copy(source_slot, (row - first_row) * source_row_bytes + word * 4,
                                    transpose_slot, row * 32 + word * 4, 4)
            value = restore(transpose_slot)
        transposed = fresh("tile")
        lines.append(f'  {transposed} = "atlas.virtual_xlu_transpose"({value}) : ({tile}) -> {tile}')
        return transposed

    def ragged_transport(sp, dp, segment):
        rows = segment["output_row_bytes"]

        def tile_transport(source, destination_index, tile_rows):
            value = xlu_tile(source, segment["source_row_bytes"], tile_rows)
            save(value, transpose_slot)

            def pack_rows(source_index, target_index):
                cached_words = {}
                for destination, parts, written in _ragged_transpose_tile_words(rows, tile_rows):
                    packed = None
                    for offset, shift, mask in parts:
                        if offset not in cached_words:
                            cached_words[offset] = scalar_word(transpose_slot, offset, source_index)
                        word = cached_words[offset]
                        if shift:
                            word = binary("shli" if shift > 0 else "shrui", word, constant(abs(shift)))
                        shifted_mask = ((0xffffffff << shift) & 0xffffffff) if shift >= 0 else (0xffffffff >> -shift)
                        if shifted_mask != mask:
                            word = binary("andi", word, constant(mask))
                        packed = word if packed is None else binary("ori", packed, word)
                    # With at least three rows remaining, a full tile's
                    # trailing word cannot reach the next column. Its upper
                    # bytes are supplied by a later tile of the same column.
                    preserve = written != 0xffffffff and (
                        tile_rows != 32 or rows % 32 < 3 or not written & 1)
                    if preserve:
                        previous = scalar_word(slab_slot, destination, target_index)
                        previous = binary("andi", previous, constant(0xffffffff ^ written))
                        packed = binary("ori", previous, packed)
                    put_word(packed, destination, slab_slot, target_index)
            # Four columns occupy R words; their tile rows advance by 32 words
            # in the transposed cache. Tile iterations advance eight slab words.
            repeat(8, constant(0), destination_index, 32, rows, pack_rows)

        full_tiles, tail = divmod(rows, 32)
        if full_tiles:
            repeat(full_tiles, sp, constant(0), 32 * segment["source_row_bytes"], 8,
                   lambda source, destination: tile_transport(source, destination, 32))
        if tail:
            tile_transport(add(sp, full_tiles * 32 * segment["source_row_bytes"]),
                           constant(full_tiles * 8), tail)

        def publish(source_index, destination):
            for word in range(8):
                scalar_copy(slab_slot, word * 4, output_slot, word * 4, 4,
                            source_index=source_index)
            store(restore(output_slot), destination)
        repeat(rows, constant(0), dp, 8, 32, publish)

    def repeat(count, source, destination, source_stride, destination_stride, body):
        nonlocal current
        if count == 1:
            body(source, destination)
            return
        label = fresh("loop")[1:]
        zero = constant(0)
        lines.append(f"  cf.br ^{label}({current}, {zero}, {source}, {destination} : {state}, i32, i32, i32)")
        token, index, sp, dp = fresh("s"), fresh("i"), fresh("p"), fresh("p")
        lines.append(f" ^{label}({token}: {state}, {index}: i32, {sp}: i32, {dp}: i32):")
        limit, more = constant(count), fresh("more")
        lines.append(f"  {more} = arith.cmpi ult, {index}, {limit} : i32")
        lines.append(f"  cf.cond_br {more}, ^{label}_body({token} : {state}), ^{label}_done({token} : {state})")
        before = fresh("s")
        lines.append(f" ^{label}_body({before}: {state}):")
        current = before
        # A constant pointer is retained directly when its stride is zero.
        body(sp if source_stride else source, dp if destination_stride else destination)
        next_index = add(index, 1)
        next_source = add(sp, source_stride)
        next_destination = add(dp, destination_stride)
        lines.append(f"  cf.br ^{label}({current}, {next_index}, {next_source}, {next_destination} : {state}, i32, i32, i32)")
        current = fresh("s")
        lines.append(f" ^{label}_done({current}: {state}):")

    if slab_slot is not None:
        # Indexed writes preserve an initialized footprint under the buffer
        # contract. Establish it once before any counted prefix traversal.
        zero = constant(0)
        def initialize(index, unused):
            for word in range(8):
                put_word(zero, word * 4, slab_slot, index if ragged_rows > 1 else None)
        repeat(ragged_rows, zero, zero, 8, 0, initialize)

    for segment in segments:
        source_base = input_addresses[segment["input"]] + segment["source_offset"]
        destination_base = output_address + segment["output_offset"]
        if segment["mode"] == "scalar":
            # A dense output suffix repeats in a counted loop whenever both
            # pointers advance by DMA beats. Ragged rows may be grouped to
            # reach that alignment without interpreting any stored bits.
            counts = list(segment["counts"])
            ss, ds = segment["source_strides"], segment["output_strides"]
            repeat_count, source_step, output_step = 1, 0, 0
            for dimension, count in enumerate(counts):
                if count == 1:
                    continue
                if ss[dimension] >= 0:
                    group = 32 // gcd(ss[dimension], 32)
                    group = group * (32 // gcd(ds[dimension], 32)) // gcd(group, 32 // gcd(ds[dimension], 32))
                    if count % group == 0:
                        counts[dimension] = group
                        repeat_count = count // group
                        source_step, output_step = ss[dimension] * group, ds[dimension] * group
                break
            mapping = {}
            for coordinate in itertools.product(*(range(n) for n in counts)):
                source = source_base % 32 + sum(i * stride for i, stride in zip(coordinate, ss))
                destination = sum(i * stride for i, stride in zip(coordinate, ds))
                mapping[destination] = source
            # Negative affine maps remain compile-time addresses; the counted
            # address proof intentionally accepts only forward nonwrapping runs.
            source_origin = source_base // 32 * 32
            minimum = min(mapping.values()) // 32 * 32
            source_origin += minimum
            mapping = {destination: source - minimum for destination, source in mapping.items()}

            def scalar_transport(sp, dp):
                for output_start in range(0, len(mapping), 32):
                    members = [(i, mapping[i]) for i in range(output_start, min(output_start + 32, len(mapping)))]
                    windows = sorted({source // 32 * 32 for _, source in members})
                    if all(source == windows[0] + i - output_start for i, source in members):
                        store(load(add(sp, windows[0])), add(dp, output_start))
                        continue
                    for window_index, window in enumerate(windows):
                        value = load(add(sp, window))
                        save(value, source_slot)
                        if window_index == 0:
                            save(value, output_slot)
                        for i, source in members:
                            if source // 32 * 32 == window:
                                scalar_copy(source_slot, source - window, output_slot, i - output_start)
                    store(restore(output_slot), add(dp, output_start))

            repeat(repeat_count, constant(source_origin), constant(destination_base),
                   source_step, output_step, scalar_transport)
            continue

        def transport(sp, dp):
            if segment["mode"] == "dma":
                size = segment["block_bytes"]
                if size <= 4096:
                    for start in range(0, size, 1024):
                        count = min(1024, size-start)
                        store(load(add(sp, start), count), add(dp, start), count)
                else:
                    count, tail = divmod(size, 1024)
                    repeat(count, sp, dp, 1024, 1024,
                           lambda source, target: store(load(source, 1024), target, 1024))
                    if tail:
                        store(load(add(sp, count*1024), tail), add(dp, count*1024), tail)
                return
            if segment["mode"] == "ragged_xlu":
                ragged_transport(sp, dp, segment)
                return
            # Assemble and transpose the existing strided 32x32 raw tile.
            transposed = xlu_tile(sp, segment["source_row_bytes"])
            if segment["output_row_bytes"] == 32:
                store(transposed, dp, 1024)
            else:
                save(transposed, transpose_slot)
                for row in range(32):
                    for word in range(8):
                        scalar_copy(transpose_slot, row * 32 + word * 4, output_slot, word * 4, 4)
                    store(restore(output_slot), add(dp, row * segment["output_row_bytes"]))

        counts = segment["counts"]
        ss, ds = segment["source_strides"], segment["output_strides"]
        def affine_runs(dimension, sp, dp):
            if dimension == len(counts):
                transport(sp, dp)
                return
            if ss[dimension] >= 0 and ds[dimension] >= 0:
                repeat(counts[dimension], sp, dp, ss[dimension], ds[dimension],
                       lambda source, destination: affine_runs(dimension + 1, source, destination))
            else:
                for index in range(counts[dimension]):
                    affine_runs(dimension + 1, add(sp, index * ss[dimension]), add(dp, index * ds[dimension]))
        affine_runs(0, constant(source_base), constant(destination_base))
    lines.extend((f"  return {current} : {state}", " }", "}", ""))
    return "\n".join(lines)
