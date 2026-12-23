"""One image that packs a BF16 image and gathers the windows of a convolution from its codes.

The vector unit packs each tile once. The scalar core then lays the codes out in VMEM with zero padding and copies the
codes of one window after another into a band of 32 rows, which goes out as complete tiles, or stays in VMEM for the
products that follow in the same image. The codes reach no address, no size, and no branch, so one path serves every
input.
"""
from dataclasses import dataclass
from math import prod

import numpy as np

from .virtual_quantizer import BF16, FP8, PORT, SLOT, STATE, Builder

CODES = PORT // 2     # the bytes of one tile of codes
SPACING = 4096        # one LUI states each tile's address, so a product image can share it
SLOT_WINDOW = 245760  # the bytes of VMEM that a straight image has for its slots
LOOP_WINDOW = 1032192  # and those that an image with the mark of a loop has
OFFSETS = 2048        # a scalar access adds up to this many bytes to its register
IMAGE_BYTES = 65536   # half of the instruction memory, so that images of products share its launch


@dataclass(frozen=True)
class Window:
    """The windows of one image in rows, each in channel, height, and width order. Zeros complete the tiles."""
    channels: int
    size: tuple[int, int]
    kernel: tuple[int, int]
    stride: tuple[int, int]
    pad: tuple[int, int]
    dilation: tuple[int, int]

    @property
    def padded(self):
        return tuple(size + 2 * pad for size, pad in zip(self.size, self.pad))

    @property
    def out(self):
        return tuple((size - step * (kernel - 1) - 1) // stride + 1 for size, kernel, stride, step in zip(
            self.padded, self.kernel, self.stride, self.dilation))

    @property
    def depth(self):
        return self.channels * prod(self.kernel)

    @property
    def codes(self):
        return self.channels * prod(self.size)

    @property
    def tiles(self):
        """The tiles that go in, and the rows and columns of tiles that come out."""
        return -(-self.codes // CODES), -(-prod(self.out) // 32), -(-self.depth // 32)

    @property
    def plane(self):
        """The mask of an index into one padded plane, which the compiler takes as the proof of its range."""
        return (1 << (prod(self.padded) - 1).bit_length()) - 1

    @property
    def reach(self):
        """The offset of a window's last code from its first one, inside one plane."""
        return (self.kernel[0] - 1) * self.dilation[0] * self.padded[1] + (self.kernel[1] - 1) * self.dilation[1]

    @property
    def slots(self):
        """The bytes of the codes and of the padded image, in whole tiles."""
        room = self.plane + (self.channels - 1) * prod(self.padded) + self.reach + 1
        return tuple(-(-size // CODES) * CODES for size in (self.codes, room))

    @property
    def words(self):
        """No fewer than the words of the image. A code takes one load and one store, with their addresses."""
        return 6 * self.depth + 560

    @property
    def held(self):
        """The bytes of VMEM that the image takes while it gathers, with one band of tiles."""
        return sum(self.slots) + CODES * (1 + self.tiles[2])

    def fits(self):
        return self.held <= SLOT_WINDOW and self.reach < OFFSETS and 4 * self.words <= IMAGE_BYTES

    def keeps(self):
        """Whether all tiles can stay in VMEM beside the slots that a straight image has for its products."""
        return self.held + CODES * prod(self.tiles[1:]) + SLOT_WINDOW <= LOOP_WINDOW

    def numbers(self):
        """The number of the code at each place of the tiles, from 1 in the order of the image, or 0 for a zero."""
        image = np.pad(np.arange(1, self.codes + 1).reshape(self.channels, *self.size),
                       ((0, 0), *((pad, pad) for pad in self.pad)))
        rows = [image[:, y * self.stride[0]:, x * self.stride[1]:][
                    :, :self.dilation[0] * self.kernel[0]:self.dilation[0],
                    :self.dilation[1] * self.kernel[1]:self.dilation[1]].reshape(-1)
                for y in range(self.out[0]) for x in range(self.out[1])]
        _, height, width = self.tiles
        matrix = np.pad(np.array(rows), ((0, 32 * height - len(rows)), (0, 32 * width - self.depth)))
        return matrix.reshape(height, 32, width, 32).swapaxes(1, 2).reshape(-1, 32, 32)


def window(block, maps):
    """The windows that a body of static moves gathers, or None if this image cannot gather them.

    MAPS are the numbers that Merlin traced through the body. The sizes read from its operations have to give them too.
    """
    from merlin.compiler.interface.moves import copies
    from xdsl.dialects.tensor import InsertSliceOp

    gathers = [op for op in block.ops if copies(op) and op.indexing_maps.data[0] != op.indexing_maps.data[1]]
    if len(gathers) != 1 or len(shape := gathers[0].results[0].type.get_shape()) != 6 or shape[0] != 1:
        return None
    gather, = gathers
    access = gather.indexing_maps.data[0].data.results
    if len(access) != 4:
        return None

    def step(axis, dim):
        return access[axis].eval([int(n == dim) for n in range(6)], ()) - access[axis].eval([0] * 6, ())

    padded, pad = gather.inputs[0].type.get_shape()[2:], (0, 0)
    if isinstance(insert := gather.inputs[0].owner, InsertSliceOp):
        pad = tuple(insert.static_offsets.get_values())[2:]
    size = tuple(whole - 2 * zeros for whole, zeros in zip(padded, pad))
    strides, dilation = ((step(2, a), step(3, b)) for a, b in ((4, 5), (2, 3)))
    if min(*size, *strides, *dilation) < 1:
        return None
    found = Window(shape[1], size, tuple(shape[2:4]), strides, pad, dilation)
    if found.out != tuple(shape[4:]) or not found.fits() or not np.array_equal(found.numbers(), np.array(maps)):
        return None
    return found


class Program(Builder):
    """The builder with its state threaded, slots declared first, and the loops whose path a launch can follow."""

    def __init__(self):
        super().__init__()
        self.state = self.op('virtual_start', [], [], [STATE])

    def add(self, value, number):
        return value if number == 0 else self.binary('add', value, self.constant(number))

    def mask(self, value, bits):
        return self.binary('and', value, self.constant(bits))

    def read(self, slot, kind, index, offset):
        self.state, value = self.op('virtual_slot_load', [self.state, slot, index], [STATE, SLOT, 'i32'], [STATE, 'i32'],
                                    f'kind = "{kind}", byte_offset = {offset} : i32')
        return value

    def write(self, slot, kind, index, offset, value):
        self.state = self.op('virtual_slot_store', [self.state, slot, value, index], [STATE, SLOT, 'i32', 'i32'],
                             [STATE], f'kind = "{kind}", byte_offset = {offset} : i32')

    def _to(self, label, values):
        return f'^{label}({", ".join((self.state, *values))} : {", ".join((STATE, *["i32"] * len(values)))})'

    def repeat(self, count, values, body, *, known=True):
        """Run the body COUNT times on the values that it carries.

        A loop of a known count tests it first, which the compiler takes as the proof of an address or a filled slot.
        Any other count is at least one, and the loop counts it down. Both end on a comparison with a constant.
        """
        self.serial += 1
        name, kinds = f'n{self.serial}', ['i32'] * len(values)

        def block(label, carried):
            names = [f'%{label}_{n}' for n in range(len(carried) + 1)]
            self.emit(f'^{label}({", ".join(f"{n}: {t}" for n, t in zip(names, (STATE, *carried)))}):')
            self.state = names[0]
            return names[1:]

        self.emit(f'cf.br {self._to(f"loop_{name}", [self.constant(0) if known else count, *values])}')
        turn, *carried = block(f'loop_{name}', ['i32', *kinds])
        if known:
            more = self.cmp('ult', turn, self.constant(count))
            self.emit(f'cf.cond_br {more}, {self._to(f"body_{name}", [])}, '
                      f'{self._to(f"done_{name}", carried)}')
            block(f'body_{name}', [])
            carried = body(carried)
            self.emit(f'cf.br {self._to(f"loop_{name}", [self.add(turn, 1), *carried])}')
        else:
            carried = body(carried)
            left = self.add(turn, -1)
            last = self.cmp('ult', left, self.constant(1))
            self.emit(f'cf.cond_br {last}, {self._to(f"done_{name}", carried)}, '
                      f'{self._to(f"loop_{name}", [left, *carried])}')
        return block(f'done_{name}', kinds)

    def least(self, value, most):
        """The smaller of a value and a constant, by a branch, whose two ways a launch can follow."""
        self.serial += 1
        name = f'least_{self.serial}'
        less = self.cmp('ult', value, self.constant(most))
        self.emit(f'cf.cond_br {less}, {self._to(name, [value])}, {self._to(name, [self.constant(most)])}')
        self.emit(f'^{name}(%{name}_0: {STATE}, %{name}_1: i32):')
        self.state = f'%{name}_0'
        return f'%{name}_1'


    def choose(self, value, count, body):
        """Run the body of the one number below COUNT that the value is."""
        self.serial += 1
        name = f'c{self.serial}'
        for n in range(count):
            other = f'%{name}_other{n}'
            if n < count - 1:
                mine = self.cmp('ult', value, self.constant(n + 1))
                self.emit(f'cf.cond_br {mine}, {self._to(f"{name}_case{n}", [])}, {self._to(f"{name}_next{n}", [])}')
                self.emit(f'^{name}_case{n}(%{name}_case{n}: {STATE}):')
                self.state = f'%{name}_case{n}'
            body(n)
            self.emit(f'cf.br {self._to(f"{name}_end", [])}')
            if n < count - 1:
                self.emit(f'^{name}_next{n}({other}: {STATE}):')
                self.state = other
        self.emit(f'^{name}_end(%{name}_end: {STATE}):')
        self.state = f'%{name}_end'

    def follow(self, text, ports, kept):
        """Add the straight program of products. Its last inputs are the kept tiles, which it reads from their slots."""
        from merlin.compiler.frontend import ir

        *ops, end = ir.entry_function(ir.parse(text)).body.block.ops
        names, first = {}, len(ports) - len(kept)
        for op in ops:
            dialect, kind = ir.op_name(op).split('.')
            operands, types = [names[v] for v in op.operands], [str(v.type) for v in op.operands]
            attrs = {key: value for key, value in (op.properties | op.attributes).items() if key != 'op_name__'}
            if dialect != 'atlas':
                raise ValueError(f'a product after a gather holds {dialect}.{kind}')
            if kind == 'virtual_start':
                names[op.results[0]] = self.state
                continue
            if kind.startswith('virtual_input_'):
                index = attrs['index'].value.data
                if index >= first:
                    kind, attrs = 'virtual_restore', {}
                    operands.append(kept[index - first])
                    types.append(SLOT)
            made = self.op(kind, operands, types, [str(v.type) for v in op.results],
                           ', '.join(f'{key} = {value}' for key, value in attrs.items()))
            names.update(zip(op.results, [made] if len(op.results) == 1 else made))
        self.state = names[end.operands[0]]

    def joined(self, base, abi):
        """The module of an image that keeps its tiles. The mark of a loop gives it the VMEM of one."""
        self.emit(f'return {self.state} : {STATE}')
        return ('module {\n  func.func @gather() -> ' + STATE + f' attributes {{atlas.product_loop, '
                f'atlas.input_dram_base = {base} : i64, '
                f'atlas.output_dram_base = {abi["outputs"][0]["address"]} : i64}} {{\n' + '\n'.join(self.lines)
                + '\n  }\n}\n')


def program(entry, base, window, scale, product=None):
    """The virtual program and its ports. The host writes the image as whole tiles in its own order.

    PRODUCT is the straight program and the ports of the products that read the tiles as their last inputs. The tiles
    then stay in VMEM, and one image holds both. The ports of the products come first, since a BF16 row waits for its use
    in the VMEM of its port's number, and few numbers have one.
    """
    (count, rows, columns), (stride, _), (_, width) = window.tiles, window.stride, window.padded
    first = base + PORT * (len(product[1]["inputs"]) - rows * columns) if product else base
    plane, out = prod(window.padded), base + -(-count * PORT // SPACING) * SPACING
    b = Program()
    c = b.constant
    stage, codes, image = (b.slot(kind, size // 4) for kind, size in zip(('fp8', 'raw', 'raw'), (CODES, *window.slots)))
    band = [b.slot('fp8', CODES // 4) for _ in range(columns)]
    kept = [b.slot('fp8', CODES // 4) for _ in range(rows * columns)] if product else []

    def clear(slot, size):
        def line(index):
            zero = c(0)
            for word in range(16):
                b.write(slot, 'sw', index[0], 4 * word, zero)
            return [b.add(index[0], 16)]
        b.repeat(size // 64, [c(0)], line)

    def pack(places):
        address, place = places
        b.state, tile = b.op('virtual_dma_load_bf16', [b.state, address, c(PORT)], [STATE, 'i32', 'i32'], [STATE, BF16])
        b.state = b.save(b.state, stage, b.op('virtual_raw_pack_fp8', [tile, c(scale)], [BF16, 'i32'], [FP8]), FP8)

        def copy(index):
            source = b.mask(index[0], 240)
            target = b.binary('add', place, source)
            for word in range(16):
                b.write(codes, 'sw', target, 4 * word, b.read(stage, 'lw', source, 4 * word))
            return [b.add(index[0], 16)]
        b.repeat(c(16), [c(0)], copy, known=False)
        return [b.add(address, PORT), b.add(place, CODES // 4)]

    # A slot counts as written only by a counted fill, so the codes are cleared before their copies.
    clear(codes, window.slots[0])
    b.repeat(count, [c(first), c(0)], pack)
    clear(image, window.slots[1])
    run = max(n for n in range(1, 9) if window.size[1] % n == 0)

    def pixels(places):
        for n in range(run):
            b.write(image, 'sb', places[1], n, b.read(codes, 'lbu', places[0], n))
        return [b.add(place, run) for place in places]

    def line(places):
        b.repeat(window.size[1] // run, places, pixels)
        return [b.add(places[0], window.size[1]), b.add(places[1], width)]

    def channel(places):
        b.repeat(window.size[0], places, line)
        return [b.add(places[0], prod(window.size)), b.add(places[1], plane)]
    b.repeat(window.channels, [c(0), c(window.pad[0] * width + window.pad[1])], channel)

    def position(places):
        """Copy one window to its row of the band, and step to the next one, at the end of a line to the next line."""
        source, row, across = places
        first, target = b.mask(source, window.plane), b.mask(row, CODES - 32)
        for channel in range(window.channels):
            corner = b.add(first, channel * plane)
            for y in range(window.kernel[0]):
                for x in range(window.kernel[1]):
                    lane = (channel * window.kernel[0] + y) * window.kernel[1] + x
                    offset = y * window.dilation[0] * width + x * window.dilation[1]
                    b.write(band[lane // 32], 'sb', target, lane % 32, b.read(image, 'lbu', corner, offset))
        across = b.add(across, 1)
        wrap = b.compare('eq', across, c(window.out[1]))
        down = b.binary('and', b.binary('sub', c(0), wrap), c(stride * width - window.out[1] * window.stride[1]))
        return [b.binary('add', b.add(source, window.stride[1]), down), b.add(row, 32),
                b.binary('and', across, b.binary('sub', wrap, c(1)))]

    def blank(slots):
        """Fill slots with zeros in one register."""
        if slots:
            zero = b.op('virtual_raw_pack_fp8', [b.op('virtual_vpu_splat', [], [], [BF16], 'bits = 0 : i32'), c(127)],
                        [BF16, 'i32'], [FP8])
            for slot in slots:
                b.state = b.save(b.state, slot, zero, FP8)

    def keep(row):
        for source, target in zip(band, kept[columns * row:]):
            b.state = b.op('virtual_slot_copy', [b.state, source, target], [STATE, SLOT, SLOT], [STATE])

    def store(address, tile):
        b.state = b.op('virtual_dma_store_fp8', [b.state, tile, address, c(CODES)], [STATE, FP8, 'i32', 'i32'], [STATE])

    def gather(places):
        place, source, across, left = places
        blank(band)
        source, _, across = b.repeat(b.least(left, 32), [source, c(0), across], position, known=False)
        if kept:
            b.choose(place, rows, keep)
            return [b.add(place, 1), source, across, b.add(left, -32)]
        for n, slot in enumerate(band):
            b.state, tile = b.op('virtual_restore', [b.state, slot], [STATE, SLOT], [STATE, FP8])
            store(b.add(place, SPACING * n), tile)
        return [b.add(place, SPACING * columns), source, across, b.add(left, -32)]
    blank(kept)  # A slot that one of several branches writes counts as written only if it was before them.
    b.repeat(rows, [c(0 if kept else out), c(0), c(0), c(prod(window.out))], gather)

    def port(index, address, dtype, size):
        return dict(index=index, address=address, dtype=dtype, layout="row_major", bytes=size)
    if product:
        text, ports = product
        b.follow(text, ports["inputs"], kept)
        others = ports["inputs"][:-len(kept)]
        abi = {"schema": "atlas.oot.tile-abi.v1", "entry": entry,
               "inputs": [port(n, first + PORT * n, "bf16", PORT) for n in range(count)]
               + [dict(row, index=n) for n, row in enumerate(others, count)],
               "outputs": [dict(row, address=first + PORT * (count + n)) for n, row in enumerate(ports["outputs"])],
               "loop": {"input_base": first, "input_bytes": PORT * count}}
        return b.joined(base, abi), abi
    abi = {"schema": "atlas.oot.tile-abi.v1", "entry": entry,
           "inputs": [port(n, base + PORT * n, "bf16", PORT) for n in range(count)],
           "outputs": [port(n, out + SPACING * n, "fp8_e4m3fn", CODES) for n in range(rows * columns)],
           "loop": {"input_base": base, "input_bytes": PORT * count,
                    "output_base": out, "output_bytes": SPACING * rows * columns}}
    return b.module(b.state, abi), abi


def numbered(window, scale):
    """Runs that show where every code goes. Each gives the BF16 input tiles and the tiles of codes that they become.

    A code is one digit of its place in the image, counted from 1, and no digit is the zero of the padding. A lane
    beside the image holds a code too, which no tile may read. PACK takes the exponent byte 255 as 254.
    """
    scale = min(scale, 254)
    codes = np.array([code for code in range(256) if 8 <= code & 127 < 127
                      and 0 < (code >> 3 & 15) - 7 + scale < 255], np.int64)
    values = (codes >> 7 << 15 | (codes >> 3 & 15) - 7 + scale << 7 | (codes & 7) << 4).astype(np.uint16)
    places, numbers, power = np.arange(1, window.codes + 1), window.numbers(), 1
    while power <= window.codes:
        lanes = np.full(window.tiles[0] * CODES, values[0], np.uint16)
        lanes[:window.codes] = values[places // power % len(codes)]
        expected = np.where(numbers > 0, codes[numbers // power % len(codes)], 0).astype(np.uint8)
        yield ([tile.tobytes() for tile in lanes.reshape(-1, CODES)], [tile.tobytes() for tile in expected])
        power *= len(codes)
