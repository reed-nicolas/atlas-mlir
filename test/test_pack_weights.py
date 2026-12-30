"""Lossless suffix selection uses every refill, including outliers in the last one."""
import random

from atlas_mlir_native.pack_weights import PAGE, _match


def slab(prefix, delta):
    data = bytearray(random.Random(99).randbytes(prefix * PAGE))
    tail = bytearray(data[PAGE:3 * PAGE])
    for i in range(delta):
        tail[i] ^= 0x80
    return data + tail


def test_different_offsets_and_a_common_record_budget():
    for prefix in (4, 7):
        blocks = [slab(prefix, n) for n in (1, 0, 65)]
        length, distance, size, patches = _match(blocks)
        assert (length, distance, size) == (2 * PAGE, (prefix - 1) * PAGE, 512)
        assert list(map(len, patches)) == [1, 0, 65]
        for original, patch in zip(blocks, patches, strict=True):
            decoded = original[-length-distance:-distance]
            for pos, byte in patch:
                decoded[pos] = byte
            assert decoded == original[-length:]
            if patch:
                decoded[patch[0][0]] ^= 1
                assert decoded != original[-length:]


def test_same_shape_is_insufficient():
    assert _match([slab(4, 1), slab(4, 513)]) is None
    assert _match([random.Random(42).randbytes(6 * PAGE)]) is None
    assert _match([slab(4, 1)[:-1]]) is None
    assert _match([bytes(PAGE)]) is None


def test_a_long_decode_must_pay_for_itself_with_margin():
    # A similar last page alone cannot pay for reloading the bound throughout a long stream.
    data = bytearray(random.Random(11).randbytes(500 * PAGE))
    data[-PAGE:] = data[:PAGE]
    data[-1] ^= 1
    assert _match([data]) is None
    assert _match([data[:PAGE] + data[-PAGE:]]) is not None
    assert _match([data[:PAGE] * 2]) is not None


def test_restore_and_ordered_transfers_reject_damage():
    from types import SimpleNamespace
    import struct

    import pytest
    from atlas_mlir_native.pack_weights import SCRATCH, VMEM_BUS_BASE, transfers, unpack

    src, dst, total, length, back, size = 16384, 2048, PAGE * 3, PAGE, PAGE * 2, 256
    tail = dst + total - length
    site = (1, dst, total, length, back, size, [src])
    launch = SimpleNamespace(packed=(site,))
    packed = bytearray(b'a' * total)
    packed[-length:-length + size] = struct.pack('<I', tail << 8 | 98) * (size // 4)
    expected = b'a' * (total - length) + b'b' + b'a' * (length - 1)
    assert unpack([launch], src, packed) == expected
    packed[-length + size - 4] ^= 1
    assert unpack([launch], src, packed) != expected
    packed[-length + 3] ^= 1
    with pytest.raises(ValueError, match='leaves the refill'):
        unpack([launch], src, packed)

    rows = [('load', src + i, dst + i, 32) for half in (0, 32) for i in range(half, total, 64)]
    assert list(transfers(rows, [site])) == [
        *(item for item in rows if item[2] < tail + size),
        ('load', VMEM_BUS_BASE + tail, SCRATCH, size),
        ('load', VMEM_BUS_BASE + tail - back, tail, PAGE)]
    with pytest.raises(ValueError, match='unexpected original refill'):
        list(transfers(rows[:-1], [site]))
    with pytest.raises(ValueError, match='missing original refill'):
        list(transfers([], [site]))
