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
