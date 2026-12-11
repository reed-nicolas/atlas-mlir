"""Geometry for exact dense byte-axis swaps."""

from math import prod


def _strides(shape):
    return tuple(prod(shape[i + 1:]) for i in range(len(shape)))


def _permutation_strides(input_shape, output_shape, axes):
    rank = len(input_shape)
    if (not rank or any(type(axis) is not int for axis in axes) or sorted(axes) != list(range(rank))
            or any(type(n) is not int or n <= 0 for n in input_shape)):
        raise ValueError("device transpose needs static positive extents and a complete dimension permutation")
    if (any(type(n) is not int for n in output_shape)
            or tuple(input_shape[axis] for axis in axes) != output_shape):
        raise ValueError("device transpose needs a complete dimension permutation matching the result shape")
    input_strides = _strides(input_shape)
    return tuple(input_strides[axis] for axis in axes)


def _xlu_segment(matrices, rows, columns):
    """Tile a dense last-axis byte swap whose two matrix extents align."""
    return dict(input=0, mode="xlu", counts=[matrices, rows // 32, columns // 32],
                source_strides=[rows * columns, 32, rows * 32],
                output_strides=[rows * columns, columns * 32, 32],
                source_offset=0, output_offset=0, block_bytes=1024,
                source_row_bytes=rows, output_row_bytes=columns)


def byte_swap_segment(input_shape, output_shape, axes):
    """Prove a transpose of the last two non-singleton byte axes."""
    strides = _permutation_strides(input_shape, output_shape, axes)
    strides = tuple(stride for extent, stride in zip(output_shape, strides, strict=True) if extent != 1)
    shape = tuple(extent for extent in output_shape if extent != 1)
    if len(shape) < 2 or shape[-2] % 32:
        raise ValueError("device byte transpose needs a beat-aligned source row width")
    rows, columns = shape[-2:]
    source = _strides((*shape[:-2], columns, rows))
    if strides != (*source[:-2], source[-1], source[-2]):
        raise ValueError("device byte transpose needs an unchanged dense prefix and exactly one inner swap")
    # Every prefix matrix owns the same disjoint dense span in both buffers.
    matrices = prod(shape[:-2])
    if columns % 32 == 0:
        return _xlu_segment(matrices, rows, columns)

    # Each group of 32 output rows is a contiguous, beat-aligned slab.
    # The emitter packs four rows at a time using signed 12-bit byte offsets.
    last_word = (3 * columns + min(columns, 32) - 1) // 4 * 4
    if last_word > 2047:
        raise ValueError("ragged byte transpose exceeds the indexed slot offset")
    matrix_bytes = rows * columns
    return dict(input=0, mode="ragged_xlu", counts=[matrices, rows // 32],
                source_strides=[matrix_bytes, 32], output_strides=[matrix_bytes, columns * 32],
                source_offset=0, output_offset=0, block_bytes=columns * 32,
                source_row_bytes=rows, output_row_bytes=columns)
