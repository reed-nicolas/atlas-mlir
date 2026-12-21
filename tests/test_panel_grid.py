"""Check the padded row-major panel mapping between logical fixtures and placed ports."""
from types import SimpleNamespace

import numpy as np
import pytest

from atlas_mlir.deploy import Refusal
from atlas_mlir.deploy_placed import _join, _panels


def _record(shape, element="bf16"):
    return SimpleNamespace(dtype=element.upper(), element=element, shape=tuple(shape), nbytes=2 * int(np.prod(shape)))


def test_tails_pad_with_zeros_and_crop_back():
    data = np.arange(5 * 50, dtype=np.uint16).reshape(1, 5, 50)
    tensor, port = _record(data.shape), _record((32, 32))
    ports = (port, port)
    parts = _panels((data.tobytes(),), (tensor,), ports)
    grid = [np.frombuffer(p, dtype=np.uint16).reshape(32, 32).copy() for p in parts]
    assert (grid[0][:5] == data[0, :, :32]).all() and (grid[1][:5, :18] == data[0, :, 32:]).all()
    assert not grid[0][5:].any() and not grid[1][:, 18:].any()
    grid[1][:, 18:] = 7  # padded output tails carry layout values, not results
    assert _join(tuple(g.tobytes() for g in grid), (tensor,), ports) == (data.tobytes(),)


def test_ports_must_cover_the_fixture():
    with pytest.raises(Refusal, match="do not cover"):
        _panels((bytes(500),), (_record((1, 5, 50)),), (_record((32, 32)),) * 3)
