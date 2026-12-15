"""Atlas-owned source builders for Merlin integration tests."""

from importlib.util import find_spec
import os
import unittest


def requires_merlin(module):
    enabled = os.environ.get("ATLAS_MERLIN_FRONTEND_SRC") or find_spec(module)
    return unittest.skipUnless(enabled, f"requires {module}")
