"""Run a legacy CTest suite only with the selected Merlin package."""

from importlib.util import find_spec
import os
from pathlib import Path
import runpy
import sys

expected = Path(os.environ["ATLAS_MERLIN_FRONTEND_SRC"]).resolve() / "merlin" / "__init__.py"
spec = find_spec("merlin")
origin = spec.origin if spec else None
if not origin or Path(origin).resolve() != expected:
    sys.exit(f"Expected Merlin in {expected}, found {origin}")
runpy.run_module(sys.argv.pop(1), run_name="__main__", alter_sys=True)
