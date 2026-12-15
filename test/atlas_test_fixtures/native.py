import json
import os
from pathlib import Path
import subprocess

from atlas_mlir_native.native_support import NATIVE_CHECKS, NATIVE_PIPELINES

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get('ATLAS_OOT_BIN_DIR', ROOT / 'build/bin'))


def compile_fixture(source, *, pipeline='mandatory'):
    result = subprocess.run([str(BIN/'atlas-opt'),*NATIVE_PIPELINES[pipeline],'-'],input=source,
                            capture_output=True,text=True,timeout=30)
    if result.returncode:
        raise AssertionError(result.stderr)
    checked = subprocess.run([str(BIN/'atlas-opt'),*NATIVE_CHECKS,'--verify-atlas-timing','-'],input=result.stdout,
                             capture_output=True,text=True,timeout=30)
    if checked.returncode:
        raise AssertionError(checked.stderr)
    emitted = subprocess.run([str(BIN/'atlas-emit'),'--program-json','-'],input=result.stdout,
                             capture_output=True,text=True,timeout=30)
    if emitted.returncode:
        raise AssertionError(emitted.stderr)
    return result.stdout,json.loads(emitted.stdout)
