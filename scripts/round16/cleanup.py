"""Remove only round-16 scratch after sealing its measurement receipts."""
import errno
import os
from pathlib import Path
import re
import stat
import sys

DENIED = re.compile(r'hammer|vlsi|tstech16c|tstech16i', re.I)
ROOT = Path(__file__).absolute().parents[2]
MODEL_TARGETS = (
    'tmp/round16/before', 'tmp/round16/saved', 'tmp/round16/design.md',
    'tmp/round16/work-before-tinyllama', 'tmp/round16/work-before-smolvla-prefix',
    'tmp/round16/work-before-smolvla-denoise', 'tmp/round16/work-before-dit-step',
    'scripts/round16/__pycache__',
)
KIT_TARGETS = (
    'tmp/round16/work-kit-audit', 'tmp/round13/r16good-kits-run', 'tmp/round13/r16good-activation-kits',
    'tmp/round13/r16-kits-run', 'tmp/round13/r16-activation-kits',
)


def remove(path):
    if DENIED.search(path.name):
        return 0, 0, 1
    try:
        info = path.lstat()
    except FileNotFoundError:
        return 0, 0, 0
    if not stat.S_ISDIR(info.st_mode):
        path.unlink()
        return 1, info.st_size, 0
    files, size, pruned = 0, 0, 0
    with os.scandir(path) as entries:
        for entry in entries:
            count, amount, ignored = remove(path / entry.name)
            files += count
            size += amount
            pruned += ignored
    try:
        path.rmdir()
    except OSError as error:
        if error.errno != errno.ENOTEMPTY or not pruned:
            raise
    return files, size, pruned


mode, = sys.argv[1:]
if mode == 'models':
    targets = MODEL_TARGETS
    receipts = ('before-models.tsv', 'before-tensors.tsv', 'before-weight-consumers.json')
elif mode == 'kits':
    targets = KIT_TARGETS
    receipts = ('kits.tsv', 'kit-executions.json', 'kits-audit.log')
else:
    raise ValueError(mode)

for name in receipts:
    assert (ROOT / 'receipts/round16' / name).stat().st_size > 0
for target in targets:
    path = ROOT / target
    for parent in reversed(path.parents):
        assert not DENIED.search(parent.name) and not parent.is_symlink()
    assert not DENIED.search(path.name)
    print(target, *remove(path), sep='\t', flush=True)
