"""Read members of a model probe for wrapper validation."""
from pathlib import Path


def _source_file(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("bridge artifact path must be relative")
    path = root / relative
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("bridge artifact escapes or is absent from the probe")
    return path
