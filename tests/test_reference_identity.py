"""The evaluator's identity hash covers every package module it imports."""

import ast
from pathlib import Path

from atlas_mlir_native.reference_eval.__main__ import IMPLEMENTATION

PACKAGE = Path(__file__).resolve().parents[1] / "python/atlas_mlir_native"


def _imports(path):
    here = path.relative_to(PACKAGE).parent.parts
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                stem = [*here[:len(here) - node.level + 1], *(node.module.split(".") if node.module else ())]
            elif (node.module or "").startswith("atlas_mlir_native"):
                stem = node.module.split(".")[1:]
            else:
                continue
            for name in (None, *(alias.name for alias in node.names)):
                base = PACKAGE.joinpath(*stem, *((name,) if name else ()))
                for candidate in (base.with_suffix(".py"), base / "__init__.py"):
                    if candidate.is_file():
                        yield candidate


def test_identity_hashes_the_evaluator_import_closure():
    seen, todo = set(), sorted((PACKAGE / "reference_eval").glob("*.py"))
    while todo:
        path = todo.pop()
        if path not in seen:
            seen.add(path)
            todo.extend(_imports(path))
    assert sorted(str(path.relative_to(PACKAGE)) for path in seen) == sorted(IMPLEMENTATION)
