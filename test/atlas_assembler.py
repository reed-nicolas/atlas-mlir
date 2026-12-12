"""Atlas assembly for the reference-word tests: penguin-perfmodel ISA by default, LEGACY Atlas atlas_asm.py on request.

Default path (ATLAS_ASSEMBLER_ROOT unset): a small two-pass assembler in this file encodes Atlas assembly text with
penguin-perfmodel's ISA table, tools/model_instructions.py penguin_isa(), which is parsed from
$ATLAS_PENGUIN_ROOT/src/isa/instructions.rs (define_isa! rows) and src/isa/encoding.rs (slot layouts). The tests use
this assembler as an independent encoding oracle against compiler output (atlas-emit words). That independence holds:
penguin's Rust table is written and maintained in the penguin-perfmodel repository and is not generated from, or read
by, the atlas-mlir compiler, so a word that matches here was produced by two separate encoders.

Syntax accepted (inferred from test/examples/*.S and the test call sites): one instruction per line; comments start
with "#" or "//"; "label:" definitions (optionally followed by an instruction on the same line); case-insensitive
mnemonics spelled as penguin's table spells them (ADDI, dma.load, vmatmul.acc.mxu0, ...); operands in the table's
operand order, with "imm(rs1)" expanding to the imm and rs1 operands; registers x0-x31 (and RISC-V ABI names),
e0-e31, m0-m63, acc0-acc1, w0-w1, ch0-ch7; integer immediates in any Python base, where signed fields also accept the
raw unsigned field value (LUI x1, 0x90000); branch and jal targets are a label or a signed displacement in
instruction words, encoded into the BImm/JImm field as twice the word count (the convention stated in
test/examples/branch_two_positions_loop.S and emitted by atlas-emit); pseudo-instruction nop (addi x0, x0, 0).
inline_golden() has no penguin equivalent (the inline golden directives belong to Atlas atlas_asm.py) and still
needs the LEGACY path.

LEGACY: when ATLAS_ASSEMBLER_ROOT is set (or a root is passed), the old path runs atlas_asm.py from an Atlas RTL
checkout under uv with the npu-model gitlink, exactly as before.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import unittest


_TOOLS = Path(__file__).resolve().parents[1] / "tools"
_ABI = {name: index for index, name in enumerate(
    "zero ra sp gp tp t0 t1 t2 s0 s1 a0 a1 a2 a3 a4 a5 a6 a7 s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 t3 t4 t5 t6".split())}
_ABI["fp"] = 8
_PREFIX = {"XReg": "x", "EReg": "e", "MReg": "m", "MRegPair": "m", "Acc": "acc", "WBuf": "w", "Channel": "ch"}
_PCREL = {"BImm", "JImm"}
_PSEUDO = {"nop": "addi x0, x0, 0"}
_LABEL = re.compile(r"^([A-Za-z_.$][\w.$]*)\s*:\s*(.*)$")
_MEMORY = re.compile(r"^(.*)\(\s*([\w]+)\s*\)$")


def penguin_table():
    """penguin-perfmodel's ISA table (tools/model_instructions.py), read from ATLAS_PENGUIN_ROOT."""
    if not os.environ.get("ATLAS_PENGUIN_ROOT"):
        raise unittest.SkipTest("set ATLAS_PENGUIN_ROOT for penguin-perfmodel's ISA table")
    if str(_TOOLS) not in sys.path:
        sys.path.insert(0, str(_TOOLS))
    import model_instructions

    return model_instructions.penguin_isa()


def _register(token: str, kind: str, line: str) -> int:
    token = token.lower()
    if kind == "XReg" and token in _ABI:
        return _ABI[token]
    prefix = _PREFIX[kind]
    if not token.startswith(prefix) or not token[len(prefix):].isdigit():
        raise ValueError(f"expected a {kind} register ({prefix}N), not {token!r}: {line}")
    return int(token[len(prefix):])


def _statements(source: str):
    """(mnemonic, operand tokens, line) per instruction, and label -> word index."""
    statements, labels = [], {}
    for raw in source.splitlines():
        line = raw.split("#", 1)[0].split("//", 1)[0].strip()
        while (match := _LABEL.match(line)):
            if match.group(1) in labels:
                raise ValueError(f"duplicate label {match.group(1)}")
            labels[match.group(1)] = len(statements)
            line = match.group(2).strip()
        if not line:
            continue
        if line.startswith("."):
            raise ValueError(f"penguin assembler has no directive support: {raw.strip()}")
        mnemonic, _, rest = line.partition(" ")
        mnemonic = mnemonic.strip().lower()
        if mnemonic in _PSEUDO and not rest.strip():
            mnemonic, _, rest = _PSEUDO[mnemonic].partition(" ")
        tokens = []
        for token in filter(None, (t.strip() for t in rest.split(","))):
            memory = _MEMORY.match(token)
            tokens.extend([memory.group(1).strip() or "0", memory.group(2)] if memory else [token])
        statements.append((mnemonic, tokens, raw.strip()))
    return statements, labels


def _penguin_assemble(source: str) -> list[int]:
    isa = penguin_table()
    rows = {row.mnemonic: row for row in isa.rows}
    statements, labels = _statements(source)
    words = []
    for index, (mnemonic, tokens, line) in enumerate(statements):
        row = rows.get(mnemonic)
        if row is None:
            raise ValueError(f"penguin-perfmodel ISA has no mnemonic {mnemonic}: {line}")
        if len(tokens) != len(row.operands):
            raise ValueError(f"{mnemonic} takes {[n for n, _, _ in row.operands]}, got {tokens}: {line}")
        operands = {}
        for token, (name, kind, _) in zip(tokens, row.operands):
            if kind in _PREFIX:
                operands[name] = _register(token, kind, line)
            elif kind in _PCREL:
                words_away = labels[token] - index if token in labels else int(token, 0)
                operands[name] = words_away * 2  # Atlas: doubled word count, see branch_two_positions_loop.S
            else:
                operands[name] = int(token, 0)
        words.append(isa.encode(mnemonic, **operands))
    return words


def _run(source: str, root: str | Path | None, beat_bytes: int | None = None) -> dict:
    selected = root or os.environ.get("ATLAS_ASSEMBLER_ROOT")
    if not selected:
        if beat_bytes is not None:
            raise unittest.SkipTest("inline_golden needs the LEGACY Atlas atlas_asm.py: set ATLAS_ASSEMBLER_ROOT")
        return {"words": _penguin_assemble(source)}
    # LEGACY: Atlas RTL atlas_asm.py under uv with the npu-model gitlink, used only when ATLAS_ASSEMBLER_ROOT is set.
    root = Path(selected).resolve()
    model = Path(os.environ.get("NPU_MODEL_DIR", root.parent / "npu-model")).resolve()
    for path in (root / "atlas_asm.py", model / "pyproject.toml", model / "uv.lock",
                 model / "npu_model/util/converter.py"):
        if not path.is_file():
            raise AssertionError(f"missing selected assembler dependency: {path}")
    environment = os.environ.get("UV_PROJECT_ENVIRONMENT")
    if not environment:
        raise AssertionError("set UV_PROJECT_ENVIRONMENT to a prepared model environment")
    environment = Path(environment).resolve()
    if environment.is_relative_to(root.parent) or environment.is_relative_to(model):
        raise AssertionError("UV_PROJECT_ENVIRONMENT must be outside the Atlas/model source trees")
    if not (environment / "bin/python").is_file():
        raise AssertionError(f"missing selected model environment: {environment}")
    try:
        pin = subprocess.check_output(
            ["git", "-C", str(root.parent), "ls-tree", "HEAD", "--", "npu-model"],
            text=True, stderr=subprocess.PIPE).split()
        revision = subprocess.check_output(
            ["git", "-C", str(model), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.PIPE).strip()
        if len(pin) != 4 or revision != pin[2]:
            raise AssertionError(f"selected model {model} does not match Atlas's npu-model gitlink")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", UV_PROJECT_ENVIRONMENT=str(environment),
                   PYTHONPATH=str(model) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        run = subprocess.run(
            ["uv", "run", "--locked", "--no-sync", "--project", str(model), "--python", "3.14",
             "python", str(Path(__file__).resolve()), str(root), str(model),
             "" if beat_bytes is None else str(beat_bytes)],
            input=source, text=True, capture_output=True, check=True, env=env, timeout=120)
        result = json.loads(run.stdout)
        words = result.get("words") if isinstance(result, dict) else None
        if not isinstance(words, list) or any(type(word) is not int or not 0 <= word < 2**32 for word in words):
            raise AssertionError("selected Atlas assembler must return a list of uint32 words")
        return result
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        raise AssertionError(f"selected Atlas assembler failed: {detail.strip()}") from error


def assemble(source: str, root: str | Path | None = None) -> list[int]:
    return _run(source, root)["words"]


def word(source: str, root: str | Path | None = None) -> int:
    return assemble(source, root)[0]


def inline_golden(source: str, beat_bytes: int, root: str | Path | None = None):
    return _run(source, root, beat_bytes)["golden"]


if __name__ == "__main__":
    root, model, beat = sys.argv[1:]
    if sys.version_info < (3, 14):
        raise RuntimeError("selected Atlas assembler requires Python 3.14")
    from npu_model.util import converter

    if not Path(converter.__file__).resolve().is_relative_to(Path(model)):
        raise RuntimeError(f"selected model differs from imported converter: {converter.__file__}")
    spec = importlib.util.spec_from_file_location("selected_atlas_assembler", Path(root) / "atlas_asm.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = sys.stdin.read()
    result = {"words": module.assemble(source)}
    if beat:
        result["golden"] = module._parse_inline_golden(source, int(beat))
    json.dump(result, sys.stdout)
