"""Compile paired K32 interface tiles through the native Atlas OOT driver."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.interface.tiles import reference_recipe, reuse_options, select_reuse, tile_program
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.oot.grading.probe import compile
from merlin.oot.repository import hooks, manifest
from xdsl.dialects import func


ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("ATLAS_OOT_BIN_DIR", ROOT / "build/bin")).resolve()
MAPPING = "mxu0_matmul"


@pytest.fixture
def pair(tmp_path, monkeypatch):
    spec = Path(os.environ.get("ATLAS_MERLIN_SPEC", ROOT.parent / "merlin/examples/designs/atlas/spec")).resolve()
    if not spec.is_dir() or not (BIN / "atlas-opt").is_file() or not (BIN / "atlas-emit").is_file():
        pytest.skip("set ATLAS_MERLIN_SPEC and ATLAS_OOT_BIN_DIR to the Merlin spec and built native tools")
    monkeypatch.setenv("ATLAS_OOT_BIN_DIR", str(BIN))
    design = load_design(spec)
    module = ir.parse(tile_program(design, MAPPING, outlined=True))
    entry = ir.entry_function(module)
    block, (tile,) = entry.body.block, outlined.dispatches(module)
    second = func.CallOp(tile.function.sym_name.data, [block.insert_arg(block.args[0].type, 1), block.args[-1]],
                         tile.call.result_types)
    block.insert_op_before(second, block.last_op)
    block.last_op.operands = [*tile.call.results, *second.results]
    entry.update_function_type()
    separate = tmp_path / "separate.mlir"
    separate.write_text(ir.print_generic(module))
    options = reuse_options(entry, [design], "test", placed=outlined.tile_calls(outlined.dispatches(module)))
    assert len(options) == 1
    selected_id = options[0]["id"]
    select_reuse(module, options, [selected_id], attribute=outlined.REUSE)
    selected = tmp_path / "selected.mlir"
    selected.write_text(ir.print_generic(module))
    policy = hooks.load(ROOT, manifest.load(ROOT))
    context = tmp_path / "context.json"
    context.write_text(json.dumps(hooks.context(policy, designs={design.name: str(spec)},
                                                 recipe=reference_recipe(design, MAPPING))))
    return separate, selected, context, selected_id


@pytest.mark.parametrize("retain", [False, True])
def test_native_oot_preserves_exact_residency_choice(tmp_path, pair, retain):
    separate, selected, context, selected_id = pair
    out = tmp_path / "native"
    receipt = compile(ROOT, selected if retain else separate, out, context=context)
    assert receipt["mapping"] == MAPPING
    assert receipt["selected_weight_residency"] == ([selected_id] if retain else [])
    physical = receipt["physical_weight_residency"]
    if retain:
        edge, = physical
        assert (edge["id"], edge["producer"], edge["consumer"], edge["unit"]) == (selected_id, 0, 1, 0)
        assert edge["push_word"] < edge["producer_word"] < edge["consumer_word"]
    else:
        assert physical == []
    counts = receipt["device_image"]["instruction_counts"]
    assert counts["VMATMUL_MXU0"] == 2
    assert counts["VMATPOP_BF16_MXU0"] == 2
    assert counts["VMATPUSH_W_MXU0"] == (1 if retain else 2)
    assert counts["DMA_LOAD_ANY"] == 3
    assert "VMATMUL_MXU1" not in counts

    # Exercise the emitted image on the selected core when available.
    if all(os.environ.get(key) for key in ("ATLAS_MODELIR_ROOT", "ATLAS_ARC_MODEL", "ATLAS_ARC_STATE")):
        command = [sys.executable, ROOT / "tools/check_compiled_tile.py", out, "--out", tmp_path / "verified"]
        for option, words, byte_count in (("--argument", [0x38, 0xc0, 0x38], 1024),
                                          ("--golden", [0x3f80, 0xc000], 2048)):
            width = 1 if option == "--argument" else 2
            for index, word in enumerate(words):
                data = tmp_path / f"{option[2:]}-{index}.bin"
                data.write_bytes(word.to_bytes(width, "little") + bytes(byte_count - width))
                command.extend((option, data))
        subprocess.run(command, check=True, capture_output=True, text=True)


def test_native_oot_rejects_a_bad_residency_edge(tmp_path, pair):
    _, selected, context, _ = pair
    selected.write_text(selected.read_text().replace("producer = 0 : i64", "producer = 1 : i64"))
    with pytest.raises(RuntimeError, match="invalid tile reuse kind or tile indices"):
        compile(ROOT, selected, tmp_path / "native", context=context)


def test_native_oot_requires_a_matching_recipe(tmp_path, pair):
    separate, _, context, _ = pair
    data = json.loads(context.read_text())
    data["quantization"] = None
    context.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="require their admitted numerical recipes"):
        compile(ROOT, separate, tmp_path / "native", context=context)
