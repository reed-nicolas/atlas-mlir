"""Bind a closed source row and consume its verified Merlin placement."""

import json

from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region

from atlas_mlir.toolchain import data_root
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface import verify
from merlin.compiler.interface.tiles import ROW, reduction_op, reference_recipe, source_tiles
from merlin.compiler.pipeline import lower_prepared
from merlin.oot.repository import hooks

from .device_image import load_policy
from .families import bind_norm, source_family
from .vpu_image import LANES


def check_recipe(design, mapping, row, operand):
    policy = design.reduction_policy(mapping)
    entry = "f32_rne" if operand.type.element_type == builtin.f32 else "bf16"
    sequence = [[name, kind, list(args)] for name, kind, args in row.sequence]
    if (operand.type.element_type not in (builtin.bf16, builtin.f32)
            or policy["entry"] != entry or policy["sequence"] != sequence or policy["lanes"] != LANES
            or row.inputs != ("x",) or row.plan != "staged_row"):
        raise ValueError("staged image differs from the selected reduction recipe")


def bind(design, mapping, typ, sites):
    root = data_root()
    recipe = reference_recipe(design, mapping)
    policy = load_policy(root)
    if errors := hooks.admit_recipe(policy.schemes, recipe):
        raise ValueError(" ".join(errors))
    block = Block(arg_types=[typ])
    op = reduction_op(design, mapping, block.args[0])
    op.attributes["prov.original_sites"] = builtin.ArrayAttr([builtin.StringAttr(s) for s in sites])
    block.add_ops((op, func.ReturnOp(op.results[0])))
    module = builtin.ModuleOp([func.FuncOp("forward", ([typ], [op.results[0].type]), Region(block))])
    _, = source_tiles(module, [design], recipe, policy.manifest.tile_mappings)
    return {"recipe": recipe, "program": ir.print_generic(module)}


def implementation(design, mapping, x):
    if mapping == "rms_norm":
        selected = bind_norm(source_family("aten.rms_norm.default"), 1e-5, ())
    elif mapping in ("softmax", "softmax_rne"):
        selected = source_family("aten._softmax.default")
    else:
        raise ValueError("unknown staged row mapping")
    check_recipe(design, mapping, selected, x)
    return selected


def select(design, binding, match, terminal, sites):
    row, members, operands, width, stride = match
    x, = operands
    program = FrontendProgram.from_prepared_ir("forward", binding["program"])
    plan = json.loads((data_root() / "global-opt/plan.json").read_text())
    result = lower_prepared(program, [design], plan, tile_recipe=binding["recipe"])
    interface = ir.parse(result.text)
    verify(interface, [design])
    op, = (op for op in interface.walk() if ir.op_name(op) == ROW)
    mapping = op.attributes["mapping"].data
    selected = implementation(design, mapping, x)
    if (binding != bind(design, mapping, x.type, sites) or op.operands[0].type != x.type
            or op.results[0].type != terminal.results[0].type or selected != row
            or width != x.type.get_shape()[-1] or stride != 1):
        raise ValueError("placed row differs from the captured reduction")
    return (selected, members, operands, width, stride), result.text


def compile_tile(tile, design, binaries, out, *, onchip):
    """Lower a registered standalone row to the same phase and ABI as authored deployment."""
    from .authored_application import _staged_phase
    from .authored_images import ImageSelection

    module = ir.parse(tile.read_text())
    op, = (op for op in module.walk() if ir.op_name(op) == "atlas_tile.reduction")
    x, = op.operands
    mapping = op.attributes["mapping"].data
    row = implementation(design, mapping, x)
    match = row, [op], [x], x.type.get_shape()[-1], 1
    tiles = ImageSelection(design, binaries, onchip=onchip).candidates
    source, launches, dma = _staged_phase(tiles, match, op, "atlas_row", image_dir=out)
    (out / "phase.c").write_text(source)
    report = json.loads((out / "compile.json").read_text())
    abi = {"inputs": report["inputs"], "outputs": report["outputs"], "launches": len(launches),
           "mapping": mapping, "shape": list(x.type.get_shape()), "entry": str(x.type.element_type),
           "dma_bytes": dma, "host_phase": "row/phase.c"}
    return report, abi
