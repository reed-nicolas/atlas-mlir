"""Replay two authored FP8 MLPs through Merlin's mixed-region runtime."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess

import torch
from torch import nn


from atlas_m2m_adapter.bound_tiles import bind_tiles
from atlas_mlir.export_intake import load_saved_program
from atlas_mlir.torchao import activate
from atlas_mlir_native.authored_capture import capture_authored
from atlas_mlir_native.export_loader import load_export
from atlas_mlir_native.source_ops import Atlas
from merlin.common.digest import sha256_bytes
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.bundle import open_bundle
from merlin.compiler.frontend.prepare import FrontendProgram, prepare
from merlin.compiler.interface.materialize import stamp
from merlin.compiler.interface.tiles import TILE
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts import load_design
from merlin.oot.grading.probe import compile as compile_device
from merlin.oot.repository import hooks, manifest
from merlin.oot.repository.forms import forms_of
from merlin.runtime import assemble_regions, link_regions
from merlin.runtime.abi import Param
from merlin.runtime.device_image import emit_image_call, image_binder, link_image_calls
from merlin.runtime.host_phase import HostProfile, compile_host, outline_host
from merlin.verification.numerical import load_arguments


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
        self.down = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


class TwoMLPs(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = MLP()
        self.second = MLP()

    def forward(self, x):
        return self.second(torch.floor(self.first(x).float()).to(torch.bfloat16))


REPO = Path(__file__).resolve().parents[3]


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def _nbytes(value):
    tensor = value.type
    element = str(tensor.element_type)
    return Param("", "i8" if element == "f8E4M3FN" else element, tensor.get_shape()).nbytes


def _host_call(source, inputs, outputs):
    profile = HostProfile(expand_bf16=True, target_triple="x86_64-unknown-linux-gnu",
                          object_flags=("-relocation-model=pic",))
    obj = compile_host(source, source.parent, len(inputs) + len(outputs), 60, profile=profile)
    library = source.parent / "host.so"
    subprocess.run(["cc", "-shared", obj, "-lm", "-o", library], check=True, timeout=60)
    forward = ctypes.CDLL(str(library)).forward
    forward.argtypes = [ctypes.c_void_p] * (len(inputs) + len(outputs))
    forward.restype = None
    input_sizes = [_nbytes(value) for value in inputs]
    output_sizes = [_nbytes(value) for value in outputs]

    def invoke(values, _context):
        args = []
        for value, size in zip(values, input_sizes, strict=True):
            if type(value) is not bytes or len(value) != size:
                raise ValueError("host input differs from the compiled tensor ABI")
            args.append(ctypes.create_string_buffer(value, size))
        results = [ctypes.create_string_buffer(size) for size in output_sizes]
        forward(*args, *results)
        return tuple(result.raw for result in results)

    return invoke


def _device_call(source, context, design, binder):
    from scripts.tile_flow.hw_fixtures import accumulate

    module = ir.parse(source.read_text())
    stamp(module, "forward", {design.name: design.sha256})
    source.write_text(ir.print_generic(module) + "\n")
    dispatch, = forms_of(source.read_text())
    if dispatch["form"] != "dispatch_tile":
        raise ValueError("the Atlas image compiler requires one selected tile")
    compiled = source.parent / "compiled"
    record = compile_device(REPO, source, compiled, context=context)
    # Supply the selected mapping and ABI hash required by Merlin's image linker.
    record.setdefault("mapping", dispatch["mapping"])
    record["device_image"].setdefault("abi_sha256", sha256_bytes((compiled / "abi.json").read_bytes()))
    receipt = compiled / "image-call.json"
    _write_json(receipt, record)
    linked = source.parent / "linked.mlir"
    emit_image_call(source, receipt, linked, design=design)
    execute = link_image_calls(linked, design=design, bind=binder)
    m, n, k = design.software["mappings"][dispatch["mapping"]]["tile"]

    def invoke(values, runtime):
        result, = execute(values, runtime)
        lhs = torch.frombuffer(bytearray(values[0]), dtype=torch.uint8).reshape(m, k)
        rhs = torch.frombuffer(bytearray(values[1]), dtype=torch.uint8).reshape(n, k)
        expected = accumulate(lhs, rhs, "mxu1", compile=False, ipt_variant="numba")
        if result != expected.to(torch.uint16).numpy().tobytes():
            raise ValueError(f"{source.parent.name}: Penguin MXU1 words differ from the independent tile oracle")
        return (result,)

    return invoke


def _link(entry, out, design, context):
    block = entry.body.block
    values = list(block.args) + [value for op in block.ops for value in op.results]
    slots = {value: index for index, value in enumerate(values)}
    inputs = list(range(len(block.args)))
    returns = [slots[value] for value in block.last_op.operands]
    ops = dict(enumerate(list(block.ops)[:-1]))
    commands = [
        {"key": key, "target": "device" if ir.op_name(op) == TILE else "host",
         "reads": list(dict.fromkeys(slots[value] for child in op.walk() for value in child.operands if value in slots)),
         "writes": [slots[value] for value in op.results]}
        for key, op in ops.items()
    ]
    regions = assemble_regions(commands, returns, inputs=inputs)
    binder = image_binder(REPO, design=design)
    for i, region in enumerate(regions):
        region["directory"] = f"region-{i:02d}"
        region["op_names"] = [ir.op_name(child) for key in region["operations"] for child in ops[key].walk()]

    def bind(region):
        folder = out / region["directory"]
        folder.mkdir()
        arguments = [values[slot] for slot in region["inputs"]]
        results = [values[slot] for slot in region["outputs"]]
        source = folder / "source.mlir"
        source.write_text(outline_host(arguments, results, [ops[key] for key in region["operations"]]))
        if region["target"] == "device":
            return _device_call(source, context, design, binder)
        return _host_call(source, arguments, results)

    graph = link_regions(regions, returns, bind, inputs=inputs)
    record = {"inputs": inputs, "returns": returns, "types": [str(value.type) for value in values],
              "regions": regions}
    _write_json(out / "regions.json", record)
    return graph, returns


@torch.no_grad()
def replay_export(export, out):
    from scripts.tile_flow.hw_fixtures import Replay

    source = load_export(export)
    capture = capture_authored(source, out / "capture")
    bundle = open_bundle(capture, dialects=(Atlas,))
    prepared, = prepare(bundle, elements=frozenset({"bf16"}),
                        storage_type=lambda arg: "i8" if arg.tensor.dtype == "ui8" else arg.tensor.dtype)
    arguments = load_arguments(prepared.program)
    design_path = Path(os.environ["MERLIN_OOT_DESIGN"]).resolve()
    design = load_design(design_path)
    selected = hooks.load(REPO, manifest.load(REPO))
    text, recipe = bind_tiles(prepared, design, arguments)
    (out / "bound.mlir").write_text(text)
    bound = FrontendProgram.from_prepared_ir(prepared.name, text, captured=prepared)
    lowered = lower_prepared(bound, [design], selected.plan, tile_recipe=recipe)
    (out / "interface.mlir").write_text(lowered.text)
    _write_json(out / "placement.json", lowered.placement)
    forms = forms_of(lowered.text)
    if len(forms) != 4 or hooks.refused_dispatches(selected.manifest, lowered.text):
        raise ValueError(f"expected four admitted device tile dispatches, got {forms}")
    context = out / "context.json"
    _write_json(context, hooks.context(selected, designs={design.name: str(design_path)}, recipe=recipe))
    graph, returns = _link(ir.entry_function(ir.parse(lowered.text)), out, design, context)

    saved, _ = load_saved_program(source)
    oracle = Replay(saved.module(), unit="mxu1", compile=False, ipt_variant="numba")
    input_slot, = [a.index for a in prepared.program.arguments if a.kind == "input"]
    output_slot, = returns
    cases = []
    for case in source.fixtures:
        input_record, = case.inputs
        data = input_record.to_numpy().tobytes()
        tensor = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(input_record.shape)
        expected = oracle.run(tensor).contiguous()
        frame = dict(enumerate(arg.tobytes() for arg in arguments))
        frame[input_slot] = data
        actual = graph.run(frame, None)[output_slot]
        if actual != expected.view(torch.uint16).numpy().tobytes() or not torch.count_nonzero(expected):
            raise ValueError("mixed-region output differs from the nonzero independent BF16 reference")
        cases.append({"input_sha256": sha256_bytes(data), "output_sha256": sha256_bytes(actual),
                      "bf16_words": len(actual) // 2})
    if len(cases) != 2 or len({case["output_sha256"] for case in cases}) != 2:
        raise ValueError("the two live inputs must produce distinct outputs")
    _write_json(out / "verification.json", {"result": "EXACT", "regions": graph.region_counts, "cases": cases})
    print(f"Penguin EXACT on {len(cases)} inputs, {graph.region_counts}")


def run(out):
    activate()
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    out = Path(out).resolve()
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(17)
    cases = [(torch.randn(32, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)),)
             for seed in (41, 42)]
    export = out / "authored"
    result = export_module(TwoMLPs, cases, cases, algo="atlas_v1_awq_tile_static", out_dir=export)
    if not result["ok"]:
        raise ValueError("atlas-torchao export verification failed")
    make_bundle_manifest(export)
    replay_export(export, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
