"""Check ordered concat transfers against the unmodified exported computation."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from m2m.api import _convert_exported_program
from m2m.ir.text import module_to_text

from atlas_mlir_native.authored_capture import (
    _concat_repeats, _concat_sites, _live_export_nodes, _permutation_sites, _repeat_reshape_sites,
)
from atlas_mlir_native.mixed_authored import AuthoredSource
from atlas_mlir_native.model_import import decompositions


class Join(torch.nn.Module):
    def forward(self, x, y):
        joined = torch.cat((x.transpose(1, 2), y.transpose(1, 2)), dim=-2).transpose(1, 2)
        return joined.transpose(1, 2).unsqueeze(2).expand(1, 5, 3, 227, 64).reshape(1, 15, 227, 64)


def _bind(tmp_path):
    words = torch.arange(72640, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    inputs = (words[:56640].reshape(1, 177, 5, 64), words[56640:].reshape(1, 50, 5, 64))
    saved = torch.export.export(Join(), inputs)
    nodes = _live_export_nodes(saved)
    perms = _permutation_sites(nodes)
    cats = _concat_sites(nodes)
    repeats = _repeat_reshape_sites(nodes)
    joins = _concat_repeats(nodes, perms, cats, repeats)
    (repeat,) = joins.values()
    receipt = dict(calls=[], permutation_sites=perms, concat_sites=cats,
                   repeat_reshape_sites=repeats, concat_repeats=joins)
    sources = set(perms) | set(cats) | set(repeats)
    sources.update(value["operand"] for value in perms.values())
    sources.update((repeats[repeat]["operand"], repeats[repeat]["expand"]))
    imported = _convert_exported_program(saved, inputs, conv_lowering=None, decompositions=decompositions(),
                                         source_results=tuple((name, 0) for name in sorted(sources)))
    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
    design = SimpleNamespace(name="unit", sha256="a" * 64)

    def place(binding=receipt, values=inputs, decline=None, selection=None):
        def allows(phase, match, *args, **kwargs):
            return decline not in match[1]

        selection = selection or SimpleNamespace(design=design, allows=allows, optional={}, onchip=False, excluded=set())
        return AuthoredSource(path, arguments=imported.arguments, values=values, receipt={"atlas": binding},
                              image_selection=selection)

    return place, receipt, inputs, nodes


def test_private_concat_layout(tmp_path):
    place, receipt, inputs, nodes = _bind(tmp_path)
    perms, cats, repeats = (receipt[key] for key in ("permutation_sites", "concat_sites", "repeat_reshape_sites"))
    (site, repeat), = receipt["concat_repeats"].items()
    source = place()
    concat, folded = source.commands
    assert concat["op"] == "aten.cat.default" and concat["reads"] == ["arg0", "arg1"]
    assert folded["op"] == "aten.reshape.default" and folded["reads"] == concat["writes"]
    match, parts = source.layouts[source.nodes[concat["key"]]]
    assert parts == 1 and match[1]["concat_axis"] == 2 and match[1]["concat_layout"]["axis"] == 1
    assert match[1]["concat_layout"]["repeat"] == repeat
    assert source.cover_search["selected"] != source.cover_search["baseline"]
    assert folded["target"] == concat["target"] == "device"
    source._place()
    assert source.commands == [concat, folded]

    def check_incumbent(binding=receipt, values=inputs, decline=None):
        incumbent = place(dict(binding, concat_repeats={}), values, decline)
        assert place(binding, values, decline).commands == incumbent.commands

    for key in ("concat_layout", "repeated_permutation"):
        check_incumbent(decline=key)
    for key in ("axis", "operands", "repeat", "permutation"):
        changed = deepcopy(receipt)
        if key == "axis":
            changed["concat_sites"][site]["axis"] = 1
        elif key == "operands":
            changed["concat_sites"][site]["operands"].reverse()
        elif key == "repeat":
            changed["repeat_reshape_sites"][repeat]["shapes"][1][2] += 1
        else:
            changed["permutation_sites"][cats[site]["operands"][1]]["axes"] = [0, 1, 2, 3]
        check_incumbent(changed)
    strided = inputs[0].transpose(1, 2).contiguous().transpose(1, 2)
    check_incumbent(values=(strided, inputs[1]))
    for name in (site, *cats[site]["operands"], "x"):
        node = next(n for n in nodes if n.name == name)
        with node.graph.inserting_after(node):
            write = node.graph.call_function(torch.ops.aten.zero_.default, (node,))
        assert not _concat_repeats(nodes, perms, cats, repeats)
        node.graph.erase_node(write)


def test_concat_and_repeat_images(tmp_path):
    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _layout_phase
    from atlas_mlir_native.authored_images import ImageSelection

    place, receipt, inputs, _ = _bind(tmp_path)
    binary = penguin_identity()["binary"]
    mutated = (inputs[0], inputs[1].clone())
    mutated[1].view(torch.uint8).flatten()[0] ^= 1
    original = Join()(*inputs).contiguous().view(torch.int16).numpy().tobytes()
    changed = Join()(*mutated).contiguous().view(torch.int16).numpy().tobytes()
    assert sum(x != y for x, y in zip(original, changed, strict=True)) == 3
    for enabled in (False, True):
        selection = ImageSelection(deployment_design(None), bin_dir())
        binding = receipt if enabled else dict(receipt, concat_repeats={})
        adapter = place(binding, selection=selection)
        assert len(adapter.commands) == (2 if enabled else 5)
        tiles = selection.publication(selection.design, bin_dir(), onchip=False, target_memory=None)
        for values, expected in ((inputs, original), (mutated, changed)):
            frame = {key: bytearray(x.view(torch.int16).numpy().tobytes())
                     for key, x in zip(adapter.inputs, values, strict=True)}
            traffic = 0
            for command in adapter.commands:
                op = adapter.nodes[command["key"]]
                match, parts = adapter.layouts[op]
                _, (index,), count = _layout_phase(tiles, match, op, "test", parts=parts)
                _, image, (ports, dst), _, _ = list(tiles.values())[index]
                data = [(port["address"], bytes(frame[key])) for port, key in zip(ports, command["reads"], strict=True)]
                run = run_program(image, binary=binary, dram=data, dump_dram=[(dst["address"], dst["bytes"])],
                                  interlocked=True)
                assert run.halted and sum(event["bytes"] for event in run.dma) == count
                traffic += count
                frame[command["writes"][0]] = run.dram[0]
            actual = frame[adapter.returns[0]]
            assert actual == expected
            assert traffic == (871680 if enabled else 1452800)


def test_published_concat_keeps_its_source_and_repeat():
    from atlas_mlir.deploy import Refusal
    from atlas_mlir.deploy_authored import _check_concat_layouts

    claim = dict(site="cat", axis=1, copies=["a", "b", "restore"], repeat="repeat", swap="swap")
    concat = dict(family="concat", source_sites=["cat"], concat_axis=2, concat_layout=claim,
                  elided_sites=claim["copies"], launches_per_invocation=1)
    repeat = dict(family="repeat_reshape", source_sites=["repeat"],
                  repeated_permutation=dict(site="swap", axes=[0, 2, 1, 3]))
    regions = [dict(operations=[i]) for i in range(2)]
    bindings = {(0,): claim}
    _check_concat_layouts([concat, repeat], regions, bindings)
    for change in (dict(concat_axis=1), dict(concat_layout=dict(claim, axis=2)),
                   dict(elided_sites=["a", "b"]), dict(source_sites=["restore"])):
        with pytest.raises(Refusal, match="published concat"):
            _check_concat_layouts([concat | change, repeat], regions, bindings)
    with pytest.raises(Refusal, match="published concat"):
        _check_concat_layouts([concat, dict(repeat, repeated_permutation={})], regions, bindings)
