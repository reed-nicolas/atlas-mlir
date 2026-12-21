"""Distribute static pack and ReLU over a checked convolution's panel edges."""

import operator

import torch

from atlas_mlir.deploy import Refusal


def window_layout_sites(source, forms):
    """Check window lane coverage and return the layout calls left on the host."""
    if not any(r["overload"] == "atlas.qconv2d.default" for r in source["reports"]):
        return None
    lanes = {"atlas_contract.pack_fp8.default", "aten.mul.Tensor", "atlas_contract.bias_bf16.default",
             "atlas_contract.relu_bf16.default", "atlas_contract.mul_bf16.default"}
    layout = {"aten.expand.default", "aten.pad.default", "aten.slice.Tensor", "aten.cat.default",
              "aten.reshape.default", "aten.permute.default"}
    calls = source["occurrences"]
    required = sum(op["target"] in lanes for op in calls.values())
    placed = forms.get("dispatch_elementwise", 0)
    if placed != required:
        raise Refusal(f"placed {placed} of {required} window lane operations")
    return {name for name, op in calls.items() if op["target"] in layout}


def panelize(program, origins):
    """Move lane operations through zero padding, slicing, and row assembly.

    Run after the reload walk has checked the slices, zeros, and bias. The
    original and distributed graphs have the same user arguments and results.
    """
    graph = program.graph
    aten = torch.ops.aten
    pack = torch.ops.atlas_contract.pack_fp8.default
    relu = torch.ops.atlas_contract.relu_bf16.default
    tile = torch.ops.merlin_contract.tile.default
    owners = {name: calls for calls in origins.values() for name in calls}

    def distribute(op, values, *, before=False):
        calls = owners[op.name]
        calls.remove(op.name)
        for value in values:
            # Keep the layout operations together and each lane next to its tile.
            where = graph.inserting_before(next(iter(value.users))) if before else graph.inserting_after(value)
            with where:
                result = graph.call_function(op.target, (value, *op.args[1:]))
            result.meta = dict(op.meta, val=value.meta["val"].to(op.meta["val"].dtype))
            calls.append(result.name)
            value.replace_all_uses_with(result, delete_user_cb=lambda user: user is not result)
        op.replace_all_uses_with(op.args[0])
        graph.erase_node(op)

    def results(value):
        # A fanout must keep its original, unclamped operand.
        if len(value.users) != 1:
            return []
        if value.target in (aten.reshape.default, aten.permute.default, aten.slice.Tensor):
            return results(value.args[0])
        if value.target == aten.cat.default:
            children = [results(v) for v in value.args[0]]
            return [panel for row in children for panel in row] if all(children) else []
        if value.target == torch.ops.atlas_contract.bias_bf16.default or (
                value.target == aten.mul.Tensor and value.args[0].target == tile):
            return [value]
        return []

    for op in list(graph.nodes):
        if op.target == pack:
            # One static exponent means every slice uses the same scale. Zero packs to zero.
            source = op.args[0]
            if source.target not in (aten.reshape.default, relu) or all(user.target == tile for user in op.users):
                continue
            layout, panels = set(), []
            pending = list(op.users)
            while pending:
                node = pending.pop()
                if node.target not in (aten.pad.default, aten.slice.Tensor):
                    raise ValueError("expected padding and slices before window tiles")
                layout.add(node)
                if all(user.target == tile for user in node.users):
                    panels.append(node)
                else:
                    pending.extend(node.users)
            for node in list(graph.nodes):
                if node in layout:
                    node.meta["val"] = node.meta["val"].to(torch.bfloat16)
                    op.prepend(node)
            distribute(op, panels, before=True)
            if source.target == relu and all(user in layout for user in source.users):
                distribute(source, panels, before=True)
        elif op.target == relu and (panels := results(op.args[0])):
            calls = owners[op.name]
            matrix = op.args[0]
            distribute(op, panels)
            # The rank adapter around a moved ReLU is now an identity.
            if matrix.target == aten.reshape.default and matrix.name in calls and len(matrix.users) == 1:
                restored, = matrix.users
                source = matrix.args[0]
                if (restored.target == aten.reshape.default and restored.name in calls
                        and restored.meta["val"].shape == source.meta["val"].shape):
                    restored.replace_all_uses_with(source)
                    program.graph_signature.replace_all_uses(restored.name, source.name)
                    for node in (restored, matrix):
                        calls.remove(node.name)
                        graph.erase_node(node)
    graph.lint()
    program.graph_module.recompile()


def check_boundaries(engine, hosts, raw, sites=()):
    """Match the gather, uncropped tile results, and output layout to independent FX replay."""
    convs = [n for n in engine.env if n.target == torch.ops.atlas.qconv2d.default]
    if len(convs) != 1:
        raise Refusal(f"window replay requires one qconv2d, found {len(convs)}")
    if len(hosts) < 2:
        raise Refusal("window replay requires a host gather and a host result region")
    conv = convs[0]
    codes = conv.args[0]
    if codes.target is not operator.getitem or codes.args[0].target != torch.ops.atlas.quantize_act.default:
        raise Refusal("window replay requires quantized window codes")
    quantizer = codes.args[0]
    if quantizer.args[0].target != torch.ops.aten.reshape.default:
        raise Refusal("window replay requires a flattened gather before quantization")

    def panels(matrix):
        matrix = matrix.reshape(-1, matrix.shape[-1])
        padded = torch.nn.functional.pad(matrix, (0, -matrix.shape[1] % 32, 0, -matrix.shape[0] % 32))
        return [raw(panel) for row in padded.split(32) for panel in row.split(32, 1)]

    def readouts(layer):
        output = engine.env[layer]
        if layer is conv:
            output = output.permute(0, 2, 3, 1)
        rows = output.reshape(-1, output.shape[-1])
        # Padded activation rows produce zero before the per-column bias.
        if tail := -len(rows) % 32:
            bias = layer.args[4]
            fill = engine.env[bias] if bias is not None else rows.new_zeros(rows.shape[1])
            rows = torch.cat((rows, fill.expand(tail, -1)))
        if len(layer.users) == 1 and next(iter(layer.users)).target == torch.ops.aten.relu.default:
            rows = rows.view(torch.int16).clamp_min(0).view(torch.bfloat16)
        return panels(rows)

    # Host inputs follow first use. A residual or affine operand may first
    # appear after a device run, and a later PACK starts another run.
    expected, inputs, operands = [], [], {}
    for node in engine.env:
        if node.target in (torch.ops.atlas.qconv2d.default, torch.ops.atlas.qlinear.default):
            inputs = readouts(node)
            operands.clear()
        elif node.target == torch.ops.atlas.quantize_act.default:
            activation = node.args[0]
            if activation.target == torch.ops.aten.relu.default:
                activation = activation.args[0]
            expected.append((inputs + list(operands.values()), panels(engine.env[activation])))
        elif (node.target == torch.ops.aten.relu.default
              and node.args[0].target not in (torch.ops.atlas.qconv2d.default, torch.ops.atlas.qlinear.default)
              and not (len(node.users) == 1 and next(iter(node.users)).target == torch.ops.atlas.quantize_act.default)):
            expected.append((inputs + list(operands.values()), panels(engine.env[node.args[0]])))
            inputs = panels(engine.env[node])
            operands.clear()
        elif node.name in sites and node.target in (torch.ops.aten.mul.Tensor, torch.ops.aten.neg.default):
            shape = engine.env[node].shape
            operands.update((arg, raw(engine.env[arg])) for arg in node.args if arg.op in ("placeholder", "get_attr"))
            tiles = [tile for arg in node.args for tile in panels(engine.env[arg].expand(shape))]
            expected.append((inputs + list(operands.values()), tiles))
            inputs = panels(engine.env[node])
            operands.clear()
        elif node.op == "output":
            values = [raw(t) for t in torch.utils._pytree.tree_leaves(engine.env[node])]
            expected.append((inputs + list(operands.values()), values))
        elif node.op == "call_function":
            for source in node.all_input_nodes:
                if source.op in ("placeholder", "get_attr"):
                    operands[source] = raw(engine.env[source])
    return [(list(args), list(values)) for args, values in hosts] == expected
