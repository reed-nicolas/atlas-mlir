"""Distribute each static pack and ReLU over the checked panel edges around it."""

import torch


def panelize(program, origins):
    """Move each PACK and ReLU through zero padding, slicing, and row assembly onto its panels.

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
        contract = torch.ops.atlas_contract
        if value.target in (contract.bias_bf16.default, contract.mul_bf16.default) or (
                value.target == aten.mul.Tensor and value.args[0].target == tile):
            return [value]
        return []

    for op in list(graph.nodes):
        if op.target == pack:
            # One static exponent means every slice uses the same scale. Zero packs to zero.
            if all(user.target == tile for user in op.users):
                continue
            source = op.args[0]
            layout, panels = set(), []
            pending = list(op.users)
            while pending:
                node = pending.pop()
                if node.target not in (aten.pad.default, aten.slice.Tensor, aten.reshape.default):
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
            while source.target == aten.reshape.default and all(user in layout for user in source.users):
                layout, source = {source}, source.args[0]
            if source.target == relu and all(user in layout for user in source.users):
                distribute(source, panels, before=True)
        elif op.target == relu and (panels := results(op.args[0])) not in ([], [op.args[0]]):
            distribute(op, panels)
    layouts = {}
    for node in list(graph.nodes):
        # Lowering shares equal layout calls, for example when two lanes split one operand.
        if node.target in (aten.reshape.default, aten.expand.default, aten.pad.default, aten.slice.Tensor):
            shared = layouts.setdefault((node.target, str(node.args), str(node.kwargs)), node)
            if shared is not node and len(owners[node.name]) > 1:
                node.replace_all_uses_with(shared)
                program.graph_signature.replace_all_uses(node.name, shared.name)
                owners[node.name].remove(node.name)
                graph.erase_node(node)
    for node in list(graph.nodes):
        # Lowering cancels a reshape that the next one undoes, so no host region can return it.
        inner = node.args[0] if node.target == aten.reshape.default else node
        if (inner is not node and inner.target == node.target and min(len(owners[n.name]) for n in (inner, node)) > 1
                and node.meta["val"].shape == inner.args[0].meta["val"].shape):
            node.replace_all_uses_with(inner.args[0])
            program.graph_signature.replace_all_uses(node.name, inner.args[0].name)
            for dead in (node, inner):
                if not dead.users:
                    owners[dead.name].remove(dead.name)
                    graph.erase_node(dead)
    graph.lint()
    program.graph_module.recompile()
    calls = [n.name for n in graph.nodes if n.op == "call_function"]
    if not all(origins.values()) or sorted(calls) != sorted(name for names in origins.values() for name in names):
        raise ValueError("each source site must keep its own calls")


def check_sites(replay, captured, lineage):
    """Return the source sites whose logical value differs between the captured program and the untouched export.

    A PACK, or a value kept on panels, has no logical value of its own. Its reader shows an error in it.
    """
    def key(value):
        return value.numel(), value.shape[-1:], value.dtype  # Leading dimensions are layout.

    owners = {name: site for site, calls in lineage.items() for name in calls}
    held, clamped, moved = {}, {}, set()
    for node, value in captured.env.items():
        if isinstance(value, torch.Tensor) and node.name in owners:
            site = owners[node.name]
            values = held.setdefault(site, {})
            if not str(node.target).startswith("aten."):
                values.clear()  # Only layout after the last contract call holds the result.
            values[key(value)] = value
            moved.add((site, clamped.get(site)))  # A site that goes on after a clamp reads it is clamped.
            if node.target == torch.ops.atlas_contract.relu_bf16.default:
                clamped[owners.get(node.args[0].name)] = site
    sites = {n: v for n, v in replay.env.items() if n.name in lineage and isinstance(v, torch.Tensor)}
    find = {n: held.get(n.name, {}).get(key(v)) for n, v in sites.items()}
    for node, value in sites.items():
        for operand in node.all_input_nodes:
            if (operand.name, node.name) in moved:
                sites[operand] = value

    def differs(node, value):
        if find[node] is None:  # Only a value left on whole panels has nothing to compare.
            return any(v.shape != (32, 32) for v in held.get(node.name, {}).values())
        return not torch.equal(*(v.contiguous().reshape(-1).view(torch.uint8) for v in (find[node], value)))

    return [n.name for n, v in sites.items() if differs(n, v)]
