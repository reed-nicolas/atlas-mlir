"""Distribute each static pack and ReLU over the checked panel edges around it, and join lanes on their panels."""

import torch

from . import vector_capture  # registers the lane calls

_LANES = (torch.ops.atlas_contract.bias_bf16.default, torch.ops.atlas_contract.mul_bf16.default,
          torch.ops.atlas_contract.sub_bf16.default, torch.ops.atlas_contract.relu_bf16.default)
_LAYOUT = (torch.ops.aten.reshape.default, torch.ops.aten.permute.default, torch.ops.aten.expand.default,
           torch.ops.aten.pad.default, torch.ops.aten.slice.Tensor, torch.ops.aten.cat.default)


def _number(node, numbered, leaf):
    """Run the layout calls that make a value on element numbers. leaf numbers the elements of any other value."""
    if node not in numbered:
        numbered[node] = (node.target(*torch.fx.node.map_arg(node.args, lambda arg: _number(arg, numbered, leaf)),
                                      **node.kwargs) if node.target in _LAYOUT else leaf(node))
    return numbered[node]


def panelize(program, origins):
    """Move each PACK and ReLU onto its panels, and let each sum, product, and ReLU read the panels before it.

    Run after the reload walk has checked the slices, zeros, and bias. The
    original and distributed graphs have the same user arguments and results.
    Return where each element of a value that no longer has a join is on its panels, for check_sites.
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
            owners[result.name] = calls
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
        if value.target in (contract.bias_bf16.default, contract.mul_bf16.default, contract.sub_bf16.default) or (
                value.target == aten.mul.Tensor and value.args[0].target == tile):
            return [value]
        return []

    def cancel(node):
        """Read past a call and the next one that undoes it, while each site keeps a call."""
        inner = node.args[0]
        if inner.target != node.target or min(len(owners[n.name]) for n in (inner, node)) == 1:
            return
        source = inner.args[0]
        if any(getattr(node.meta["val"], key) != getattr(source.meta["val"], key) for key in ("shape", "dtype")):
            return
        node.replace_all_uses_with(source)
        program.graph_signature.replace_all_uses(node.name, source.name)
        for dead in (node, inner):
            if not dead.users:
                owners[dead.name].remove(dead.name)
                graph.erase_node(dead)

    for node in list(graph.nodes):
        # A BF16 value that one site widens to FP32 and the next rounds again needs neither cast.
        if node.target == aten._to_copy.default and node.args[0].meta["val"].dtype == torch.float32:
            cancel(node)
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
    lanes, joined = {}, {}
    start = [node for node in graph.nodes if node.op == "placeholder"][-1]
    for node in graph.nodes:
        if node.target in _LANES:
            lanes.setdefault(id(owners[node.name]), []).append(node)
    for calls in lanes.values():
        joined |= _join(graph, owners, calls, start)
    layouts, numbered = {}, {}

    def unique(node):
        shape = node.meta["val"].shape
        return torch.arange(shape.numel()).reshape(shape) + (len(numbered) + 1 << 32)

    for node in list(graph.nodes):
        if (node.target == aten.slice.Tensor and len(node.args) == 4 and node.args[1] == 0
                and 0 < node.args[2] < node.args[3] <= node.args[0].meta["val"].shape[0]):
            # One row repeated over all rows gives each row of panels the same tiles.
            source, _, first, stop = node.args
            value = _number(source, numbered, unique)
            if torch.equal(value[first:stop], value[:stop - first]):
                node.args = (source, 0, 0, stop - first)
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
        if node.target == aten.reshape.default:
            cancel(node)
    graph.lint()
    program.graph_module.recompile()
    calls = [n.name for n in graph.nodes if n.op == "call_function"]
    if not all(origins.values()) or sorted(calls) != sorted(name for names in origins.values() for name in names):
        raise ValueError("each source site must keep its own calls")
    return {site: joined[id(calls)] for site, calls in origins.items() if id(calls) in joined}


def _join(graph, owners, calls, start):
    """Let one site's sums, products, or ReLUs read the panels that a host step joins and splits again.

    Every other operand is split as early as its value exists, and each call moves next to the panel
    that feeds it, so no host step stays between them. Return the panels and the element numbers of
    each value whose join is erased, by the identity of its site's calls.
    """
    numbered, panels, own = {}, [], owners[calls[0].name]

    def leaf(node):
        # Number each element of each producing panel from 1. Padding gives 0, and any other value gives -1.
        shape = node.meta["val"].shape
        if node.op != "call_function" or shape != (32, 32):
            return torch.full(shape, -1)
        panels.append(node)
        return torch.arange(1024).reshape(32, 32) + 1024 * len(panels) - 1023

    def number(node):
        return _number(node, numbered, leaf)

    def source(node):
        value = number(node)
        if value.shape != (32, 32) or value.max() <= 0:
            return node
        panel = panels[(int(value.max()) - 1) // 1024]
        return panel if torch.all((value == number(panel)) | (value == 0)) else node

    def ends_on_host(node):
        return all(user.target in _LAYOUT or user.target in _LANES and ends_on_host(user) for user in node.users)

    def layout(nodes):
        found, pending = set(), list(nodes)
        while pending:
            node = pending.pop()
            if node.target in _LAYOUT and node not in found:
                found.add(node)
                pending += node.all_input_nodes
        return sorted(found)

    sources = {}
    for slot in zip(*(call.args[:2] for call in calls)):
        found = {node: source(node) for node in slot if isinstance(node, torch.fx.Node) and node.target in _LAYOUT}
        if len(found) == len(set(slot)) and all(node is not panel for node, panel in found.items()):
            sources |= found
    between = layout(sources)
    # A second reader needs the joined value, and a source site that is layout alone keeps its calls.
    names, readers = {node.name for node in between}, {*between, *calls}
    sites = {id(owners[name]): owners[name] for name in names}
    if (not sources or any(names.issuperset(site) for site in sites.values())
            or any(user not in readers for node in (*between, *sources.values()) for user in node.users)):
        return {}
    # The join clears the padding, which a contraction would read through a PACK.
    if any((number(node) == 0).any() for node in sources) and not all(map(ends_on_host, calls)):
        return {}
    values = {id(owners[node.name]): node for node in between if owners[node.name] is not own}
    for call in calls:
        call.args = tuple(sources.get(arg, arg) if isinstance(arg, torch.fx.Node) else arg for arg in call.args)
    for site in sites.values():
        site[:] = [name for name in site if name not in names]
    joined = {site: ([panel.name for panel in panels], number(node)) for site, node in values.items()}
    for node in reversed(between):
        graph.erase_node(node)
    last = start
    for node in layout(arg for call in calls for arg in call.all_input_nodes):
        if owners[node.name] is own:
            last = max(last, *node.all_input_nodes)
            last.append(node)
            last = node
    for call in calls:
        # A ReLU already on this panel moves with it.
        for node in (call, *(user for user in call.users if user.target in _LANES and user.all_input_nodes == [call])):
            where = max(last, *node.all_input_nodes)
            where.append(node)
            last = node if where is last else last
    return joined


def check_sites(replay, captured, lineage, joined):
    """Return the source sites whose logical value differs between the captured program and the untouched export.

    A value whose join panelize erased is put together from its panels. A PACK, or a ReLU on the panels of a
    contraction, has no logical value of its own. Its reader shows an error in it.
    """
    def key(value):
        # Leading dimensions are layout, and the export spells an E4M3 code as a byte.
        dtype = torch.uint8 if value.dtype == torch.float8_e4m3fn else value.dtype
        return value.numel(), value.shape[-1:], dtype

    def wide(value):
        # A site whose cast is gone holds the BF16 value that its export widens.
        return value.float() if value.dtype == torch.bfloat16 else value

    owners = {name: site for site, calls in lineage.items() for name in calls}
    held, clamped, moved = {}, {}, set()
    for node, value in captured.env.items():
        if isinstance(value, torch.Tensor) and node.name in owners:
            site, value = owners[node.name], wide(value)
            values = held.setdefault(site, {})
            if not str(node.target).startswith("aten."):
                values.clear()  # Only layout after the last contract call holds the result.
            values[key(value)] = value
            moved.add((site, clamped.get(site)))  # A site that goes on after a clamp reads it is clamped.
            if node.target == torch.ops.atlas_contract.relu_bf16.default:
                clamped[owners.get(node.args[0].name)] = site
    panels = {node.name: value for node, value in captured.env.items()}
    for site, (names, number) in joined.items():
        value = wide(torch.cat([panels[name].reshape(-1) for name in names])[number - 1])
        held[site][key(value)] = value
        moved.update((site, owners[name]) for name in names)  # The panels are clamped when a ReLU holds them.
    sites = {n: wide(v) for n, v in replay.env.items() if n.name in lineage and isinstance(v, torch.Tensor)}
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
