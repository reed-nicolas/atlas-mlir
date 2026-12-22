"""Distribute each static pack and ReLU over the checked panel edges around it, and keep lanes on the panels before them."""

import torch

from . import vector_capture  # registers the lane calls

_LANES = (torch.ops.atlas_contract.bias_bf16.default, torch.ops.atlas_contract.mul_bf16.default,
          torch.ops.atlas_contract.sub_bf16.default, torch.ops.atlas_contract.relu_bf16.default)
_LAYOUT = (torch.ops.aten.reshape.default, torch.ops.aten.permute.default, torch.ops.aten.expand.default,
           torch.ops.aten.pad.default, torch.ops.aten.slice.Tensor, torch.ops.aten.cat.default,
           torch.ops.aten.view.default, torch.ops.aten.transpose.int, torch.ops.aten.contiguous.default)


def _moves(node):
    """Whether a call only moves elements. A cast to the type that its operand has changes no bit."""
    return node.target in _LAYOUT or (node.target == torch.ops.aten.to.dtype
                                      and node.meta["val"].dtype == node.args[0].meta["val"].dtype)


def _number(node, numbered, leaf, padded=None):
    """Run the layout calls that make a value on element numbers.

    leaf numbers the elements of any other value. padded numbers the lanes that a pad call adds, when they
    are values and not the padding of a tile.
    """
    if node not in numbered:
        if not _moves(node):
            numbered[node] = leaf(node)
        else:
            args = torch.fx.node.map_arg(node.args, lambda arg: _number(arg, numbered, leaf, padded))
            value = args[0] if node.target == torch.ops.aten.to.dtype else node.target(*args, **node.kwargs)
            lanes = padded(node) if padded and node.target == torch.ops.aten.pad.default else None
            if lanes is not None:
                value = torch.where(torch.ops.aten.pad.default(torch.ones_like(args[0]), args[1]) > 0, value, lanes)
            numbered[node] = value
    return numbered[node]


def _numbers(values):
    """Return the producing panels met so far, and a function that numbers the elements of a value.

    Each element of each producing panel has a number of its own from 1. The padding of a tile gives 0. Each
    element of any other value has a negative number of its own, and so has each lane that a pad call named
    in values adds, since the model wrote it.
    """
    numbered, panels = {}, []

    def other(node):
        shape = node.meta["val"].shape
        return -torch.arange(1, shape.numel() + 1).reshape(shape) - (len(numbered) << 32)

    def leaf(node):
        if node.op != "call_function" or node.meta["val"].shape != (32, 32):
            return other(node)
        panels.append(node)
        return torch.arange(1024).reshape(32, 32) + 1024 * len(panels) - 1023

    return panels, lambda node: _number(node, numbered, leaf, lambda pad: other(pad) if pad.name in values else None)


def _layout(nodes):
    """Return the layout calls that make the given values, in program order."""
    found, pending = set(), list(nodes)
    while pending:
        node = pending.pop()
        if _moves(node) and node not in found:
            found.add(node)
            pending += node.all_input_nodes
    return sorted(found)


def _cropped(node):
    """Whether the host crops every reader of a tile, so that its padding reaches no contraction."""
    return all(_moves(user) or user.target in _LANES and _cropped(user) for user in node.users)


def _blocks(lanes):
    """Cut a tile of lane numbers into rows of blocks that each read one box of one tile, or return None.

    A lane number is 1 + 1024 * tile + 32 * row + column. Zero is padding, below and to the right alone. A tile
    whose elements move within their lanes, as after a transpose, gives None.
    """
    height, width = int((lanes[:, 0] > 0).sum()), int((lanes[0] > 0).sum())
    first = lanes[:height, :width] - 1
    if not height * width or (lanes > 0).sum() != height * width or first.min() < 0:
        return None
    rows = [r for r in range(height) if not r or first[r, 0] - first[r - 1, 0] != 32
            or first[r, 0] // 1024 != first[r - 1, 0] // 1024] + [height]
    columns = [c for c in range(width) if not c or first[0, c] - first[0, c - 1] != 1 or not first[0, c] % 32] + [width]
    if len(rows) > 3 or len(columns) > 3:  # Two grids of 32 by 32 overlap in two bands each way. More is a permutation.
        return None
    blocks = [[(int(first[r, c]), below - r, right - c) for c, right in zip(columns, columns[1:])]
              for r, below in zip(rows, rows[1:])]
    spelled = torch.cat([torch.cat([lane + 32 * torch.arange(tall)[:, None] + torch.arange(wide)
                                    for lane, tall, wide in row], 1) for row in blocks])
    return blocks if torch.equal(spelled, first) else None


def _retile(program, owners, values, calls, start):
    """Let one site's sums, products, or ReLUs run on the panels that hold an operand.

    The site cut its operands into tiles of its own. When each lane of one operand lies on a producing panel,
    and once, the site runs on those panels, whatever layout lies between. The other operand is the panel
    that already holds the same lanes, or it is put together from its tiles as early as its value exists.
    Each call moves next to the panel that feeds it, so no host step stays between them. Each old result is
    put together from the new ones, so every reader keeps its value, with zero padding unless the host crops it.
    """
    graph, aten, own = program.graph, torch.ops.aten, owners[calls[0].name]
    panels, number = _numbers(values)
    operands = sum(isinstance(arg, torch.fx.Node) for arg in calls[0].args[:2])
    for slot in range(operands):
        firsts = [call.args[slot] for call in calls]
        held = torch.stack([number(node) for node in firsts]).reshape(-1)
        lanes = held[held > 0]
        if (any(_moves(node) for node in firsts) and held.min() >= 0 and len(lanes)
                and len(lanes.unique()) == len(lanes)):
            break
    else:
        return
    seconds = [call.args[1 - slot] for call in calls] if operands == 2 else []
    prepared = _layout(firsts + seconds)
    used = ((lanes - 1) // 1024).unique().tolist()
    place = torch.zeros(1024 * len(panels) + 1, dtype=torch.long)
    place[lanes] = torch.nonzero(held > 0).reshape(-1) + 1  # where each panel lane lies in the old tiles
    rank = torch.zeros(len(panels), dtype=torch.long)
    rank[used] = torch.arange(len(used))
    back = torch.where(held > 0, 1024 * rank[(held - 1).clamp(min=0) // 1024] + (held - 1) % 1024 + 1, 0)
    results = [(_blocks(tile), _cropped(call)) for tile, call in zip(back.reshape(-1, 32, 32), calls)]
    tiles = [(panels[k],) for k in used]
    if seconds:
        other = torch.stack([number(node) for node in seconds]).reshape(-1)
        for i, k in enumerate(used):
            tile = place[1024 * k + 1:1024 * k + 1025].reshape(32, 32)
            values = other[tile[tile > 0] - 1]
            panel = panels[(int(values.max()) - 1) // 1024] if values.max() > 0 else None
            if panel is not None and torch.equal(values, number(panel)[tile > 0]):
                tiles[i] += (panel,)
            else:  # The same elements on the same lanes are one tile.
                tiles[i] += ((tuple(values.tolist()), tuple((tile > 0).reshape(-1).tolist())), _blocks(tile))
    if (any(calls[0] < node for node in firsts + seconds)
            or any(blocks is None for blocks in [r[0] for r in results] + [tile[-1] for tile in tiles if len(tile) == 3])):
        return
    made = []

    def call(target, *args):
        node = graph.call_function(target, args)
        node.meta = dict(calls[0].meta, val=target(*torch.fx.node.map_arg(args, lambda n: n.meta["val"])))
        made.append(node)
        return node

    def gather(blocks, sources, loose):
        if loose and len(blocks) == len(blocks[0]) == 1 and not blocks[0][0][0] % 1024:
            return sources[blocks[0][0][0] // 1024]
        rows = []
        for row in blocks:
            parts = []
            for lane, tall, wide in row:
                part = sources[lane // 1024]
                for dim, first, size in ((0, lane % 1024 // 32, tall), (1, lane % 32, wide)):
                    if size != 32:
                        part = call(aten.slice.Tensor, part, dim, first, first + size)
                parts.append(part)
            rows.append(parts[0] if len(parts) == 1 else call(aten.cat.default, parts, 1))
        tile = rows[0] if len(rows) == 1 else call(aten.cat.default, rows, 0)
        tall, wide = tile.meta["val"].shape
        return tile if (tall, wide) == (32, 32) else call(aten.pad.default, tile, [0, 32 - wide, 0, 32 - tall])

    with graph.inserting_before(calls[0]):
        shared, fresh = {}, []
        for tile in tiles:
            if len(tile) == 3:
                tile = (tile[0], shared.get(tile[1]) or shared.setdefault(tile[1], gather(tile[2], seconds, True)))
            args = tile[::-1] if slot else tile
            fresh.append(graph.call_function(calls[0].target, (*args, *calls[0].args[len(args):])))
            fresh[-1].meta = dict(calls[0].meta)
        results = [gather(blocks, fresh, loose) for blocks, loose in results]
    gone = {old.name for old in calls}
    for old, node in zip(calls, results):
        old.replace_all_uses_with(node)
        program.graph_signature.replace_all_uses(old.name, node.name)
        graph.erase_node(old)
    for node in reversed(prepared):
        if owners[node.name] is own and not node.users:
            gone.add(node.name)
            graph.erase_node(node)
    own[:] = [name for name in own if name not in gone] + [node.name for node in fresh + made]
    owners.update({node.name: own for node in fresh + made})
    last = start
    for node in _layout(arg for node in fresh for arg in node.all_input_nodes):
        # A layout call of another site moves when its operands exist already.
        if owners[node.name] is own or not last < max(node.all_input_nodes):
            last = max(last, *node.all_input_nodes)
            last.append(node)
            last = node
    for node in fresh:
        # A ReLU already on this panel moves with it.
        for node in (node, *(user for user in node.users if user.target in _LANES and user.all_input_nodes == [node])):
            where = max(last, *node.all_input_nodes)
            where.append(node)
            last = node if where is last else last


def panelize(program, origins):
    """Move each PACK and ReLU onto its panels, and let each sum, product, and ReLU run on the panels before it.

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
    targets = {node.name: node.target for node in graph.nodes}
    # A site that is layout alone is the model's own, so the lanes that it pads are values.
    values = {name for calls in origins.values() if all(targets[n] in _LAYOUT for n in calls) for name in calls}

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
        _retile(program, owners, values, calls, start)
    # A tile that is one whole producing panel is that panel, whoever reads it.
    panels, number = _numbers(values)
    for node in list(graph.nodes):
        if _moves(node) and node.meta["val"].shape == (32, 32) and (first := int(number(node)[0, 0])) > 0:
            panel = panels[(first - 1) // 1024]
            if torch.equal(number(node), number(panel)) and node.meta["val"].dtype == panel.meta["val"].dtype:
                node.replace_all_uses_with(panel)
                program.graph_signature.replace_all_uses(node.name, panel.name)
    # A layout call that nothing reads any more is folded. check_sites puts the value of its site together
    # from the panels and the element numbers returned here.
    final = {id(owners[node.name]): node for node in graph.nodes if node.name in owners}
    for node in reversed(list(graph.nodes)):
        if _moves(node) and not node.users:
            site = owners[node.name]
            if final[id(site)] is node:
                panels, number = _numbers(values)
                if number(node).min() <= 0:
                    continue
                joined[id(site)] = ([panel.name for panel in panels], number(node))
            site.remove(node.name)
            graph.erase_node(node)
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
    if (any(not names and id(names) not in joined for names in origins.values())
            or sorted(calls) != sorted(name for names in origins.values() for name in names)):
        raise ValueError("each source site must keep its own calls")
    return {site: joined[id(calls)] for site, calls in origins.items() if id(calls) in joined}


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
        held.setdefault(site, {})[key(value)] = value
        moved.update((site, owners[name]) for name in names)  # The panels are clamped when a ReLU holds them.
    sites = {n: wide(v) for n, v in replay.env.items() if n.name in lineage and isinstance(v, torch.Tensor)}
    find = {n: held.get(n.name, {}).get(key(v)) for n, v in sites.items()}
    for node, value in sites.items():
        for operand in node.all_input_nodes:
            if (operand.name, node.name) in moved:
                sites[operand] = value

    def differs(node, value):
        if find[node] is None:  # Only a value left on panels, or on parts of them, has nothing to compare.
            return any(v.ndim != 2 or max(v.shape) > 32 for v in held.get(node.name, {}).values())
        return not torch.equal(*(v.contiguous().reshape(-1).view(torch.uint8) for v in (find[node], value)))

    return [n.name for n, v in sites.items() if differs(n, v)]
