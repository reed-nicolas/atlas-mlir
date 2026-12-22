"""Distribute each static pack and ReLU over the checked panel edges around it, and keep lanes on the panels before them."""

import copy
import math
import typing
import warnings

import torch

from . import vector_capture  # registers the lane calls

_LANES = (torch.ops.atlas_contract.bias_bf16.default, torch.ops.atlas_contract.mul_bf16.default,
          torch.ops.atlas_contract.sub_bf16.default, torch.ops.atlas_contract.relu_bf16.default)
_LAYOUT = (torch.ops.aten.reshape.default, torch.ops.aten.permute.default, torch.ops.aten.expand.default,
           torch.ops.aten.pad.default, torch.ops.aten.slice.Tensor, torch.ops.aten.cat.default,
           torch.ops.aten.view.default, torch.ops.aten.transpose.int, torch.ops.aten.contiguous.default,
           torch.ops.aten.unsqueeze.default, torch.ops.aten.select.int)
_TURN = torch.ops.atlas_contract.transpose_fp8.default
_PEAK = torch.ops.atlas_contract.peak_exponent.default
_LARGEST = torch.ops.atlas_contract.max_bf16.default
_PACKS = ("atlas_contract.pack_fp8.default", "atlas_contract.pack_scaled.default")
# Beside the lanes, the calls that work on each row of a tile alone, and that Atlas defines for every word. A live
# exponent reads the whole tile, and a transpose turns rows into columns, so neither is here.
_ROWS = (*_PACKS, *(f"atlas_contract.{name}.default" for name in (
    "unary", "row_span", "softmax", "rms_norm", "layer_norm")))
_PRODUCT = "merlin_contract.tile.default"
# Every NaN word gives these readers one result.
_ANY_NAN = (torch.ops.atlas_contract.bias_bf16.default, torch.ops.atlas_contract.mul_bf16.default,
            torch.ops.atlas_contract.sub_bf16.default, torch.ops.atlas_contract.pack_fp8.default,
            torch.ops.atlas_contract.pack_scaled.default, _PEAK)


# These give every NaN as 0x7fc0, whatever NaN goes in.
_ONE_NAN = (torch.ops.atlas_contract.bias_bf16.default, torch.ops.atlas_contract.mul_bf16.default)


def _casts(node):
    """Whether a call keeps the type of its operand, widens BF16 to FP32, or rounds FP32 to BF16."""
    if node.target not in (torch.ops.aten.to.dtype, torch.ops.aten._to_copy.default):
        return False
    types = {node.meta["val"].dtype, node.args[0].meta["val"].dtype}
    return len(types) == 1 or types == {torch.bfloat16, torch.float32}


def _rounds(node):
    """Whether a call rounds FP32 to BF16, which rewrites a NaN word."""
    return _casts(node) and node.meta["val"].dtype == torch.bfloat16 != node.args[0].meta["val"].dtype


def _moves(node):
    """Whether a call only moves or casts elements. The numbers of a value say which casts change no bit."""
    return node.target in _LAYOUT or _casts(node)


def _same_nans(tiles, readers):
    """Whether no reader can tell a NaN word that a cast to BF16 rewrites from the word of the panel."""
    return all(reader.target in _ANY_NAN for reader in readers) or not any(map(_rounds, _layout(tiles)))


def _one_nan(value):
    """Whether lanes that give every NaN as 0x7fc0 made all the words of a value, which no rounding rewrote since."""
    layout = _layout([value])
    made = [v for node in layout for v in node.all_input_nodes if v not in layout] if layout else [value]
    return all(v.target in _ONE_NAN for v in made) and not any(map(_rounds, layout))


def _alone(reader, tile, panel):
    """Whether a device call works on each row of an operand alone, whatever words the panel in its place holds.

    A call that is not named here does not.
    """
    if str(reader.target) == _PRODUCT:
        # Row i reads row i of the left codes and of the partial. A PACK and a product write only words that it admits.
        made = {0: _PACKS, 6: (_PRODUCT,)}
        return all(str(panel.target) in made.get(i, ()) for i, arg in enumerate(reader.args) if arg is tile)
    if reader.target == torch.ops.aten.mul.Tensor:  # the literal that restores a product
        return str(tile.target) == _PRODUCT and not isinstance(reader.args[1], torch.fx.Node)
    return reader.target in _LANES or str(reader.target) in _ROWS


def _padded(node, panel, rows, number, kept):
    """Return the device calls that the rows of panel below the first ones reach through node, or None.

    A device call that works on each row alone keeps them in the same rows, and the host crops them on every other
    path. None says that a value holds one. A panel that the program returns has the rows in kept.
    """
    reached, values, seen = [], [(node, node)], set()
    for value, tile in values:
        if (value, tile) in seen:
            continue
        seen.add((value, tile))
        low, high = number(tile)[rows:].aminmax()
        for user in value.users:
            if _moves(user):
                if ((low <= number(user)) & (number(user) <= high)).any():
                    values.append((user, tile))
            elif value is tile and _alone(user, tile, panel if tile is node else tile):
                reached.append(user)
                values.append((user, user))
            elif user.op != "output" or value is not tile or kept.get(tile, 32) > rows:
                return None
    return reached


def _replace(signature, old, new):
    """Let every reader of a call read another one. The signature names a call only when the program returns it."""
    returned = any(user.op == "output" for user in old.users)
    old.replace_all_uses_with(new)
    if returned:  # A search of the signature costs as much as the model has weights.
        signature.replace_all_uses(old.name, new.name)


def _numbers(values):
    """Return the producing panels met so far, and a function that numbers the elements of a value.

    Each element of each producing panel has a number of its own from 1. The padding of a tile gives 0. Each
    element of any other value has a negative number of its own, and so has each lane that a pad call named
    in values adds, since the model wrote it. The layout calls run on the numbers. A cast keeps them, except that
    a cast from FP32 to BF16 rounds: there only the lanes of a BF16 panel, which an earlier cast widened, and the
    padding of a tile keep theirs, and every other lane has a new number. A widened word that is no NaN rounds
    to itself.
    """
    numbered, panels = {}, []

    def other(node):
        shape = node.meta["val"].shape
        return -torch.arange(1, shape.numel() + 1).reshape(shape) - (len(numbered) << 32)

    def number(node):
        if node in numbered:
            return numbered[node]
        if _moves(node):
            args = torch.fx.node.map_arg(node.args, number)
            value = args[0].contiguous() if _casts(node) else node.target(*args, **node.kwargs)
            if node.name in values and node.target == torch.ops.aten.pad.default:
                value = torch.where(node.target(torch.ones_like(args[0]), args[1]) > 0, value, other(node))
            elif _casts(node) and node.meta["val"].dtype != node.args[0].meta["val"].dtype == torch.float32:
                narrow = torch.tensor([False] + [panel.meta["val"].dtype == torch.bfloat16 for panel in panels])
                kept = (value == 0) | narrow[(value.clamp(min=0) + 1023) // 1024]
                value = torch.where(kept, value, other(node))
        elif node.op == "call_function" and node.meta["val"].shape == (32, 32):
            # The padding of a transposed tile stays padding.
            kept = number(node.args[0]).t() != 0 if node.target == _TURN else True
            panels.append(node)
            value = (torch.arange(1024).reshape(32, 32) + 1024 * len(panels) - 1023) * kept
        else:
            value = other(node)
        numbered[node] = value
        return value

    return panels, number


def _layout(nodes):
    """Return the layout calls that make the given values, in program order."""
    found, pending = set(), list(nodes)
    while pending:
        node = pending.pop()
        if _moves(node) and node not in found:
            found.add(node)
            pending += node.all_input_nodes
    return sorted(found)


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
    blocks = [[(int(first[r, c]), below - r, right - c) for c, right in zip(columns, columns[1:])]
              for r, below in zip(rows, rows[1:])]
    read = [block[0] // 1024 for row in blocks for block in row]
    # A tile takes one box of each panel that it reads. Two boxes of one panel are a permutation, or two heads
    # that lie in one panel, and both stay on the host. That is a choice of cost.
    if len(set(read)) != len(read):
        return None
    spelled = torch.cat([torch.cat([lane + 32 * torch.arange(tall)[:, None] + torch.arange(wide)
                                    for lane, tall, wide in row], 1) for row in blocks])
    return blocks if torch.equal(spelled, first) else None


def _whole(blocks):
    """Whether a tile is one tile of its sources from its top left corner, so that no host call makes it."""
    return len(blocks) == len(blocks[0]) == 1 and not blocks[0][0][0] % 1024


def _stranded(nodes, dead, kept, number, own=()):
    """Whether the layout calls in nodes, once the readers in dead are gone, leave a value without a reader.

    Lowering drops a call that nothing reads. So each producing panel outside kept, and each layout value of
    a site outside own with lanes that no panel holds, keeps a reader.
    """
    def gone(node):
        # A layout call goes with its last reader.
        if node not in dead and _moves(node) and all(gone(user) for user in node.users):
            dead.add(node)
        return node in dead

    for node in reversed(nodes):
        if gone(node) and (node.name not in own and number(node).min() < 0 or any(
                arg.op == "call_function" and not _moves(arg) and arg.meta["val"].shape == (32, 32)
                and arg not in kept and all(gone(user) for user in arg.users) for arg in node.all_input_nodes)):
            return True
    return False


class _Plan(typing.NamedTuple):
    """How the calls of one lane site run on the panels that hold one operand."""
    slot: int  # the operand that lies on panels
    panels: list  # the panels that hold it, with one new call each
    others: list  # for each of them the other operand, a panel, or the (elements, blocks) of a tile to put together
    seconds: list  # the old tiles of the other operand
    results: list  # for each old call the blocks of the new results that hold its value
    prepared: list  # the layout calls that made the old operands
    cuts: bool  # whether the host cuts a tile for it


def _plan(owners, values, calls):
    """Decide whether one site's sums, products, or ReLUs run on the panels that hold an operand.

    The site cut its operands into tiles of its own. When each lane of one operand lies on a producing panel,
    and once, the site can run on those panels, whatever layout lies between. The other operand is the panel
    that already holds the same lanes, or it is put together from its tiles. Return None when a tile would be a
    permutation, when an operand comes after the first call, or when a value would lose its last reader.
    """
    own = owners[calls[0].name]
    panels, number = _numbers(values)
    operands = sum(isinstance(arg, torch.fx.Node) for arg in calls[0].args[:2])
    for slot in range(operands):
        firsts = [call.args[slot] for call in calls]
        held = torch.stack([number(node) for node in firsts]).reshape(-1)
        lanes = held[held > 0]
        if (any(_moves(node) for node in firsts) and held.min() >= 0 and len(lanes)
                and len(lanes.unique()) == len(lanes) and _same_nans(firsts, calls)):
            break
    else:
        return None
    seconds = [call.args[1 - slot] for call in calls] if operands == 2 else []
    used = ((lanes - 1) // 1024).unique().tolist()
    place = torch.zeros(1024 * len(panels) + 1, dtype=torch.long)
    place[lanes] = torch.nonzero(held > 0).reshape(-1) + 1  # for each panel lane, where it lies in the old tiles
    rank = torch.zeros(len(panels), dtype=torch.long)
    rank[used] = torch.arange(len(used))  # for each panel, which new call runs on it
    # For each lane of the old tiles, where it lies in the new results.
    back = torch.where(held > 0, 1024 * rank[(held - 1).clamp(min=0) // 1024] + (held - 1) % 1024 + 1, 0)
    results = [_blocks(tile) for tile in back.reshape(-1, 32, 32)]
    others = []
    if seconds:
        other = torch.stack([number(node) for node in seconds]).reshape(-1)
        for k in used:
            tile = place[1024 * k + 1:1024 * k + 1025].reshape(32, 32)
            wanted = other[tile[tile > 0] - 1]
            panel = panels[(int(wanted.max()) - 1) // 1024] if wanted.max() > 0 else None
            if panel is not None and torch.equal(wanted, number(panel)[tile > 0]):
                others.append(panel)
            else:  # The same elements on the same lanes are one tile.
                others.append(((tuple(wanted.tolist()), tuple((tile > 0).reshape(-1).tolist())), _blocks(tile)))
    gathered = [other for other in others if isinstance(other, tuple)]
    if (any(calls[0] < node for node in firsts + seconds)
            or any(blocks is None for blocks in results) or any(blocks is None for _, blocks in gathered)):
        return None
    kept = [panels[k] for k in used] + [other for other in others if not isinstance(other, tuple)]
    if _stranded(_layout(firsts if gathered else firsts + seconds), set(calls), kept, number, own):
        return None
    cuts = not all(map(_whole, results + [blocks for _, blocks in gathered]))
    return _Plan(slot, [panels[k] for k in used], others, seconds, results, _layout(firsts + seconds), cuts)


def _retile(graph, signature, owners, calls, plan, start):
    """Run one site's calls on the panels of its plan.

    Each call moves next to the panel that feeds it, so no host step stays between them. Each old result is
    put together from the new ones, so every reader keeps its value.
    """
    aten, own, made = torch.ops.aten, owners[calls[0].name], []

    def call(target, *args):
        node = graph.call_function(target, args)
        node.meta = dict(calls[0].meta, val=target(*torch.fx.node.map_arg(args, lambda n: n.meta["val"])))
        made.append(node)
        return node

    def gather(blocks, sources):
        # A site crops the padding of its tiles, so the top left box of a tile is that tile.
        if _whole(blocks):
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
        for panel, other in zip(plan.panels, plan.others or [()] * len(plan.panels)):
            if isinstance(other, tuple) and other:
                key, blocks = other
                other = shared.get(key) or shared.setdefault(key, gather(blocks, plan.seconds))
            args = (panel, *([other] if plan.others else []))[::-1 if plan.slot else 1]
            fresh.append(graph.call_function(calls[0].target, (*args, *calls[0].args[len(args):])))
            fresh[-1].meta = dict(calls[0].meta)
        results = [gather(blocks, fresh) for blocks in plan.results]
    gone = {old.name for old in calls}
    for old, node in zip(calls, results):
        _replace(signature, old, node)
        graph.erase_node(old)
    for node in reversed(plan.prepared):
        if owners[node.name] is own and not node.users:
            gone.add(node.name)
            graph.erase_node(node)
    own[:] = [name for name in own if name not in gone] + [node.name for node in fresh + made]
    owners.update({node.name: own for node in fresh + made})
    # Lowering launches the device calls that follow each other. So each new call follows its panel, and the
    # layout that the host still owes it comes as early as its operands exist.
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


def _sink_pooled(graph, owners):
    """Make each tile of a pooled convolution just before the first maximum that reads it, so that few are held."""
    pooled, names = set(), {}
    for node in reversed(list(graph.nodes)):
        if (node.op == "call_function" and not _moves(node) and node.users and node.target != _LARGEST
                and all(user.target == _LARGEST or user in pooled for user in node.users)):
            names.setdefault((id(owners[node.name]), node.target), []).append(node.name)
            min(node.users).prepend(node)
            pooled.add(node)
    # Decomposition numbers the calls of one target in their order, so they take their names again in the new one.
    ordered = [(node, names[id(owners[node.name]), node.target]) for node in graph.nodes if node in pooled]
    for node, left in ordered:
        node.name = left.pop()


def panelize(program, origins, shape=None):
    """Move each PACK and ReLU onto its panels, and let each sum, product, and ReLU run on the panels before it.

    Run after the reload walk has checked the slices, zeros, and bias. The
    original and distributed graphs have the same user arguments and results. A shape says that the program returns
    the panels of one result of that shape.
    Return where each element of a value that no longer has a join is on its panels, for check_sites.
    """
    def host(cut):
        # Count the host calls that a copy of the graph keeps, and name the sites for which the host cuts tiles.
        graph, sites = copy.deepcopy(program.graph), {site: list(calls) for site, calls in origins.items()}
        _, cutting = _panelize(graph, copy.deepcopy(program.graph_signature), sites, cut, shape)
        return sum(node.op == "call_function" and node.target not in _LANES for node in graph.nodes), cutting

    # The host cuts tiles for a lane site only when it gets no more calls for it in the whole program.
    more, cutting = host(True)
    less = host(False)[0] if cutting else more
    if more > less:
        warnings.warn(f"sites {cutting} keep their tiles, since on the panels before them the host would make "
                      f"{more} calls for {less}")
    joined, _ = _panelize(program.graph, program.graph_signature, origins, more <= less, shape)
    program.graph_module.recompile()
    return joined


def _panelize(graph, signature, origins, cut, shape):
    """Rewrite one graph for panelize, and name the lane sites for which the host cuts tiles. cut allows them."""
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
        _replace(signature, node, source)
        for dead in (node, inner):
            if not dead.users:
                owners[dead.name].remove(dead.name)
                graph.erase_node(dead)

    for node in list(graph.nodes):
        # A BF16 value that one site widens to FP32 and the next rounds again needs neither cast when its words hold
        # no NaN but 0x7fc0, the word that the reference rounding writes. A torch cast alone can write 0xffff.
        if (node.target == aten._to_copy.default and node.meta["val"].dtype == torch.bfloat16
                and (inner := node.args[0]).target == node.target and inner.meta["val"].dtype == torch.float32
                and _one_nan(inner.args[0])):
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
    names, cutting = {id(calls): site for site, calls in origins.items()}, []
    for site, calls in lanes.items():
        plan = _plan(owners, values, calls)
        if plan and plan.cuts:
            cutting.append(names[site])
        # A plan that cuts no tile gives the host no call, so it needs no comparison.
        if plan and (cut or not plan.cuts):
            _retile(graph, signature, owners, calls, plan, start)
    # A tile that is one whole producing panel is that panel, whoever reads it. So is a tile of its first rows over
    # padding, when no value holds what the panel has below them. That only takes calls away.
    panels, number = _numbers(values)
    # The rows of each returned panel that the result keeps, the most where one is returned twice.
    returned = graph.output_node().args[0] if shape else ()
    kept = {node: math.prod(shape[:-1]) - i // -(-shape[-1] // 32) * 32 for i, node in reversed([*enumerate(returned)])}
    for node in list(graph.nodes):
        if _moves(node) and node.meta["val"].shape == (32, 32) and (first := int(number(node)[0, 0])) > 0:
            panel, tile = panels[(first - 1) // 1024], number(node)
            whole, rows = torch.equal(tile, number(panel)), int((tile[:, 0] > 0).sum())
            if (torch.equal(tile, number(panel) * (torch.arange(32)[:, None] < rows))
                    and node.meta["val"].dtype == panel.meta["val"].dtype and _same_nans([node], node.users)
                    and (reached := [] if whole else _padded(node, panel, rows, number, kept)) is not None
                    and not _stranded(_layout([node]), {node}, [panel], number)):
                _replace(signature, node, panel)
                for reader in reached:  # The reference checks the domain of the real rows.
                    reader.meta["real_rows"] = min(rows, reader.meta.get("real_rows", rows))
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
    layouts, repeated, chains, signs, whole, (_, number) = {}, {}, {}, {}, {}, _numbers(values)
    for node in graph.nodes:
        if node.target == _PEAK:  # The calls of one chain share one list.
            chains[node] = chains[node.args[1]] if len(node.args) > 1 else []
            chains[node].append(node.args[0])
    for chain in {id(chain): chain for chain in chains.values()}.values():
        content = b"".join(number(tile).contiguous().numpy().tobytes() for tile in chain)
        sign = signs.setdefault(content, len(signs))
        whole.update((node, sign) for tile in chain for node in (tile, *tile.all_input_nodes))
    for node in list(graph.nodes):
        if (node.target == aten.slice.Tensor and len(node.args) == 4 and node.args[1] == 0
                and 0 <= node.args[2] < node.args[3] <= node.args[0].meta["val"].shape[0]):
            # Rows of tiles that hold the same lanes of one source and the same padding are taken once, for example one
            # row for all rows, or a key that heads share. Lowering merges equal exponent calls, and an image runs a
            # chain straight, so rows that an exponent reads are taken once only when their whole chains are equal.
            source, _, first, stop = node.args
            rows = number(source)[first:stop].numpy().tobytes()
            same = repeated.setdefault((source, rows, whole.get(node)), first)
            node.args = (source, 0, same, same + stop - first)
        # Lowering shares equal layout calls, for example when two lanes split one operand.
        if node.target in (aten.reshape.default, aten.expand.default, aten.pad.default, aten.slice.Tensor):
            shared = layouts.setdefault((node.target, str(node.args), str(node.kwargs)), node)
            if shared is not node and len(owners[node.name]) > 1:
                _replace(signature, node, shared)
                owners[node.name].remove(node.name)
                graph.erase_node(node)
    for node in list(graph.nodes):
        # Lowering cancels a reshape that the next one undoes, so no host region can return it.
        if node.target == aten.reshape.default:
            cancel(node)
    _sink_pooled(graph, owners)
    graph.lint()
    calls = [n.name for n in graph.nodes if n.op == "call_function"]
    if (any(not names and id(names) not in joined for names in origins.values())
            or sorted(calls) != sorted(name for names in origins.values() for name in names)):
        raise ValueError("each source site must keep its own calls")
    return {site: joined[id(calls)] for site, calls in origins.items() if id(calls) in joined}, cutting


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
