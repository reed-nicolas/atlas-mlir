"""Fixed reset and continuation graphs for counted MXU1 publications."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

from merlin.compiler.semantic.allocation_types import AllocationResult, CandidateGraph, Value
from merlin.compiler.semantic.rules import AddressConstraint, RuleProgram, generate_rules
from merlin.compiler.semantic.search.allocation import allocate, check_assignment, topological_orders

from .binding import (AtlasNativeBinding, _bf16_tile_request, _check_bf16_selection,
                      _mxu1_cap448_request, _mxu1_cap448_selection)


@dataclass(frozen=True)
class TileSelection:
    rules: RuleProgram
    graph: CandidateGraph
    allocation: AllocationResult
    check_fingerprint: str
    status = "selected"


class MXU1Tiles:
    """Map only a single admitted MXU1 tile. Merlin owns eligibility and placement."""

    def select(self, body, *, limits=None):
        if limits is not None:
            raise ValueError("fixed MXU1 tiles require the default allocation budget")
        return self._checked(body, None)

    def replay(self, body, selected):
        checked = self._checked(body, selected.allocation)
        if checked.graph != selected.graph or checked.rules != selected.rules:
            raise ValueError("counted tile graph differs from source")
        return checked.check_fingerprint

    @staticmethod
    def _checked(body, retained):
        epilogue = (body.nodes[-1].op == 'mul_bf16_zero' and _bf16_tile_request(body)
                    and len(body.nodes) == 3 and body.nodes[-1].inputs == tuple(n.id for n in body.nodes[:-1]))
        if (not epilogue and not _mxu1_cap448_request(body)) or sum(n.effect == "pure" for n in body.nodes) != 1:
            raise ValueError("expected a single admitted MXU1 contraction")
        profile = AtlasNativeBinding.profile()
        rules = generate_rules(body, profile.descriptors)
        values, names = [], []

        def add(node, name, *children):
            (symbol, row), = ((key, row) for key, row in rules.symbols.items()
                              if row.get('source_node') == node.id
                              and row['kind'] == ('instruction' if name else 'input')
                              and row.get('descriptor', {}).get('name') == name)
            index = len(values)
            if name:
                d = row['descriptor']
                if [values[c].storage for c in children] != d['input_storages']:
                    raise ValueError("MXU1 tile operand storage differs from its descriptor")
                value = Value(index, symbol, d['output_storage'], d['extent'], children, node.id,
                              'instruction', tuple(AddressConstraint(**r) for r in d['validity']),
                              tuple(d['input_read_offsets']), d['completion_offset'], tuple(d['in_place_inputs']),
                              value_preserving_copy=d.get('value_preserving_copy', False))
            else:
                value = Value(index, symbol, dict(body.input_storages)[node.id], row['extent'], (), node.id,
                              'input', preserve_input=row.get('preserve_input', True))
            values.append(value)
            names.append(name)
            return index

        *inputs, result = body.nodes
        loaded = [add(node, 'atlas.load_bf16_tile' if node.type.dtype == 'bf16' else 'atlas.load_fp8_tile',
                      add(node, None)) for node in inputs]
        operation = 'reset' if result.op == 'matmul' else 'accumulate'
        product = add(result, 'atlas.vpu_mul_bf16_zero_tile' if epilogue else f'atlas.mxu1_cap448_{operation}_tile', *loaded)
        store = add(result, 'atlas.store_bf16_tile' if epilogue else 'atlas.store_bf16_mxu1_cap448_tile', product)
        graph = CandidateGraph(tuple(values), (store,))
        order = next(topological_orders(graph, limit=1))
        allocation = allocate(graph, order, profile.banks) if retained is None else retained
        if allocation.status != 'feasible' or allocation.order != order:
            raise ValueError(f"invalid MXU1 allocation: {allocation.reason}")
        valid, reason = check_assignment(graph, order, allocation.addresses, profile.banks)
        if not valid:
            raise ValueError(reason)
        slots = allocation.addresses
        keys = tuple(node.id for node in inputs)
        addresses = tuple(slots[v.id] for v in values if v.kind == 'input')
        if epilogue:
            _check_bf16_selection(graph, order, names, slots, keys, addresses, (slots[store],))
        else:
            _mxu1_cap448_selection(graph, names, slots, body, keys, addresses, slots[store])
        evidence = [body.digest(), profile.digest(), asdict(graph), asdict(allocation)]
        digest = sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
        return TileSelection(rules, graph, allocation, digest)
