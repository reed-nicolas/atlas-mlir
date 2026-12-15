"""Fixed reset and continuation graphs for counted MXU1 publication tests."""
from dataclasses import asdict
from hashlib import sha256
import json
from types import SimpleNamespace

from merlin.compiler.semantic.allocation_types import CandidateGraph, Value
from merlin.compiler.semantic.rules import AddressConstraint, generate_rules
from merlin.compiler.semantic.search.allocation import allocate, topological_orders

from atlas_mlir_native.binding import AtlasNativeBinding, _mxu1_cap448_request, _mxu1_cap448_selection


class MXU1Tiles:
    def select(self, body, *, limits=None):
        assert limits is None and _mxu1_cap448_request(body)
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
                assert [values[c].storage for c in children] == d['input_storages']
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
        product = add(result, f'atlas.mxu1_cap448_{operation}_tile', *loaded)
        store = add(result, 'atlas.store_bf16_mxu1_cap448_tile', product)
        graph = CandidateGraph(tuple(values), (store,))
        order = next(topological_orders(graph, limit=1))
        allocation = allocate(graph, order, profile.banks)
        assert allocation.status == 'feasible', allocation
        slots = allocation.addresses
        _mxu1_cap448_selection(graph, names, slots, body, [node.id for node in inputs],
                               [slots[v.id] for v in values if v.kind == 'input'], slots[store])
        evidence = [body.digest(), profile.digest(), asdict(graph), asdict(allocation)]
        digest = sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
        return SimpleNamespace(status='selected', rules=rules, graph=graph, allocation=allocation,
                               check_fingerprint=digest)
