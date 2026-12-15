"""One image per region: fragments proved alone, joined by concatenation behind one gate.

Every fragment but the last compiles with `atlas.fallthrough_exit`, so its exit
jumps to the word after its image. The gate compiles and proves every fragment
again from the source its linked call lowers to, so the receipt and bound it uses
belong to the exact bytes it joins. It admits the joined bytes only when every
join condition holds and refuses the region otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile

ECALL = 0x00000073


class Refused(ValueError):
    """A region the gate does not admit."""


@dataclass(frozen=True)
class Fragment:
    work: Path
    image: bytes
    receipt: str
    member: str = ''


@dataclass(frozen=True)
class Region:
    image: bytes
    instruction_bound: int
    launch_instruction_bound: int


def fragment(source, out, *, last, design, geometry, binaries):
    """Compile and prove one fragment, in fallthrough form unless it ends the region."""
    from . import vpu_image

    out = Path(out)
    image, _, _ = vpu_image.compile_virtual(source if last else _fallthrough(source), design, geometry, binaries, out)
    return Fragment(out, bytes(image), _proved(out, binaries))


def _fallthrough(source):
    source, count = re.subn(r'(func\.func @[\w.$]+\([^)]*\)[^{]*?attributes \{)',
                            r'\1atlas.fallthrough_exit, ', source, count=1)
    if count != 1:
        raise Refused('fragment source has no function attributes')
    return source


def _calls(deployment, program):
    """deployment.json calls, checked one to one against the linked program's regions."""
    if not hasattr(program, 'manifest') or not hasattr(program, 'adapter'):
        raise Refused('region streams need a linked MixedProgram with typed SSA ports')
    calls, regions = deployment.get('calls'), program.manifest['regions']
    if not isinstance(calls, list) or len(calls) != len(regions) or any(
            not isinstance(call, dict) or type(call.get('context_index')) is not int
            or call['context_index'] != index
            or call.get('placement') != {'device': 'accelerator', 'host': 'host'}.get(region['target'])
            for index, (call, region) in enumerate(zip(calls, regions))):
        raise Refused('deployment calls differ from the linked program regions')
    return calls, regions


def _operations(manifest, call):
    """The linked operations of `call` as [key, implementation] pairs."""
    implementations = {row['key']: row['op'] for row in manifest['instructions']}
    return [[key, implementations.get(key)] for key in manifest['regions'][call]['operations']]


def _cast_source(row, operand, result):
    from merlin.compiler.semantic.target_binding import NativeCompilationError
    from . import exact_float_device as exact, float_virtual

    src, dst, _ = row.cast
    start, end = operand
    first, stop = result
    count = (end - start) // exact.DTYPE_WIDTHS[src]
    if stop - first != count * exact.DTYPE_WIDTHS[dst]:
        raise Refused(f'{row.name} needs the same element count in {src} and {dst} slots')
    if count >= exact.MAX_SOURCE_ELEMENTS:
        raise Refused(f'{row.name} exceeds the exact-float source limit with {count} elements')
    try:
        plan = exact.prepare_source_plan(exact.cast_request(row, count), io_memory_base=start)
        if count <= exact.max_leaf_elements(plan):
            return float_virtual.virtual_program(plan, cast_output=first)
    except (ValueError, NativeCompilationError) as error:
        raise Refused(f'{row.name} stream refused: {error}') from error
    raise Refused(f'{row.name} needs multiple slices for {count} elements')


def _check_count(implementation, row, operands, results):
    if len(operands) != len(row.inputs) or len(results) != 1:
        expected = '1 operand' if len(row.inputs) == 1 else f'{len(row.inputs)} operands'
        raise Refused(f'{implementation} needs {expected} and 1 result, '
                      f'got {len(operands)} and {len(results)}')


def stream_lowering(implementation):
    """The stream builder for a linked pointwise sequence or typed cast, or None."""
    from .families import vpu_family
    from .native_support import TILE_BYTES
    from .vpu_image import stream_source

    row = vpu_family(implementation) if isinstance(implementation, str) else None
    if row is None or row.plan or not (row.sequence or row.cast):
        return None

    def build(operands, results, geometry):
        _check_count(implementation, row, operands, results)
        if any(not 0 <= low < high <= 1 << 32 or low % TILE_BYTES or high % TILE_BYTES
               for low, high in (*operands, *results)):
            raise Refused(f'{implementation} needs aligned whole {TILE_BYTES}-byte slots')
        if row.cast:
            return _cast_source(row, operands[0], results[0])
        first, end = results[0]
        tiles = (end - first) // TILE_BYTES
        if any(high - low != end - first for low, high in operands):
            raise Refused(f'{implementation} needs equal BF16 spans without broadcasting')
        slots = ([dict(address=low + t * TILE_BYTES) for t in range(tiles) for low, _ in operands],
                 [dict(address=first + t * TILE_BYTES) for t in range(tiles)])
        return stream_source(row, tiles, geometry, slots)[0]
    return build


def _check_ports(program, key, implementation, claims, operands, results):
    from merlin.runtime.abi import Param
    from .families import vpu_family
    from .mixed_authored import vpu_operand_maps
    from .vpu_image import TILE

    adapter = program.adapter
    op = getattr(adapter, 'nodes', {}).get(key)
    match = getattr(adapter, 'vpu_matches', {}).get(op)
    if (not match or match[0] is not vpu_family(implementation) or claims.get('family') != match[0].name
            or claims.get('source_sites') != [site.data for site in op.attributes['prov.original_sites']]):
        raise Refused(f'{key} has no matching typed source for {implementation}')
    row, chain = match
    if 'source_literal' in claims or adapter.vpu_literal(op) is not None:
        raise Refused(f'{key} cannot bind a source literal')
    _check_count(implementation, row, operands, results)
    shape = op.results[0].type.get_shape()
    identity = (tuple(range(len(shape))),) * len(row.inputs)
    maps = vpu_operand_maps(row, chain[0])
    feature = None
    if maps != identity or 'source_operand_maps' in claims:
        if (not maps or maps == identity or row.cast or len(maps) != 2 or len(shape) < 2
                or shape[-1] != TILE // 2 or any(axes[-1] != len(shape) - 1 for axes in maps)
                or json.dumps(claims.get('source_operand_maps')) != json.dumps(maps)):
            raise Refused(f'{key} needs identity or authenticated feature operand maps')
        feature, = (i for i, axes in enumerate(maps) if axes != identity[i])
    for ports, values in ((operands, chain[0].inputs), (results, op.results)):
        if len(ports) != len(values):
            raise Refused(f'{key} port count differs from its typed source')
        for (slot, (first, end)), value in zip(ports, values):
            if adapter.slots.get(slot) is not value:
                raise Refused(f'{key} slot {slot} differs from its typed source')
            if any(slot in program.manifest.get(views, {}) for views in ('affine_views', 'dense_views')):
                raise Refused(f'{key} cannot bind forwarded view {slot}')
            if not row.cast and str(value.type.element_type) != 'bf16':
                raise Refused(f'{key} slot {slot} needs BF16 elements')
            size = Param(slot, str(value.type.element_type), value.type.get_shape()).nbytes
            if end - first != size:
                raise Refused(f'{key} slot {slot} needs {size} logical bytes, got {end - first}')
    return feature


def _source(program, claims, operands, results, geometry):
    """The virtual source of `call`'s only linked operation at these slot spans, from `stream_lowering`."""
    call = claims['context_index']
    operations = _operations(program.manifest, call)
    build = stream_lowering(operations[0][1]) if len(operations) == 1 else None
    if build is None:
        raise Refused(f'call {call} operations {operations} have no lowering. '
                      'Only BF16 pointwise sequences and full-domain casts have region streams. '
                      'FP32 scalar rows need typed operand maps and status binding')
    feature = _check_ports(program, *operations[0], claims, operands, results)
    if feature is not None:
        from .families import vpu_family
        from .native_support import TILE_BYTES
        from .vpu_image import stream_program

        first, end = results[0][1]
        if (any(not 0 <= low < high <= 1 << 32 or low % TILE_BYTES for _, (low, high) in (*operands, *results))
                or end % TILE_BYTES or operands[feature][1][1] - operands[feature][1][0] != TILE_BYTES // 2):
            raise Refused('feature stream needs aligned whole output tiles and a half-tile feature')
        return stream_program(vpu_family(operations[0][1]), (end - first) // TILE_BYTES,
                              [low for _, (low, _) in operands], TILE_BYTES, first, feature=feature)
    return build([span for _, span in operands], [span for _, span in results], geometry)


def _span(slot, span):
    if (not isinstance(span, (tuple, list)) or len(span) != 2 or any(type(value) is not int for value in span)
            or span[0] >= span[1]):
        raise Refused(f'slot {slot} needs a nonempty integer DRAM span, not {span!r}')
    return tuple(span)


def lower(deployment, program, call, plan, out, *, last, design, geometry, binaries):
    """Compile deployment call `call` of the linked MixedProgram as a fragment at its planned slots.

    The source is `stream_lowering` of the call's one linked implementation, given
    the (first, end) span of each operand and result slot in the program's order.
    The fragment records the call, its operations, these spans, and whether it ends
    the region in its compile directory, where the gate reads them.
    """
    calls, regions = _calls(deployment, program)
    if type(call) is not int or not 0 <= call < len(calls) or calls[call]['placement'] != 'accelerator':
        raise Refused(f'call {call!r} is not an accelerator call of the linked program')
    operands, results = ([(slot, _span(slot, plan.get(slot))) for slot in regions[call][key]]
                         for key in ('inputs', 'outputs'))
    piece = fragment(_source(program, calls[call], operands, results, geometry), out, last=last,
                     design=design, geometry=geometry, binaries=binaries)
    member = json.dumps(dict(call=call, last=last, operations=_operations(program.manifest, call),
                             operands=[(slot, *span) for slot, span in operands],
                             results=[(slot, *span) for slot, span in results]), sort_keys=True)
    (piece.work / 'member.json').write_text(member)
    return Fragment(piece.work, piece.image, piece.receipt, member)


def _proved(work, binaries):
    """The receipt of the image in `work`, from its proofs and its proved bound."""
    from .device_image import prove_instruction_budget

    try:
        emit = Path(binaries).resolve() / 'atlas-emit'
        receipt = json.loads(subprocess.check_output([emit, '--fragment-receipt', 'machine.mlir'], cwd=work,
                                                     text=True, stderr=subprocess.PIPE))
        prove_instruction_budget(work, binaries)
    except (subprocess.CalledProcessError, ValueError) as error:
        raise Refused(f'fragment in {work} fails its proofs: {getattr(error, "stderr", None) or error}') from error
    receipt['instruction_bound'] = json.loads((work / 'instruction_bound.json').read_text())['instruction_bound']
    return json.dumps(receipt, sort_keys=True)


def _merge(spans):
    merged = []
    for first, end in sorted(tuple(span) for span in spans):
        if merged and first <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([first, end])
    return merged


def _uncovered(spans, cover):
    cover = _merge(cover)
    for first, end in _merge(spans):
        for low, high in cover:
            if low <= first < high:
                first = high
        if first < end:
            return first
    return None


def _overlap(spans, others):
    for first, end in _merge(spans):
        for low, high in _merge(others):
            if first < high and low < end:
                return max(first, low)
    return None


def _members(fragments, deployment, program, geometry):
    """Each fragment's call and slots from its compile directory, with the fragment producing each operand.

    The producer of an operand is the latest earlier call of the linked program that
    writes it. An operand no fragment produces is a region input. Each record also
    carries the source that `stream_lowering` gives for its call at its spans.
    """
    calls, regions = _calls(deployment, program)
    bound = {*program.manifest['inputs'], *program.manifest['bindings']}
    records, positions = [], {}
    for index, piece in enumerate(fragments):
        path = Path(piece.work) / 'member.json'
        if not piece.member or not path.is_file() or path.read_text() != piece.member:
            raise Refused(f'fragment {index} has no record of the call it was lowered from')
        record = json.loads(piece.member)
        call = record['call']
        if type(call) is not int or not 0 <= call < len(calls) or calls[call]['placement'] != 'accelerator':
            raise Refused(f'fragment {index} was lowered from {call!r}, which is not an accelerator call')
        if ([row[0] for row in record['operands']] != regions[call]['inputs']
                or [row[0] for row in record['results']] != regions[call]['outputs']):
            raise Refused(f'fragment {index} was lowered with slots that differ from call {call}')
        if type(record.get('last')) is not bool:
            raise Refused(f'fragment {index} does not record whether it ends the region')
        if record['operations'] != _operations(program.manifest, call):
            raise Refused(f"fragment {index} was lowered from operations {record['operations']}, not those of "
                          f'call {call}')
        if positions and call <= max(positions):
            raise Refused(f'fragment {index} lowers call {call}, out of the Merlin dispatch order')
        if positions and any(r['target'] == 'host' for r in regions[max(positions) + 1:call]):
            raise Refused(f'fragment {index} crosses a host call')
        if positions and call != max(positions) + 1:
            raise Refused(f'fragment {index} skips a device call')
        positions[call] = index
        operands = [(slot, _span(slot, span)) for slot, *span in record['operands']]
        results = [(slot, _span(slot, span)) for slot, *span in record['results']]
        source = _source(program, calls[call], operands, results, geometry)
        records.append(dict(operands=operands, results=dict(results), call=call, last=record['last'], source=source))
    ports, inputs = [], {}
    for index, record in enumerate(records):
        reads = []
        for slot, span in record['operands']:
            writer = max((j for j in range(record['call']) if slot in regions[j]['outputs']), default=None)
            if writer in positions:
                producer = positions[writer]
                if span != records[producer]['results'][slot]:
                    raise Refused(f'fragment {index} reads {slot} at {span}, not where producer fragment '
                                  f'{producer} writes it')
            elif writer is None and slot not in bound:
                raise Refused(f'call {record["call"]} reads {slot}, which no call writes and the program does not bind')
            else:
                producer = None
                if inputs.setdefault(slot, span) != span:
                    raise Refused(f'fragment {index} reads region input {slot} at {span}, not {inputs[slot]}')
            reads.append((slot, span, producer))
        ports.append(reads)
    return records, ports, inputs


def _plan(receipts, inputs, ports, window):
    """Region inputs and output windows as one buffer contract, read in the program's order."""
    from .native_support import TILE_BYTES
    from .region_composition import DeviceBuffer, VirtualStage, _contract

    buffers = [DeviceBuffer(f'input {slot}', first, max(TILE_BYTES, end - first), 'region input')
               for slot, (first, end) in inputs.items()]
    stages = []
    for index, receipt in enumerate(receipts):
        if len(receipt['output']) != 1:
            raise Refused(f'fragment {index} declares no output window')
        (start, stop), = receipt['output']
        buffers.append(DeviceBuffer(f'fragment {index}', start, stop - start, 'fragment output'))
        reads = tuple(f'input {slot}' if producer is None else f'fragment {producer}'
                      for slot, _, producer in ports[index])
        stages.append(VirtualStage(f'fragment {index}', '', reads, (f'fragment {index}',)))
    try:
        _contract(stages, buffers, [f'input {slot}' for slot in inputs], [stage.name for stage in stages],
                  window[1], window[0])
    except ValueError as error:
        raise Refused(f'region plan refused: {error}') from error


def admit(image, fragments, *, deployment, program, parameters, window, cap, design, geometry, binaries):
    """The region when `image` joins `fragments` under every join condition.

    Each fragment carries the call of the linked program it was lowered from, its
    operations, and the DRAM spans of its slots (`lower`). The gate compiles and
    proves `stream_lowering` of that call at those spans in its own directory and
    requires the fragment's image and receipt to equal what that gives, so nothing
    else in the fragment's compile directory is trusted. Operands no fragment
    produces are immutable region inputs. Region inputs and fragment outputs lie in
    the DRAM `window` (base, bytes).
    """
    if not fragments:
        raise Refused('a region needs a fragment')
    records, ports, inputs = _members(fragments, deployment, program, geometry)
    return _admit(records, ports, inputs, parameters, window, cap, design, geometry, binaries,
                  image=image, fragments=fragments)


def _admit(records, ports, inputs, parameters, window, cap, design, geometry, binaries, *, image=None, fragments=None):
    from .limits import functional_instruction_limit
    from .soc import SOC
    from .vpu_image import _tool_module

    receipts = []
    with tempfile.TemporaryDirectory(prefix='region-gate-') as scratch:
        compiled = [fragment(record['source'], Path(scratch) / str(index), last=record['last'], design=design,
                             geometry=geometry, binaries=binaries) for index, record in enumerate(records)]
    if fragments is None:
        fragments = compiled
        image = b''.join(piece.image for piece in fragments)
    for index, (piece, own) in enumerate(zip(fragments, compiled, strict=True)):
        if piece.image != own.image:
            raise Refused(f"fragment {index} is not the image of call {records[index]['call']} at its recorded slots")
        if piece.receipt != own.receipt:
            raise Refused(f'fragment {index} receipt differs from its proofs')
        receipt, last = json.loads(own.receipt), index == len(fragments) - 1
        receipts.append(receipt)
        if sha256(own.image).hexdigest() != receipt['image_sha256'] or len(own.image) != 4 * receipt['word_count']:
            raise Refused(f'fragment {index} differs from its proved image')
        if receipt['premises']:
            raise Refused(f"fragment {index} timing proof assumes {', '.join(receipt['premises'])}, "
                          'which a region does not discharge')
        if receipt['resident_overwritten']:
            raise Refused(f"fragment {index} may write pinned VMEM {receipt['resident_overwritten'][0]} before reading it")
        if receipt['unmarked_exits']:
            raise Refused(f"fragment {index} has {receipt['unmarked_exits']} exits that neither fall through nor complete")
        if receipt['entry_arguments']:
            raise Refused(f'fragment {index} takes entry arguments, which only a launch sets')
        if not receipt['entry_dma_base_zero']:
            raise Refused(f'fragment {index} does not set its DMA base at entry')
        ecalls = sum(word == ECALL for (word,) in struct.iter_unpack('<I', piece.image))
        if not last and (receipt['fallthrough_exits'] != 1 or receipt['halts'] or receipt['completions'] or ecalls):
            raise Refused(f'fragment {index} does not fall through to the next fragment')
        if last and (receipt['fallthrough_exits'] or receipt['halts'] != 1 or receipt['completions'] != 1
                     or ecalls != 1):
            raise Refused(f'fragment {index} does not complete the region')
    if image != b''.join(piece.image for piece in fragments):
        raise Refused('joined bytes differ from the proved fragments')
    if len(image) > min(geometry.imem_bytes, SOC.memory_region("atlas_imem").capacity_bytes):
        raise Refused(f'region has {len(image) // 4} words, over instruction memory')
    bound = sum(receipt['instruction_bound'] for receipt in receipts)
    if type(cap) is not int or cap <= 0:
        raise Refused('region requires a positive instruction cap')
    cap = min(cap, functional_instruction_limit())
    if bound + 2 > cap:
        raise Refused(f'region bound {bound + 2} exceeds {cap}')
    _plan(receipts, inputs, ports, window)
    protected = _merge([*inputs.values(), *parameters])
    for index, receipt in enumerate(receipts):
        if (at := _overlap(receipt['stores'], protected)) is not None:
            raise Refused(f'fragment {index} may store to region input or parameter byte {at:#x}')
        if (at := _uncovered(receipt['stores'], receipt['output'])) is not None:
            raise Refused(f'fragment {index} may store outside its output at byte {at:#x}')
        for slot, span in records[index]['results'].items():
            if (at := _uncovered([span], receipt['written'])) is not None:
                raise Refused(f'fragment {index} does not always write byte {at:#x} of its result {slot}')
        spans = [span for _, span, _ in ports[index]]
        if (at := _uncovered(receipt['loads'], [*spans, *protected, *receipt['output']])) is not None:
            raise Refused(f'fragment {index} reads byte {at:#x} outside its bound ports and region inputs')
    for index, receipt in enumerate(receipts):
        for span in receipt['resident_vmem']:
            source = next((j for j in range(index - 1, -1, -1)
                           if _uncovered([span], receipts[j]['initialized_vmem']) is None), None)
            if source is None:
                raise Refused(f'fragment {index} reads pinned VMEM {span} that no earlier fragment initializes')
            for j in range(source + 1, index):
                if _overlap([span], receipts[j]['vmem_writes']) is not None:
                    raise Refused(f'fragment {j} may write pinned VMEM {span} that fragment {index} reads')
    ring = _tool_module('check_dma_ring').check_binary(image)
    if ring['status'] != 'PASS':
        raise Refused(f"DMA ring order fails at word {ring['word']}: {ring['reason']}")
    if late := _tool_module('check_delay_floors').check_image(design, image):
        raise Refused(f'delay floor violation: {late[0]}')
    return Region(image, bound, bound + 2)


def link(fragments, **gate):
    """The region image that concatenates `fragments`, admitted by `admit`."""
    return admit(b''.join(piece.image for piece in fragments), fragments, **gate)
