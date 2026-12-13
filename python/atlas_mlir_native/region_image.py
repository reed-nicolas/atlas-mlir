"""One image per region: fragments proved alone, joined by concatenation behind one gate.

Every fragment but the last compiles with `atlas.fallthrough_exit`, so its exit
jumps to the word after its image. The gate proves every fragment again from its
compile directory, so the receipt and bound it uses belong to the exact bytes it
joins. It admits the joined bytes only when every join condition holds and
refuses the region otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import subprocess

ECALL = 0x00000073


class Refused(ValueError):
    """A region the gate does not admit."""


@dataclass(frozen=True)
class Fragment:
    work: Path
    image: bytes
    receipt: str


@dataclass(frozen=True)
class Region:
    image: bytes
    instruction_bound: int
    launch_instruction_bound: int


def fragment(source, out, *, last, design, geometry, binaries):
    """Compile and prove one fragment, in fallthrough form unless it ends the region."""
    from . import vpu_image

    if not last:
        source, count = re.subn(r'(func\.func @[\w.$]+\([^)]*\)[^{]*?attributes \{)',
                                r'\1atlas.fallthrough_exit, ', source, count=1)
        if count != 1:
            raise Refused('fragment source has no function attributes')
    out = Path(out)
    image, _, _ = vpu_image.compile_virtual(source, design, geometry, binaries, out)
    return Fragment(out, bytes(image), _proved(out, binaries))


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


def admit(image, fragments, *, inputs, parameters, cap, design, geometry, binaries):
    """The region when `image` joins `fragments` under every join condition."""
    from .vpu_image import _tool_module

    if not fragments:
        raise Refused('a region needs a fragment')
    receipts = []
    for index, piece in enumerate(fragments):
        proved = _proved(Path(piece.work), binaries)
        if piece.receipt != proved:
            raise Refused(f'fragment {index} receipt differs from its proofs')
        receipt, last = json.loads(proved), index == len(fragments) - 1
        receipts.append(receipt)
        if sha256(piece.image).hexdigest() != receipt['image_sha256'] or len(piece.image) != 4 * receipt['word_count']:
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
    if len(image) > geometry.imem_bytes:
        raise Refused(f'region has {len(image) // 4} words, over instruction memory')
    bound = sum(receipt['instruction_bound'] for receipt in receipts)
    if bound + 2 > cap:
        raise Refused(f'region bound {bound + 2} exceeds {cap}')
    protected, written = _merge([*inputs, *parameters]), []
    for index, receipt in enumerate(receipts):
        if (at := _overlap(receipt['stores'], protected)) is not None:
            raise Refused(f'fragment {index} may store to region input or parameter byte {at:#x}')
        if (at := _uncovered(receipt['loads'], [*protected, *written, *receipt['output']])) is not None:
            raise Refused(f'fragment {index} reads byte {at:#x}, which no earlier fragment always writes')
        written += receipt['written']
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
