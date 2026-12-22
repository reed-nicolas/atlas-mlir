"""Link adjacent compiled images into one launch, so the host starts Atlas once for all of them.

Each image is compiled and checked alone at its own port addresses. A launch gives every tensor that crosses an image
boundary one DRAM slot, so an image reads what an earlier one stored, and moves the port addresses to these slots.
"""
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import struct
import sys

from atlas_mlir.toolchain import data_root

SLOT_BYTES = 4096  # One LUI states any multiple of this, so a move never adds a word.
PORT_ALIGNMENT = 2048
COMPLETION_CSR = 0xC10
_DMA = "DMA_LOAD", "DMA_STORE"


@dataclass(frozen=True)
class Launch:
    symbols: tuple  # The images in order.
    code: bytes
    ports: tuple  # The ABI of each image at its launch addresses.
    inputs: tuple  # The (value, port) pairs that the host writes.
    outputs: tuple  # The (value, port) pairs that the host reads.

    @property
    def stored(self):
        return [port for abi in self.ports for port in abi["outputs"]]

    @property
    def record(self):
        """What a verifier needs to join the images again and compare the bytes."""
        return dict(images=list(self.symbols), addresses=list(map(_addresses, self.ports)),
                    sha256=sha256(self.code).hexdigest())


def _addresses(abi):
    return [port["address"] for role in ("inputs", "outputs") for port in abi[role]]


def symbol(call):
    return call.callee.root_reference.data


def _forms(call, image):
    return [(value, (port["dtype"], port["layout"], port["bytes"])) for role, values in (
        ("inputs", call.arguments), ("outputs", call.results)) for value, port in zip(values, image.abi[role], strict=True)]


def launch_groups(calls, images, capacity, design):
    """Keep each host call alone and fill launches with adjacent images up to CAPACITY bytes of program.

    An image that needs a tensor of the launch in another layout starts the next one, since the host changes layouts.
    One that reads the same tensor in two layouts runs alone, where each port keeps its own address. So does one whose
    addresses cannot be followed, such as a loop that steps from port to port.
    """
    groups, room, forms, moves = [], 0, {}, {}
    for call in calls:
        if symbol(call) not in images:
            groups.append([call])
            room = 0
            continue
        image = images[symbol(call)][0]
        rows = _forms(call, image)
        if image.code not in moves:
            moves[image.code] = _can_move(symbol(call), image.code, design)
        alone = len(set(rows)) != len(dict(rows)) or not moves[image.code]
        if not alone and len(image.code) <= room and all(forms.get(value, form) == form for value, form in rows):
            groups[-1].append(call)
        else:
            groups.append([call])
            room, forms = 0 if alone else capacity, {}
        forms.update(rows)
        room -= len(image.code)
    return groups


class _Unfollowed(ValueError):
    """The words have a form whose addresses the scan does not follow."""


def _can_move(name, code, design):
    try:
        _dma_addresses(_decode(code, design))
    except _Unfollowed as error:
        print(f"image {name} runs alone, {error}", flush=True)
        return False
    return True


def _decode(code, design):
    from merlin.contracts import isa

    return [isa.decode(design.isa["instructions"], word) for word, in struct.iter_unpack("<I", code)]


def _dma_addresses(decoded):
    """Find the DRAM address of each DMA and the LUI and ADDI words that set it, as {DMA word: (words, address)}.

    A constant holds only up to the next branch target, and only DMAs may read an address after a DMA took it.
    Every other form is refused, since moving its words could change something else.
    """
    joins, constants, held, found = set(), {}, set(), {}
    for pc, (name, row) in enumerate(decoded):
        if name in ("ECALL", "EBREAK") and pc != len(decoded) - 1:
            raise _Unfollowed(f"word {pc}: {name} halts before the last word")
        if name == "JALR" or name == "JAL" and row["rd"]:
            raise _Unfollowed(f"word {pc}: a jump to an address in a register, or a call")
        if name == "JAL" or "immediate_12" in row:
            if name == "JAL":
                sign, offset = 1 << 19, (row["immediate_20"] << 19 | row["immediate_19_12"] << 11
                                         | row["immediate_11"] << 10 | row["immediate_10_1"])
            else:
                sign, offset = 1 << 11, (row["immediate_12"] << 11 | row["immediate_11"] << 10
                                         | row["immediate_10_5"] << 4 | row["immediate_4_1"])
            target = pc + (offset ^ sign) - sign
            # The last two words publish completion, and the word after a branch is its delay slot.
            if pc + 1 >= len(decoded) - 2 or not 0 <= target < len(decoded) - 2:
                raise _Unfollowed(f"word {pc}: a branch reaches the words that publish completion")
            joins.add(target)
    registers = {row["host_address_register"] for name, row in decoded if name.startswith(_DMA)}
    for pc, (name, row) in enumerate(decoded):
        if pc in joins:
            constants, held = {}, set(registers)
        rd = row.get("rd")
        if name == "ADDI" and rd == row["rs1"] and rd in constants and rd not in held:
            at, value = constants[rd]
            constants[rd] = (*at, pc), value + (row["immediate"] ^ 0x800) - 0x800
            continue
        for field in ("rs1", "rs2", "local_address_register", "size_register", "host_base_register"):
            if row.get(field) in held:
                raise _Unfollowed(f"word {pc}: {name} reads register {row[field]}, which holds a DMA address")
            constants.pop(row.get(field), None)
        if name.startswith("DMA_CONFIG") and row["host_base_register"]:
            raise _Unfollowed(f"word {pc}: a DMA base other than zero")
        if name.startswith(_DMA):
            register = row["host_address_register"]
            if register not in constants:
                raise _Unfollowed(f"word {pc}: a DMA address is not a constant")
            found[pc] = constants[register]
            held.add(register)
        elif rd is not None:
            held.discard(rd)
            constants.pop(rd, None)
            if name == "LUI":
                constants[rd] = (pc,), row["upper_immediate"] << 12
    return found


def move_ports(words, modes, moves):
    """Rewrite in place the words that set each DMA's DRAM address, and return them with the new addresses.

    MOVES holds (address, bytes, new) for each port.
    """
    from merlin.contracts import isa

    words, decoded, addresses = list(words), [isa.decode(modes, word) for word in words], []
    for pc, (at, value) in _dma_addresses(decoded).items():
        new = next((new + value - address for address, size, new in moves if address <= value < address + size), None)
        if new is None:
            raise ValueError(f"word {pc}: a DMA at {value:#x} leaves the image's ports")
        if len(at) > 2 or len(at) == 1 and new & 0xFFF:
            raise ValueError(f"word {pc}: a DMA address does not fit its words")
        register = decoded[at[0]][1]["rd"]
        words[at[0]] = isa.encode(modes, "LUI", {"rd": register, "upper_immediate": (new + 0x800 >> 12) & 0xFFFFF})
        if len(at) == 2:
            words[at[1]] = isa.encode(modes, "ADDI", {"rd": register, "rs1": register, "immediate": new & 0xFFF})
        addresses.append(new)
    return words, addresses


def moved_transfers(transfers, moves):
    """Return the DMAs that an image ran as (operation, address, VMEM address, bytes) at its launch addresses."""
    moved = []
    for row in transfers:
        address, size = row["addr"], row["bytes"]
        new = next((new + address - old for old, extent, new in moves
                    if old <= address and address + size <= old + extent), None)
        if new is None:
            raise ValueError(f"a DMA of {size} bytes at {address:#x} leaves its port")
        moved.append((row["op"], new, row["vmem"], size))
    return moved


def port_moves(old, new):
    """Return (address, bytes, new address) for each port of two forms of one image ABI."""
    return [(port["address"], port["bytes"], address) for port, address in zip(
        (port for role in ("inputs", "outputs") for port in old[role]), _addresses(new), strict=True)]


def launch_tensors(launch, runs):
    """Return the tensors before a launch and the stored ones as {address: bytes}, and its DMAs.

    RUNS holds (ABI, inputs, outputs, DMAs) of each image run alone. Only the inputs of the launch are loaded, so a tensor
    between two images has to come from the slot that the earlier one stored.
    """
    loaded, before, stored, moved = {port["address"] for _, port in launch.inputs}, {}, {}, []
    for name, new, (abi, inputs, outputs, transfers) in zip(launch.symbols, launch.ports, runs, strict=True):
        moves = port_moves(abi, new)
        place = {old: address for old, _, address in moves}
        for old, data in inputs:
            address = place[old]
            if (before.setdefault(address, data) if address in loaded else stored.get(address)) != data:
                raise ValueError(f"image {name} reads {address:#x}, which does not hold its input")
        for old, data in outputs:
            stored[place[old]], before[place[old]] = data, bytes(byte ^ 255 for byte in data)
        moved += moved_transfers(transfers, moves)
    return before, stored, moved


def join_images(images, addresses, design):
    """Join IMAGES, (name, code, ABI) in order, with their ports at ADDRESSES. One image keeps its words."""
    from merlin.contracts import isa

    if len(images) == 1:
        return images[0][1]
    modes, joined, expected = design.isa["instructions"], [], []
    for (name, code, abi), new in zip(images, addresses, strict=True):
        ports = [port for role in ("inputs", "outputs") for port in abi[role]]
        if odd := next((p["address"] for p in ports if p["address"] % PORT_ALIGNMENT or p["bytes"] > SLOT_BYTES), None):
            raise ValueError(f"image {name} has a port at {odd:#x} that does not fit a slot")
        moves = [(port["address"], port["bytes"], address) for port, address in zip(ports, new, strict=True)]
        try:
            words, moved = move_ports([word for word, in struct.iter_unpack("<I", code)], modes, moves)
        except ValueError as error:
            raise ValueError(f"image {name}, {error}") from None
        end = [isa.decode(modes, word) for word in words[-2:]]
        if [mode for mode, _ in end] != ["CSRRW", "ECALL"] or end[0][1]["csr"] != COMPLETION_CSR:
            raise ValueError(f"image {name} does not end by publishing its completion")
        # Each image waits for its own DMAs, so the next one may load what it stored.
        if (order := _tool("check_dma_ring").check_binary(code))["status"] != "PASS":
            raise ValueError(f"image {name}, DMA order check failed at word {order['word']}: {order['reason']}")
        joined += words[:-2]
        expected += moved
    joined += words[-2:]
    code = struct.pack(f"<{len(joined)}I", *joined)
    if [address for _, address in _dma_addresses(_decode(code, design)).values()] != expected:
        raise ValueError("a DMA of the joined images does not use its slot")
    _tool("check_delay_floors").require_floors(design, code, "the launch of " + ", ".join(name for name, *_ in images))
    return code


def link_launch(calls, images, design):
    """Join the images of adjacent calls, and give each of their tensors one slot."""
    symbols, members = tuple(map(symbol, calls)), [images[symbol(call)][0] for call in calls]
    slots, ports, inputs, outputs = {}, [], {}, []
    base = members[0].abi["geometry"]["input_base"]
    for call, image in zip(calls, members, strict=True):
        abi = {}
        for role, values in (("inputs", call.arguments), ("outputs", call.results)):
            rows = list(zip(values, image.abi[role], strict=True))
            for value, port in rows:
                slots.setdefault(value, base + SLOT_BYTES * len(slots))
            if len(calls) > 1:
                rows = [(value, dict(port, address=slots[value])) for value, port in rows]
            abi[role] = [port for _, port in rows]
            if role == "inputs":
                for value, port in rows:
                    if value.owner not in calls:
                        inputs.setdefault(port["address"], (value, port))
            else:
                outputs += [(value, port) for value, port in rows if any(use.operation not in calls for use in value.uses)]
        ports.append(abi)
    code = join_images([(name, image.code, image.abi) for name, image in zip(symbols, members, strict=True)],
                       list(map(_addresses, ports)), design)
    return Launch(symbols, code, tuple(ports), tuple(inputs.values()), tuple(outputs))


def _tool(name):
    if (tools := str(data_root() / "tools")) not in sys.path:
        sys.path.insert(0, tools)
    return import_module(name)
