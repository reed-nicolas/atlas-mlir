from dataclasses import dataclass
import json
from math import prod
from pathlib import Path
import subprocess

from . import vpu_image
from .limits import functional_instruction_limit
from .restoration_budget import instruction_bound
from .virtual_quantizer import FP8, SLOT, STATE, Builder


def align_dma(size):
    return (size + 31) // 32 * 32


def plan_for(op, literals, base=0):
    shape = op.input.type.get_shape()
    if str(op.input.type.element_type) != "bf16" or any(size <= 0 for size in shape):
        return None
    mode, scope, exponent = (literals.get(key) for key in ("mode", "reduce", "static_exp"))
    if mode == "static" and scope == "tensor" and type(exponent) is int and -127 <= exponent <= 127:
        return QuantizerImage(prod(shape), exponent, base)
    return None


@dataclass(frozen=True)
class QuantizerImage:
    elements: int
    exponent: int
    base: int

    @property
    def padded(self):
        return align_dma(self.elements)

    def admitted(self):
        tiles = -(-self.padded // vpu_image.TILE)
        return 512 + 256 * tiles <= functional_instruction_limit()

    def ports(self):
        input_bytes = 2 * self.padded
        codes = self.base + input_bytes
        exponent = codes + self.padded
        return (
            [dict(index=0, address=self.base, bytes=input_bytes, dtype="bf16", layout="flat")],
            (dict(index=0, address=codes, bytes=self.padded, dtype="fp8_e4m3fn", layout="flat"),
             dict(index=1, address=exponent, bytes=32, dtype="i32", layout="flat")),
        )


def virtual_program(plan):
    inputs, (codes, exponent) = plan.ports()
    src, dst = inputs[0]["address"], codes["address"]
    tiles, tail = divmod(plan.padded, vpu_image.TILE)
    b = Builder()
    state = b.op("virtual_start", [], [], [STATE])
    scale = b.constant(plan.exponent + 127)
    slot = b.slot("fp8", 256)
    state = b.clear_exponents(state, slot, b.splat(0))
    state = b.op("virtual_slot_store", [state, slot, b.constant(plan.exponent)], [STATE, SLOT, "i32"],
                 [STATE], 'kind = "sw", byte_offset = 0 : i32')

    def pack_tile(state, index, src, dst):
        state, tile = b.load_bf16(state, src, vpu_image.TILE)
        next_src = b.binary("add", src, b.constant(2 * vpu_image.TILE))
        next_dst = b.binary("add", dst, b.constant(vpu_image.TILE))
        return b.pack(state, tile, dst, vpu_image.TILE, scale), [next_src, next_dst]

    state, _ = b.loop("tiles", state, tiles, [(b.constant(src), "i32"), (b.constant(dst), "i32")],
                                        pack_tile)
    if not tiles:
        b.emit(f"cf.br ^finish({state} : {STATE})")
        b.emit(f"^finish(%finish: {STATE}):")
        state = "%finish"
    if tail:
        state, tile = b.load_bf16(state, b.constant(src + 2 * tiles * vpu_image.TILE), tail)
        state = b.pack(state, tile, b.constant(dst + tiles * vpu_image.TILE), tail, scale)
    state, result = b.op("virtual_restore", [state, slot], [STATE, SLOT], [STATE, FP8])
    state = b.op("virtual_dma_store_fp8", [state, result, b.constant(exponent["address"]), b.constant(exponent["bytes"])],
                 [STATE, FP8, "i32", "i32"], [STATE])
    b.emit(f"return {state} : {STATE}")
    attrs = (f"atlas.input_dram_base = {src} : i64, atlas.output_dram_base = {dst} : i64, "
             f"atlas.output_dram_bytes = {codes['bytes'] + exponent['bytes']} : i64")
    return f"module {{\n  func.func @activation_quantizer() -> {STATE} attributes {{{attrs}}} {{\n" + "\n".join(b.lines) + "\n  }\n}\n"


def compile_image(plan, design, geometry, binaries, out):
    source = virtual_program(plan)
    image, _, _ = vpu_image.compile_virtual(source, design, geometry, binaries, out)
    opt, emit = (Path(binaries).resolve() / name for name in ("atlas-opt", "atlas-emit"))
    subprocess.run([opt, "--verify-atlas-timing", "machine.mlir", "-o", "/dev/null"], cwd=out, check=True)
    physical = json.loads(subprocess.check_output([emit, "--program-json", "machine.mlir"], cwd=out, text=True))
    bound = instruction_bound(source, (out / "machine.mlir").read_text(), physical)
    if not bound["admitted"]:
        raise ValueError("quantizer exceeds its functional instruction budget")
    (out / "instruction_bound.json").write_text(json.dumps(bound, indent=2) + "\n")
    inputs, outputs = plan.ports()
    (out / "quantizer.json").write_text(json.dumps(dict(inputs=inputs, outputs=outputs, elements=plan.elements,
                                                      exponent=plan.exponent), indent=2) + "\n")
    return image, (inputs, outputs)


def source(plan, index, entry, outputs):
    input_port, = plan.ports()[0]
    codes, exponent = plan.ports()[1]
    padding = input_port["bytes"] - plan.elements * 2
    pad_write = ""
    if padding:
        pad_write = f"""
  static const uint8_t pad[{padding}] = {{0}};
  if (ctx->io.write(ctx->io.context, {input_port['address'] + plan.elements * 2}u, pad, sizeof(pad))) return -2;"""
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  if (ctx->io.write(ctx->io.context, {input_port['address']}u, inputs[0], {plan.elements * 2}u)) return -2;{pad_write}
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, 3u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  if (ctx->io.read(ctx->io.context, {codes['address']}u, outputs[{outputs[0]}], {plan.elements}u)) return -2;
  return ctx->io.read(ctx->io.context, {exponent['address']}u, outputs[{outputs[1]}], 4u) ? -2 : 0;
}}
"""
