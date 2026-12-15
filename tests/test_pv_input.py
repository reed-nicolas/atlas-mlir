"""Check the PV operand boundary separately from contraction arithmetic."""
import ctypes
import os
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from atlas_mlir_native.authored_application import _attention, _streamed_attention, _tile_image, _tile_source


@pytest.mark.parametrize("k", [64, 1024, 177, 227, 24])
@pytest.mark.parametrize("stream", [False, True])
def test_padded_panels(tmp_path, k, stream):
    n, m, count = 64, 17, 2 if stream else 1
    panels = (k + 31) // 32
    geometry = SimpleNamespace(tile_m=32, tile_n=32, tile_k=32, register_bytes=1024, result_registers=2)
    shape = (2, m, n, k, (True, False))
    keys, ports, sides = [], [], []
    for mask in ([1] if stream else [1, 0]):
        keys.append((panels, False, "scale", mask, count, 1, "kn"))
        inputs = [dict(address=i * 1024, bytes=1024) for i in range(count * panels * 2)]
        if mask:
            inputs.append(dict(address=0x100000, bytes=64))
        ports.append((inputs, [dict(address=0x200000 + i * 2048, bytes=2048) for i in range(count)]))
        sides.append(dict(loads=[dict(slot=0, address=0x100000)] if mask else []))
    stub = """
#include <stdint.h>
#include <string.h>
typedef int atlas_host;
typedef struct { size_t address, bytes, access; } atlas_host_buffer;
typedef int (*io_fn)(void *, size_t, const void *, size_t);
typedef struct { void *context; io_fn read, write; } atlas_tile_memory_io;
enum { ATLAS_HOST_DEVICE_READ, ATLAS_HOST_DEVICE_WRITE };
static int atlas_host_ensure_loaded(atlas_host *h, const uint32_t *p, size_t n) { return 0; }
static int atlas_host_start(atlas_host *h, const atlas_host_buffer *b, size_t n) { return 0; }
static int atlas_host_wait(atlas_host *h, size_t n) { return 0; }
static int record(void *p, size_t address, const void *data, size_t size) {
  uint8_t **cursor = p;
  if (address >= 0x200000) { memset((void *)data, 0, size); return 0; }
  if (address == 0x100000 || (address / 1024) % 2) {
    memcpy(*cursor, data, size);
    *cursor += size;
  }
  return 0;
}
"""
    stub += _tile_source(geometry, [bytes(4)] * len(keys), ports, [False] * len(keys), sides, keys)
    stub += (_streamed_attention(geometry, shape, [2], {(2, 1): 0}, "pv", transpose_rhs=True) if stream
             else _attention(geometry, shape, [(panels, {1: 0, 0: 1})], "pv", transpose_rhs=True))
    stub += """
int capture(const void **args, void **out, uint8_t *cursor) {
  atlas_authored_context ctx = {.io = {&cursor, record, record}};
  return pv(&ctx, args, out);
}
"""
    lib = tmp_path / "panels.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-Wall", "-Werror", "-x", "c", "-", "-o", lib],
                   input=stub, text=True, check=True)
    capture = ctypes.CDLL(str(lib)).capture
    ptr = ctypes.c_void_p
    capture.argtypes = [ctypes.POINTER(ptr), ctypes.POINTER(ptr), ptr]
    rhs = np.random.default_rng(37).integers(1, 256, (2, k, n), dtype=np.uint8)
    data = [np.zeros((2, m, k), np.uint8), np.array(-2, np.int32), rhs, np.array([3, 5], np.int32)]
    result = np.full(2 * m * n + n, -1, np.float32)
    staged = np.full(2 * (2 * panels * 1024 + 64), 0xaa, np.uint8)
    assert capture((ptr * 4)(*(x.ctypes.data for x in data)), (ptr * 1)(result.ctypes.data), staged.ctypes.data) == 0
    assert np.all(result[:-n] == 0) and np.all(result[-n:] == -1)
    for matrix, raw in enumerate(staged.reshape(2, -1)):
        offset = (2 if stream else 1) * panels * 1024
        assert np.all(raw[offset:offset + 64].view("<u2") == (128 + matrix * 2) << 7)
        panels_kn = np.delete(raw, np.s_[offset:offset + 64]).reshape(2, panels, 32, 32)
        dense = np.pad(rhs[matrix].T, ((0, 0), (0, panels * 32 - k)))
        expected = dense.reshape(2, 32, panels, 32).transpose(0, 2, 1, 3)
        np.testing.assert_array_equal(panels_kn.swapaxes(-1, -2), expected)


def _check_banks(design, image, run, unit, panels, count, transpose, inputs, ports, sides):
    import re
    from atlas_mlir.exactness.penguin_model import bus_target
    from atlas_mlir_native.vpu_image import _tool_module

    checker = _tool_module("check_delay_floors")
    assert not checker.check_image(design, image)
    words = checker._decode(design, image)
    rows = {r["id"]: r for r in design.isa["instructions"]}
    pcs = {index: int(pc) for index, pc in re.findall(r"^L\t(\d+)\t0\t\s*(\d+):", run.trace, re.M)}
    retired = re.findall(r"^R\t(\d+)\t\d+\t0$", run.trace, re.M)
    executed = [words[pcs[index]] for index in sorted(retired, key=int)]
    spans = checker._vmem_ranges(design, executed)
    kind, scale = bus_target(sides["address"], sides["bytes"])
    assert kind == "vmem"
    transfers = iter(run.dma)
    buffers = {p["address"]: i for i, p in enumerate(inputs[:-1])}
    vmem = {}
    banks = {}
    panel = swaps = pushes = results = stores = 0
    for (name, fields), span in zip(executed, spans, strict=True):
        reads, writes = [checker._registers(rows[name], fields, access) for access in ("read", "write")]
        sources = {banks.get(reg) for reg in reads}
        tag = None
        if name in ("DMA_LOAD_ANY", "DMA_STORE_ANY"):
            transfer = next(transfers)
            addr, local, size = (transfer[k] for k in ("addr", "vmem", "bytes"))
            assert local + size <= scale or local >= scale + sides["bytes"]
            if name == "DMA_STORE_ANY":
                assert results == stores + 1 and transfer["op"] == "store"
                assert addr == ports[stores]["address"] and size == ports[stores]["bytes"]
                assert span == (local, local + size)
                for offset in (local, local + 1024):
                    assert vmem.pop((offset, offset + 1024)) == ("result", stores)
                stores += 1
            elif addr in buffers:
                i = buffers[addr]
                assert transfer["op"] == "load" and size == 1024
                assert all(end <= local or start >= local + size for start, end in vmem)
                vmem[local, local + size] = ("rhs" if i % 2 else "lhs", i // 2)
            else:
                assert addr == inputs[-1]["address"] and size == 64 and not panel
        elif name == "VLOAD":
            tag = ("scale", span[0]) if scale <= span[0] < scale + 2048 else vmem.pop(span, None)
        elif name == "VSTORE" and panel:
            assert span[1] <= scale or span[0] >= scale + sides["bytes"]
            assert ("result", stores) in sources and span not in vmem
            vmem[span] = ("result", stores)
        elif name == "VTRPOSE_XLU":
            assert transpose and swaps == panel and sources == {("rhs", panel)}
            assert reads and writes and reads.isdisjoint(writes)
            tag = ("xlu", panel)
            swaps += 1
        elif name == f"VMATPUSH_W_{unit}":
            assert pushes == panel and sources == {("xlu" if transpose else "rhs", panel)}
            tag = ("weight", panel)
            pushes += 1
        elif name == f"VMATPUSH_ABF16_{unit}":
            assert panel % panels and sources == {("partial", panel - 1)}
            tag = ("seed", panel)
        elif name.startswith("VMATMUL"):
            expected = {("lhs", panel), ("weight", panel)}
            if panel % panels:
                expected.add(("seed", panel))
            assert sources == expected
            tag = ("product", panel)
        elif name == f"VMATPOP_BF16_{unit}":
            assert sources == {("product", panel)}
            tag = ("partial", panel)
            panel += 1
        elif name == "VMUL_BF16":
            assert panel == (results + 1) * panels
            assert sources == {("partial", panel - 1), ("scale", scale), ("scale", scale + 1024)}
            tag = ("result", results)
            results += 1
        for reg in writes:
            banks[reg] = tag
    assert next(transfers, None) is None
    assert not vmem and results == stores == count
    assert panel == pushes == panels * count and swaps == panel * transpose


@pytest.mark.parametrize("mapping", ["mxu0_matmul", "mxu1_matmul"])
@pytest.mark.parametrize("k", [64, 1024, 177, 227, 24])
@pytest.mark.parametrize("count", [1, 2], ids=["tiled", "counted"])
def test_xlu_feeds_weights(mapping, k, count):
    from merlin.contracts import load_design
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_images import ImageSelection

    design = load_design(os.environ["MERLIN_OOT_DESIGN"])
    tiles = ImageSelection(design, bin_dir(), mapping=mapping).candidates
    panels = (k + 31) // 32
    rng = np.random.default_rng(37)
    scale = np.full(32, 0x4000, "<u2").tobytes()
    operands, expected = [], []
    for tile in range(count):
        lhs = np.zeros((32, panels * 32), np.float32)
        rhs = np.zeros((panels * 32, 32), np.float32)
        rhs[:k] = rng.choice([-1, 1], (k, 32))
        for p in range(panels):
            lhs[np.arange(32), p * 32 + (np.arange(32) + tile + p) % min(k - p * 32, 32)] = 1
        result = ((2 * (lhs @ rhs)).view("<u4") >> 16).astype("<u2")
        expected.append(np.concatenate(np.split(result, 2, axis=1)).tobytes())
        operands.extend(zip(np.split(lhs, panels, axis=1), np.split(rhs, panels)))
    assert len(set(expected)) == count
    for transpose in (False, True):
        key, build = _tile_image(tiles, panels, False, "scale", 1, count, transpose_rhs=transpose)
        _, image, (inputs, outputs), _, sides = tiles.image(key, build)
        payload = [np.where(x < 0, 0xb8, x * 0x38).astype(np.uint8).tobytes()
                   for a, b in operands for x in (a, b if transpose else b.T)]
        ports = [outputs] if count == 1 else outputs
        run = run_program(image, binary=penguin_identity()["binary"], interlocked=True, trace=True,
                          dram=[(p["address"], raw) for p, raw in zip(inputs, [*payload, scale], strict=True)],
                          dump_dram=[(p["address"], p["bytes"]) for p in ports])
        assert run.halted and list(run.dram) == expected
        _check_banks(design, image, run, mapping.split("_")[0].upper(), panels, count, transpose,
                     inputs, ports, sides)
    assert len(tiles) == 2


def test_private_input_selection(tmp_path, monkeypatch):
    from atlas_mlir_native.mixed_authored import AuthoredSource

    text = r'''
builtin.module {
  func.func @forward(%p: tensor<1x2x17x24xi8>, %s: tensor<i32>, %v: tensor<1x2x24x64xbf16>)
      -> tensor<1x2x17x64xf32> {
    %c, %e = "atlas.quantize_act"(%v) {code_dtype = "uint8", exponent_dtype = "int32",
      weight_format = "atlas_e4m3", m2m.schema = "q", prov.original_sites = ["q"],
      prov.source_results = [{site = "codes", index = 0 : i64, position = 0 : i64}]}
      : (tensor<1x2x24x64xbf16>) -> (tensor<1x2x24x64xi8>, tensor<1x2x1x1xi32>)
    %d = "tensor.empty"() : () -> tensor<1x2x64x24xi8>
    %t = "linalg.transpose"(%c, %d) <{permutation = array<i64: 0, 1, 3, 2>}> ({
    ^bb0(%a: i8, %b: i8):
      "linalg.yield"(%a) : (i8) -> ()
    }) {prov.original_sites = ["t"], prov.aten = "aten.permute.default",
        prov.source_results = [{site = "t", index = 0 : i64, position = 0 : i64}]}
        : (tensor<1x2x24x64xi8>, tensor<1x2x64x24xi8>) -> tensor<1x2x64x24xi8>
    %y = "atlas.pv_matmul"(%p, %s, %t, %e) {code_dtype = "uint8", exponent_dtype = "int32",
      weight_format = "atlas_e4m3", m2m.schema = "pv", prov.original_sites = ["pv"]}
      : (tensor<1x2x17x24xi8>, tensor<i32>, tensor<1x2x64x24xi8>, tensor<1x2x1x1xi32>) -> tensor<1x2x17x64xf32>
    func.return %y : tensor<1x2x17x64xf32>
  }
}
'''
    path = tmp_path / "input.mlir"
    path.write_text(text)
    args = [SimpleNamespace(kind="input", name=name, target=None) for name in ("p", "s", "v")]
    p, s, v = [dict(input_index=i, node_id=a.name, buffer=None) for i, a in enumerate(args)]
    calls = [dict(target="atlas.quantize_act.default", schema="q", node_id="q", literals={}, operands=[v]),
             dict(target="atlas.pv_matmul.default", schema="pv", node_id="pv", literals={},
                  operands=[p, s, dict(input_index=None, node_id="t", result_index=0),
                            dict(input_index=None, node_id="q", result_index=1)])]
    claim = dict(target="aten.transpose.int", dtype="u8", operand="codes", axes=[0, 1, 3, 2],
                 input_shape=[1, 2, 24, 64], output_shape=[1, 2, 64, 24], private_pv="pv")
    selection = SimpleNamespace(design=SimpleNamespace(name="unit", sha256="a" * 64), optional={},
                                onchip=False, excluded=set(), allows=lambda *a, **kw: True)

    def load():
        return AuthoredSource(path, arguments=args, values=[None] * 3, image_selection=selection,
                              receipt={"atlas": dict(calls=calls, permutation_sites={"t": claim})})

    def bindings(source):
        values = {value: ("arg", i) for i, value in enumerate(source.block.args)}
        for index, op in enumerate(source.block.ops):
            values.update({result: (index, i) for i, result in enumerate(op.results)})
        return (source.commands, source.inputs, source.bindings, source.returns,
                {key: (value.type, values[value]) for key, value in source.slots.items()},
                {key: values[value] for key, value in source.source_results.items()})

    def refused(candidate):
        with monkeypatch.context() as patch:
            patch.setattr(AuthoredSource, "_pv_regions", lambda self, ops: ())
            control = load()
        assert not candidate.pv_inputs and not control.pv_inputs
        assert len(control.commands) == 3 and control.commands[-1]["reads"][2] == "op2_0"
        assert bindings(candidate) == bindings(control)

    source = load()
    assert [c["op"] for c in source.commands] == ["atlas.quantize_act", "atlas.pv_matmul"]
    assert source.commands[-1]["reads"] == ["arg0", "arg1", "op0_0", "op0_1"]
    selected = bindings(source)
    with monkeypatch.context() as patch:
        (tmp_path / "global-opt").mkdir()
        (tmp_path / "global-opt/plan.json").write_text('{"placement":{"automatic":{}}}')
        patch.setattr("atlas_mlir.toolchain.data_root", lambda: tmp_path)
        source._place()
        refused(source)
    selection.allows = lambda *a, **kw: not kw.get("transpose_rhs")
    source._place()
    refused(source)
    selection.allows = lambda *a, **kw: True
    source._place()
    assert bindings(source) == selected
    for value, kind in [("e", "1x1xi32"), ("c", "24x64xi8"), ("t", "64x24xi8")]:
        result = "tensor<1x2x17x64xf32>"
        extra = f"tensor<1x2x{kind}>"
        path.write_text(text.replace(f"-> {result} {{", f"-> ({result}, {extra}) {{")
                        .replace(f"func.return %y : {result}", f"func.return %y, %{value} : {result}, {extra}"))
        candidate = load()
        assert len(candidate.returns) == 2
        refused(candidate)
    path.write_text(text)
    claim["private_pv"] = "other"
    source._place()
    refused(source)
