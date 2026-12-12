# Export examples

Each `export_*.py` script writes an atlas-torchao bundle for one small model. `atlascc deploy` is the front door for all of them. It captures the bundle with model2MLIR, places each op with Merlin and the Atlas design, and runs every Atlas launch in penguin-perfmodel. It packages the result only after a bit-exact match and a one-byte input mutation that changes the output. The [deployment guide](../docs/deployment.md) and the [exactness checker README](../python/atlas_mlir/exactness/README.md) describe the compiler environment and the penguin-perfmodel checkout it needs.

```sh
python examples/export_mlp_cumsum_mlp.py OUT
atlascc deploy OUT -o DEPLOY
```

`DEPLOY/compiled/mixed/program.json` lists every op with its target and the device and host regions in order. `DEPLOY/check.json` records the EXACT and MISMATCH runs, launches, and image loads.

The numbers below were measured with atlas-mlir f747fbc plus these examples, Merlin dc965f372, penguin-perfmodel 6184baa, and atlas-torchao eea3fae. EXACT compares the device run with the reference for the bundle the script exports. Both scripts draw their weights and inputs in float64 and cast them to BF16 once. On the host where these numbers were measured, exports under Torch 2.10.0 and 2.11.0, each with `ATEN_CPU_CAPABILITY` set to `default`, `avx2`, and `avx512`, gave byte-identical `export/model.safetensors`, `export/policy.json`, `fx/fixtures.safetensors`, `fx/graph.txt`, and `fx/parity.json`. Manifests, other metadata, and `fx/model.pt2` can differ between exports.

Merlin's tutorials `examples/tutorials/04-fusion-and-dispatches.ipynb`, `08-host-device-ensamble.ipynb`, and `10-runtime-and-execution.ipynb` cover fusion and dispatches, assembling host and device regions, and running a session.

## Two MLPs with a host op between them

`export_mlp_cumsum_mlp.py` exports `relu(fc2(cumsum(relu(fc1(x)))))` with two BF16 `Linear(32, 32)` layers and FP8 weights. `cumsum` is a sequential scan that Atlas does not declare, so it stays on the host.

Atlas runs 6 ops, each in its own launch from 4 images. They are both activation quantizers, both linears, and both ReLUs. The host runs the scan as one region of 11 ops. Merlin's `assemble_regions` and `link_regions` order the 7 regions. The run is EXACT, and the mutation gives MISMATCH.

This example still goes through atlas-mlir's authored region path, not `merlin_iface.dispatch`, so each MLP is 3 launches rather than one dispatch.

## Llama attention layer

`export_llama_attention.py` exports one `LlamaAttention` layer of TinyLlama's architecture at reduced width (hidden 128, 2 heads of 64, sequence 64, no grouped KV heads), with RoPE tables and a causal mask as inputs.

Atlas runs 34 ops in 51 launches. They are 8 activation quantizers, the 4 projections, QK with its scale, the mask add, PV, 5 permutes, 12 RoPE ops (4 multiplies, 2 slices, 2 negations, 2 concatenations, and 2 adds), and 2 casts. The host runs 45 ops in 9 regions. Of these, 30 are reshapes and slices with no declared device view, and 15 are the FP32 softmax. The run is EXACT, and the mutation gives MISMATCH.
