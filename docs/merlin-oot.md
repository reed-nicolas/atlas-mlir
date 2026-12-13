# Compile a placed program on Atlas

Merlin passes a single straight-line entry function. Atlas accepts four entry
contracts. A raw entry holds `merlin_iface.tile` operations, and the Atlas
compiler consumes its input, output and intermediate SSA values. Each raw image
selects one pinned K32 contract. MXU0 consumes raw finite FP8 tiles and rounds
the partial to BF16 after each reduction step. The model47 MXU1 contract
accepts an optional BF16 partial for an ordered K32 continuation. A quantizer
entry, a scaled entry, and a map entry each hold one bound operation, described
[below](#bound-entries). A bound operation has no host route. The host owns
input encoding and surrounding work. On
the legacy authored route, the terminal image applies BF16 scale with VMUL and
optional intrinsic bias with a truncating VADD. The raw tile interface supplies
the partial to its caller for surrounding arithmetic.

## Python environments

The mixed graph runtime uses the `refactor/incremental-migration` checkouts of Merlin
and the model2MLIR revision pinned by Merlin. The current OOT integration uses
Python 3.12, PyTorch 2.10.0, TorchAO 0.16.0, and xDSL 0.75.0. Point
`MERLIN`, `MODEL2MLIR`, and `ATLAS_OOT` to the source trees.

```sh
python -m pip install -e "$MERLIN[float-reference]" -e "$MODEL2MLIR[quant]"
export PYTHONPATH="$ATLAS_OOT/python${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from merlin.runtime import link_calls, link_regions; from atlas_mlir_native.mixed import compile_mixed'
```

The OOT modules run from the source checkout so they can resolve the design hooks,
native tools, and compile driver named by the manifest. The [complete workload
examples](../examples/merlin_models/README.md) list their model, exporter, and
numerical checker dependencies. The NPU model runs in its own subprocess environment.

The pinned authored deployment stack also has its own Python 3.12 environment.
Install `atlas-mlir[oot]` there with PyTorch 2.10.

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  'torch==2.10.0+cpu' 'atlas-mlir[oot]'
python -m pip check
```

That extra pins the deployment revisions of Merlin and model2MLIR with xDSL 0.75.0. Keep the Torch 2.11 exporter
and the Python 3.14 numerical checker in their own environments. The standalone capture API uses
`atlas-mlir[capture]` in a separate environment with xDSL 0.68.0. The manifest's build command uses CMake and
the native OOT tools.

## Build the native tools

```sh
export MLIR_DIR="$LLVM_INSTALL/lib/cmake/mlir"
export MERLIN_OOT_DESIGN="$MERLIN/examples/designs/atlas/spec"
python tools/build_oot.py
python tests/test_merlin_oot_compiler.py
```

`ATLAS_OOT_BIN_DIR` selects an already built pair of tools. They must contain the
Atlas tile dialect and the two Merlin conversion passes. Each input operation
pins the design description and a digest covering numerical semantics, bindings
and hardware. The input pass also checks the specific contract implemented by
this version of the native compiler. An unrelated change to a model workload can
change its design digest while leaving the hardware contract unchanged.

| Location | What consumes it |
| --- | --- |
| `merlin-oot.json` | Merlin discovers the target, accepted forms and mappings, compiler entry point, and lowering stages. |
| `global-opt/` | Merlin reads the placement plan and numerical admission schemes. Atlas reads the native pass list and applies it to the selected graph. |
| `dialect/tile/AtlasTileOps.td` | MLIR TableGen generates the registered pure `atlas_tile.mxu0_matmul`, `atlas_tile.mxu1_matmul`, `atlas_tile.mxu1_scaled_matmul`, and `atlas_tile.vpu_quantize_static` operations and verifiers. |
| `conversion/input_to_tile/` | The input pass rewrites actual dispatches to the registered operation with the same SSA operands and results. It refuses a quantizer scale code outside 0 through 254, since E8M0 code 255 encodes no scale. |
| `conversion/tile_to_isa/` | For a bound entry, `tools/compile.py` reads its one operation from the converted `tile.mlir`. The Python PACK builder lowers `atlas_tile.vpu_quantize_static` with the operation's scale code. The activation and weight operands of `atlas_tile.mxu1_scaled_matmul` become one `atlas_tile.mxu1_matmul` in `contraction.mlir`, which this pass lowers with the scale readout, or with the bias readout when the operation has a bias. For other entries this pass lowers `tile.mlir` itself. The first pass binds function arguments and returns to DRAM slots. It creates virtual MXU, load, seed, readout, and store operations. Legacy authored images use packed FP8 input ports, add VMUL and optional VADD at terminal readout, and read scale and bias from private VMEM. Bound scaled images use raw FP8 ports and load their 64-byte scale and bias ports on every call. The established Atlas pipeline allocates resources, emits instructions, inserts waits and verifies timing. |
| `dialect/isa/`, `conversion/isa_to_llvm/` | The Atlas dialect and LLVM lowering point to their canonical sources in `include/Atlas/` and `lib/`. |
| `tests/test_merlin_oot_compiler.py` | Exercises the native dialect verifier, checked manifest entry, memory map and allocation-sensitive fusions. |
| `runtime/device-image.json` | Declares the Atlas Arc adapter for Merlin's typed calls into `program.bin`. |

The adapter checks the call signature against `abi.json` and derives the register geometry and buffer widths from the selected spec and native encoder. It accepts live tensor bytes and returns logical BF16 output bytes after the device completes. The numerical checker uses the same launch and readback path and compares those bytes with an independent golden.

A single-use BF16 readout fed into a same-unit accumulator reload can retain its
accumulator. Current Merlin-bound MXU1 programs request this edge explicitly in
`merlin_iface.tile_reuse`. Both arms pass through the same allocation and machine
verification. The compile receipt checks the expected counts of physical
accumulator readouts and reloads. A separately returned intermediate keeps its
readout. An immutable FP8 weight requested twice can share a load after native
alias and resource checks. The supplied [two-step example](../examples/handoff/merlin_tile/continuation.mlir)
exercises both opportunities in the native dialect.

```sh
build/bin/atlas-opt examples/handoff/merlin_tile/continuation.mlir \
  --lower-atlas-tile-to-virtual --reuse-atlas-immutable-weights \
  --atlas-compile-unscheduled | build/bin/atlas-emit -
```

## Bound entries

Merlin also passes one bound operation alone in its entry function, pinned to
the Atlas spec design that declares it. A bound entry must be
canonical. Its stamped `merlin_iface.program` names the function, the operation
reads the function arguments in declared order, and the function returns the
operation's results in declared order. `tools/compile.py` and the input
conversion refuse any other entry, including a dead, exchanged or reordered
value. The authored deployment binds a quantizer and the linears that read it
only when every such edge binds at both ends, and otherwise keeps the legacy
capture.

A quantizer entry is one `merlin_iface.tile` on the `vpu_quantize_static` map.
It converts to `atlas_tile.vpu_quantize_static` and lowers to the static PACK
image (VLOAD, VFP8PACK, VSTORE) with its configured scale code. Its input port
is the flat BF16 tile, 2,048 bytes. The caller zero-fills any bytes between
the live elements and the image's padded element count. Its outputs are the flat
E4M3 codes, 1,024 bytes, and the E8M0 scale. The scale is one logical unsigned
byte (`ui8`, layout `e8m0`) at byte 0 of a 32-byte DMA frame whose other bytes
are zero.

A scaled entry is one `merlin_iface.scaled_tile` on `mxu1_matmul`. Its operands
are the activation codes, the activation E8M0 scale, the weight codes, the
weight row exponents and an optional BF16 bias. It converts to
`atlas_tile.mxu1_scaled_matmul`. The image inputs are the two row-major FP8
ports of 1,024 bytes and a 64-byte channel port, where the caller folds both
scales into 32 BF16 words `2^(activation exponent + row exponent)`. A bias adds
a 64-byte port with its 32 BF16 channels. The output is the 2,048-byte result
in column halves. The image multiplies the readout by the scale words with VMUL
and adds the bias with the truncating VADD of the legacy authored QLinear route
in the [numerical contract](fp8-numerical-contract.md#authored-deployment-readout),
which the spec's `mxu1_matmul` scale policy declares as `bias_add: binary32_toward_zero`.

The image receives prepared scale words, so its caller admits each call within
that scale policy. The activation E8M0 code is 0 through 254, so the activation
exponent is in [-127, 127]. Each weight row exponent is in [-127, 127], and each
exponent sum is in [-133, 127]. Before VADD, every restored product word must be
zero or finite normal BF16, and the bias must be finite BF16. The legacy route
admits finite subnormal outputs, but that rule does not extend to bound images.
The deployment host checks the restored words of a bias-free result. A biased
call cannot show them, so the host admits it only with every exponent sum above
-109, where a nonzero restored word is normal, and refuses a nonfinite result.

A map entry is one `merlin_iface.tile` on any other map, such as `vpu_relu`.
`tools/compile.py` compiles it as a connected dispatch of one member, described
[below](#compile-command), so a lone bound map gets its own image.

When the authored deployment cannot prove the image of a bound operation, it
stops with `a bound contract has no host route` instead of lowering that
operation on the host.

## Compile command

`global-opt/plan.json` declares `"connect": true`, so Merlin runs adjacent bound
operations as one connected `merlin_iface.dispatch` with `mappings`. The input
conversion inlines its body. A run of plain contraction tiles then compiles as
the same tiles did unconnected. For bound members, the compile command emits one
image whose program entries run the members in order. A quantizer hands its FP8
codes to the next scaled tile, whose scale and bias readout and `vpu_relu` map
hand BF16 tiles on. A quantizer reading a readout tile first moves it from
column halves to row-major order. Only the dispatch operands are loaded by DMA,
and only its result tile is stored. Each member reads only
dispatch operands and its previous member, and only the last member's result
leaves the dispatch. The authored deployment applies Merlin's `connect_runs` to
the prepared program and ends a run at a member whose result is read outside it.
When a run's image is refused, it emits the longest proved prefix as one image
and repeats on the rest. A biased scaled member before the last also needs every
exponent sum at most 104, so a later member cannot hide a nonfinite restored word.

For a Merlin-placed program, invoke the manifest's compile command with the
context emitted by Merlin. The driver publishes the output directory once the
whole compile succeeds.

```sh
python tools/compile.py interface.mlir --context context.json --out compiled
```

`compiled/input.mlir` is the program used for this compile.
`tile.mlir`, `virtual.mlir`, `optimized.mlir`, `machine.mlir` and `llvm.mlir`
show the successive stages. A scaled bound entry adds `contraction.mlir`
between `tile.mlir` and `virtual.mlir`. `program.bin` is the emitted sequence of
little-endian 32-bit device words. `abi.json` gives the address, size,
order and layout of each argument and result. FP8 arguments are row-major
A[M,K] and W[N,K]. Legacy authored images pack each FP8 port into 1,024
bytes. An optional BF16 seed follows the FP8 panels. Each BF16 seed or result uses 2,048
bytes and places each 16-column half in its own 1,024-byte register image.
In legacy images, when a scale or bias slice first becomes live, the generated
callback writes its 64-byte channel vector to a DMA input port in the declared
device window.
The first image DMA-loads the vector and copies its raw words across the rows
of a private VMEM tile. Terminal images read the resident tile. Linear and
convolution reuse a channel slice across M32 tiles and a scalar scale across
the invocation. Attention reuses one scale tile across the output tiles of
each matrix, or across the invocation when both exponents are scalar.
[AtlasTarget.h](../include/Atlas/AtlasTarget.h) places the side slots at the
end of program VMEM. Legacy authored images pin both slots against spill
allocation, including across intermediate K images. A bound scaled image keeps
no side tile across images. It DMA-loads its 64-byte scale port, and its
64-byte bias port when present, on every call. `compile.json` records the pass order,
input and
image digests, and the number of words. Before publication the driver decodes
and re-encodes every emitted word against the selected design’s `isa.py`,
checks forbidden instructions and compares the reset and continuation counts
to the input tile graph. The device record includes the ISA digest and a mode
histogram. The optional `tests/test_merlin_oot_model47.py` executes both the
retained-accumulator and published-intermediate variants on the pinned
penguin-perfmodel selected by `ATLAS_PENGUIN_ROOT` and compares
every output BF16 word and surrounding byte.

## Run the MXU0 image on the Atlas Arc core

An admitted `retain_weight` edge shares one physical weight handle across
consecutive MXU0 products with the same SSA weight. With no selected edge, the
driver loads the weight for each product. Both variants run the native allocator,
timing verifier, instruction encoder, and DMA ring check.
The compile receipt records the acknowledged candidate ID, its physical weight
slot, and the push and consumer word indices after re-decoding the emitted image.

```sh
merlin oot compile . INTERFACE --context CONTEXT --out COMPILED
python tools/check_compiled_tile.py COMPILED \
  --argument FIRST --argument SECOND --argument WEIGHT \
  --golden FIRST_BF16 --golden SECOND_BF16 --out VERIFIED
```

The checker uses `ATLAS_MODELIR_ROOT`, `ATLAS_ARC_MODEL`, and `ATLAS_ARC_STATE`
to run the emitted device image on the standalone CIRCT Arc core. It reads raw
buffers in function ABI order, packs the physical layout, and compares each
row-major BF16 word with the host golden. It saves both output layouts and a
receipt with model and image hashes, halt state, input and guard checks, and
the core's cycle and DMA beat counts.

Use `tools/measure_dispatch.py` as Merlin's `--dispatch-runner` with those same
Arc settings and `MERLIN_ATLAS_MEASURE_SPEC` set to the selected design. The
runner takes the normalized trial interface and stored PyTorch capture from
Merlin, checks that the encoded residency matches the requested edge, and
returns a pinned cycle receipt after the BF16 comparison. The timing window is
the standalone Atlas interface, including device DMA activity.

The hardware-bound conversion uses the virtual-to-machine compiler,
numerical model47 contract and raw operand ordering from Nicolás’s
[deployment branch](https://github.com/ucb-bar/atlas-mlir/pull/53).
Operand and accumulator reuse derive from the native resource and alias checks.
[Operand reuse](https://github.com/ucb-bar/atlas-mlir/pull/44)
The timed stream is checked against the integrated issue-rule table.
[Issue-rule integration](https://github.com/ucb-bar/atlas-mlir/pull/48)

## Authored host math

Authored deployments that call host math require an x86-64-v3 CPU. Merlin
builds its native and RV64 suppliers from the pinned CORE-MATH sources and
checks the required functions against committed IEEE result bits. The RV64
probe runs on the deployment's Spike simulator, selected through `SPIKE`
or `PATH`, using Spike's bare-metal exit protocol without a proxy kernel.
The deployment records the actual archive digests for subsequent link and
manifest checks.
