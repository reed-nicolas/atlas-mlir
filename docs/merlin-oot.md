# Compile a placed program on Atlas

Merlin passes a single straight-line entry function. Atlas accepts three entry
contracts. A raw entry holds `merlin_iface.tile` operations, and the Atlas
compiler consumes its input, output and intermediate SSA values. Each raw
operation selects the model47 MXU1 contract for one 32×32×32 tile. The optional
third operand is the prior BF16 partial for an ordered K32 continuation. A
quantizer entry and a scaled entry each hold one bound operation, described
[below](#bound-entries). The host owns input encoding and surrounding work. On
the legacy authored route, the terminal image applies BF16 scale with VMUL and
optional intrinsic bias with a truncating VADD. The raw tile interface supplies
the partial to its caller for surrounding arithmetic.

## Python environments

The mixed graph runtime uses the `refactor/incremental-migration` checkouts of Merlin
and model2MLIR. The frontend environment used in the runtime replay had Python 3.12,
PyTorch 2.10.0, TorchAO 0.16.0, and xDSL 0.72.0. From a clean Python 3.12
environment, point `MERLIN`, `MODEL2MLIR`, and `ATLAS_OOT` to those source trees:

```sh
python -m pip install -e "$MERLIN[float-reference]" -e "$MODEL2MLIR[quant]"
export PYTHONPATH="$ATLAS_OOT/python${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from merlin.runtime import link_calls, link_regions; from atlas_mlir_native.mixed import compile_mixed'
```

The OOT modules run from the source checkout so they can resolve the design hooks,
native tools, and compile driver named by the manifest. The [complete workload
examples](../examples/merlin_models/README.md) list their model, exporter, and
numerical checker dependencies. The NPU model runs in its own subprocess environment.

Install `atlas-mlir[oot]` for the authored deployment stack in a clean
Python 3.12 environment. model2MLIR requires PyTorch 2.10:

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  'torch==2.10.0+cpu' 'atlas-mlir[oot]'
python -m pip check
```

The extra pins Merlin, model2MLIR, and xDSL 0.75.0. Keep the Torch 2.11 exporter
and the Python 3.14 numerical checker in their own environments. The standalone capture API uses
`atlas-mlir[capture]` in a separate environment with xDSL 0.68.0. The manifest's build command uses CMake and
the native OOT tools.

## Build the native tools

```sh
export MLIR_DIR=/path/to/llvm-install/lib/cmake/mlir
export MERLIN_OOT_DESIGN=/path/to/merlin/examples/designs/atlas/spec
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
| `dialect/tile/AtlasTileOps.td` | MLIR TableGen generates the registered pure `atlas_tile.mxu1_matmul`, `atlas_tile.mxu1_scaled_matmul`, and `atlas_tile.vpu_quantize_static` verifiers and ops. |
| `conversion/input_to_tile/` | The input pass rewrites actual dispatches to the registered operation with the same SSA operands and results. |
| `conversion/tile_to_isa/` | The first pass binds function arguments and returns to DRAM slots. It creates virtual MXU, load, seed, readout, and store operations. Legacy authored images use packed FP8 input ports, add VMUL and optional VADD at terminal readout, and read scale and bias from private VMEM. Bound scaled images use raw FP8 ports, a 64-byte scale port, and a separate 2,048-byte bias input. The established Atlas pipeline allocates resources, emits instructions, inserts waits and verifies timing. |
| `dialect/isa/`, `conversion/isa_to_llvm/` | The Atlas dialect and LLVM lowering point to their canonical sources in `include/Atlas/` and `lib/`. |
| `tests/test_merlin_oot_compiler.py` | Exercises the native dialect verifier, checked manifest entry, memory map and allocation-sensitive fusions. |

A single-use BF16 readout fed into a same-unit accumulator reload can retain its
accumulator. Before committing this rewrite the native pass verifies the trial
graph and checks its allocation. A separately returned intermediate keeps its
readout. An immutable FP8 weight requested twice can share a load after native
alias and resource checks. The supplied [two-step example](../examples/handoff/merlin_tile/continuation.mlir)
exercises both opportunities.

```sh
build/bin/atlas-opt examples/handoff/merlin_tile/continuation.mlir \
  --lower-atlas-tile-to-virtual --reuse-atlas-immutable-weights \
  --atlas-compile-unscheduled | build/bin/atlas-emit -
```

## Bound entries

Merlin also passes one bound operation alone in its entry function, pinned to
the design that `atlas_mlir_native/contracts.py` declares. A bound entry must be
canonical. Its stamped `merlin_iface.program` names the function, the operation
reads the function arguments in declared order, and the function returns the
operation's results in declared order. `tools/compile.py` and the input
conversion refuse any other entry, including a dead, exchanged or reordered
value. The authored deployment compiles each bound operation this way and
checks its `compile.json` with Merlin's compile record checker.

A quantizer entry is one `merlin_iface.tile` on the `vpu_quantize_static` map.
It converts to `atlas_tile.vpu_quantize_static` and lowers to the static PACK
image (VLOAD, VFP8PACK, VSTORE) with its configured scale code. Its input port
is the flat BF16 tile, 2,048 bytes. The callback zero-fills any bytes between
the live elements and the image's padded element count. Its outputs are the flat
E4M3 codes, 1,024 bytes, and the E8M0 scale. The scale is one logical unsigned
byte (`ui8`, layout `e8m0`) at byte 0 of a 32-byte DMA frame whose other bytes
are zero.

A scaled entry is one `merlin_iface.scaled_tile` on `mxu1_matmul`. Its operands
are the activation codes, the activation E8M0 scale, the weight codes, the
weight row exponents and an optional BF16 bias. It converts to
`atlas_tile.mxu1_scaled_matmul`. The image inputs are the two row-major FP8
ports of 1,024 bytes and a 64-byte channel port, where the host folds both
scales into 32 BF16 words `2^(activation exponent + row exponent)`. A bias adds
a 2,048-byte BF16 port holding the bias row for each of the 32 rows in column
halves. The first output is the restored product, 2,048 bytes in column halves.
With a bias, the image composes the FP32 add row, rounded once to nearest even
and narrowed to BF16. The restored product then stays an intermediate output
that the bias stage reloads and the host checks, and the image also writes the
2,048-byte biased result and a 32-byte status port. A nonzero status word
reports an invalid FP32 add. The [numerical contract](fp8-numerical-contract.md#authored-deployment-readout)
gives the admitted domain. The legacy authored QLinear route keeps its
truncating BF16 add.

## Compile command

For a Merlin-placed program, invoke the manifest's compile command with the
context emitted by Merlin. The driver publishes the output directory once the
whole compile succeeds.

```sh
python tools/compile.py interface.mlir --context context.json --out compiled
```

`compiled/input.mlir` is the program used for this compile.
`tile.mlir`, `virtual.mlir`, `optimized.mlir`, `machine.mlir` and `llvm.mlir`
show the successive stages. `program.bin` is the emitted sequence of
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
no resident side tile. It reads raw FP8 ports, a 64-byte scale port written on
every call, and a separate 2,048-byte bias input, as
[Bound entries](#bound-entries) describes. `compile.json` records the pass order,
input and
image digests, and the number of words. Before publication the driver decodes
and re-encodes every emitted word against the selected design’s `isa.py`,
checks forbidden instructions and compares the reset and continuation counts
to the input tile graph. The device record includes the ISA digest and a mode
histogram. The optional `tests/test_merlin_oot_model47.py` executes both the
retained-accumulator and published-intermediate variants on the pinned
penguin-perfmodel selected by `ATLAS_PENGUIN_ROOT` and compares
every output BF16 word and surrounding byte.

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
