# Two FP8 MLPs with a host floor

Each bias-free MLP runs two 32×32 linears on Atlas and a BF16 ReLU on the host. An FP32 floor of the first MLP's result feeds the second MLP. The Atlas adapter preserves the exported FP8 weights and binds each qlinear to Merlin's MXU1 tile form. It expresses the fixed-exponent activation pack, including its original exponent result, in ordinary host MLIR using the existing Atlas pack semantics.

Run from the atlas-mlir root with the [OOT environment and native tools](../../../docs/merlin-oot.md). Use a compatible x86-64 LLVM toolchain for host compilation, the pinned atlas-torchao exporter and its reference sources, and the pinned Penguin build with `rtl-numerics`.

```sh
export PYTHONPATH="$PWD/python:$PWD/adapter:$PYTHONPATH"
export MERLIN_OOT_DESIGN="$MERLIN_ROOT/examples/designs/atlas/spec"
export ATLAS_OOT_BIN_DIR="$PWD/build/bin"
export ATLAS_PENGUIN_ROOT=/path/to/penguin-perfmodel
export ATLAS_TORCHAO_ROOT=/path/to/atlas-torchao
python examples/merlin_models/fp8_mlps/run.py out/fp8-mlps
```

Merlin's assembled `regions.json` gives the ordered calls, typed SSA slots, and return. Each device directory contains the native image, ABI, and linked MLIR. Host directories contain the outlined and compiled host IR. The middle host region passes its packed floor result directly to the third device call.

`verification.json` records the comparison on two distinct inputs. Each of the four Penguin tiles is checked word for word against the independent MXU1 arithmetic, and each final output is compared with an independent replay of the exported Torch graph using the same MXU1 contract.
