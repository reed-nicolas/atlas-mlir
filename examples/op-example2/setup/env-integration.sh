#!/usr/bin/env bash
# Usage: source proof-env-d11.sh TREE. The integration environment (sol/integrate/env.sh) with this lane's own Penguin, native build, guard, and temporary folders, and ATLAS_ROOT=TREE.
lane=/scratch/reednicolas/atlas-tmp/jobs/STREAMS/DEC9-plan/lanes/op-example2
project=$(cd "$lane/../.." && pwd -P)
prefix="$project/lanes/scaffold/setup/prefix/install.Lb4DBEia"
source "$prefix/env.sh"
export TMPDIR="$lane/tmp/proof" PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export XDG_CACHE_HOME="$TMPDIR/cache" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/torch" NUMBA_CACHE_DIR="$TMPDIR/numba"
export ATLAS_ROOT="$1" ATLAS_TORCHAO_ROOT="$project/lanes/phaseb/repos/atlas-torchao"
export ATLASCC_SOURCE_ROOT="$project/integration/atlascc"
export ATLAS_OOT_BIN_DIR="$lane/tmp/native-copy/bin" DEC9_BIN_DIR="$lane/tmp/native-copy/bin"
export MERLIN_NATIVE_ROOT="$project/integration/merlin"
export MERLIN_OOT_DESIGN="$MERLIN_NATIVE_ROOT/examples/designs/atlas/spec"
export MERLIN_MLIR_INSTALL="$project/lanes/rebase73/setup/final/llvm/eec153d7cb0fd334d6e1f71d66bbfa3619333809/install"
export ATLAS_LLVM_BIN="$MERLIN_MLIR_INSTALL/bin"
export MERLIN_CLANG="$ATLAS_LLVM_BIN/clang" MERLIN_MLIR_OPT="$ATLAS_LLVM_BIN/mlir-opt" MERLIN_MLIR_TRANSLATE="$ATLAS_LLVM_BIN/mlir-translate"
export ATLAS_PENGUIN_ROOT="$lane/repos/penguin-perfmodel"
export LD_LIBRARY_PATH="$prefix/envs/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ATLAS_PENGUIN_NUMERICS_CACHE="$TMPDIR/numerics"
export ATLAS_AUTHORED_HOST_CC="$prefix/envs/checker/bin/x86_64-conda-linux-gnu-gcc"
export PYTHONPATH="$lane/setup/guard:/bwrcq/home/reednicolas/.cache/uv/archive-v0/_l0fZQs2VespiEsv:$ATLAS_ROOT/python:$ATLAS_ROOT/adapter:$ATLAS_ROOT:$ATLAS_ROOT/tools:$ATLAS_ROOT/python/atlas_mlir/exactness:$MERLIN_NATIVE_ROOT/src:$MERLIN_NATIVE_ROOT:$project/integration/model2MLIR:$ATLASCC_SOURCE_ROOT/src:$ATLAS_TORCHAO_ROOT/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ATEN_CPU_CAPABILITY=default
export CARGO_HOME="$lane/tmp/cargo-home" CARGO_NET_OFFLINE=true
export PATH="$lane/setup/bin:$project/../DEC4N-penguin/rustenv/bin:$PATH"
unset ATLAS_REFERENCE_MODEL ATLAS_PENGUIN_BIN ATLAS_MODEL_CHECKER ATLAS_NPU_MODEL_ROOT NPU_MODEL_ROOT
export PY="$prefix/venv/bin/python" COMPILER_PYTHON="$prefix/venv/bin/python"
mkdir -p "$TMPDIR"
