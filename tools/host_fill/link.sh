#!/bin/bash
# Link the checker against an existing rtl-numerics release and its matching tch archive.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
tch=$(realpath "$1")
out=$2
deps=$(dirname "$tch")
release=$(dirname "$deps")
root=$(realpath "$release/../..")
test "$(git -C "$root" rev-parse HEAD)" = 6184baa9c659e76b5cc6c053dfd2dac0b04f77b9
test "$(sha256sum "$root/src/main.rs" | cut -d' ' -f1)" = 538178fdfe4439f0c8c45621309a87b7dd887efef6cea8793d80b5398e8403db
torch=$(dirname "$(ldd "$release/npu-model-rs" | awk '/libtorch_cpu.so/{print $3}')")
test -f "$torch/libtorch_cpu.so"
work=$(mktemp -d)
trap 'unlink "$work/cli_helpers.rs"; unlink "$work/events.rs"; rmdir "$work"' EXIT
cp "$here/events.rs" "$work/events.rs"
# Reuse the pinned CLI's seed, memory I/O, report, and JSON helpers verbatim.
sed -n '173,367p' "$root/src/main.rs" > "$work/cli_helpers.rs"
rustc --edition 2024 -C opt-level=2 -L dependency="$deps" -L dependency="$release" -L native="$torch" \
    --extern npu_model_rs="$release/libnpu_model_rs.rlib" --extern tch="$tch" \
    -C link-arg="-Wl,-rpath,$torch" -o "$out" "$work/events.rs"
sha256sum "$release/libnpu_model_rs.rlib" "$tch" "$here/events.rs" "$out"
