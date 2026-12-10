# Exactness checker

Deploy's EXACT gate (`deployment_gate.exact`) runs `check_model.py` on the packaged bundle: it builds the generated host C as a shared library, runs it at the published addresses with every device launch executed by the pinned penguin-perfmodel (`penguin_model.PENGUIN_PIN`, its `seed-registers-and-dma-log` branch, upstream `main` `bb2d5cd` with two commits that add `--seed` and every executed DMA transfer to `--json`, built with `--features rtl-numerics`), compares the output bytes with the frozen expected output, and then runs a one-byte input mutation that must change an output. Staged deploys and `atlascc run OUT --simulate` run each step with the same `penguin_runtime.py`.

```
python check_model.py --bundle OUT/bundle --out OUT/exact --receipt OUT/check.json \
  --atlas-root ATLAS_SUPPORT_FILES [--qualification QUALIFICATION_DIR] [--flip-offset N]
```

The gate supplies every argument: the interpreter is `ATLAS_MODEL_CHECKER_PYTHON`, and `--atlas-root` is `toolchain.data_root()`. Only the LEGACY backend needs `--qualification`, which the gate takes from `ATLAS_CHECKER_QUALIFICATION`. The gate hashes the Atlas interfaces and this directory's files before and after the run.

## Reference model

Build penguin-perfmodel at `PENGUIN_PIN` with RTL numerics, then point `ATLAS_PENGUIN_ROOT` at the clean checkout. `PENGUIN_PIN` in `penguin_model.py` is the one record of the pin; the deploy gate, the staged step runner, the device reference, the provenance pins, and the package workflow read it from there.

```
git -C "$ATLAS_PENGUIN_ROOT" checkout "$(python -B -c 'import penguin_model; print(penguin_model.PENGUIN_PIN)')"
cargo build --release --features rtl-numerics --manifest-path "$ATLAS_PENGUIN_ROOT/Cargo.toml"
```

`ATLAS_PENGUIN_BIN` optionally names the binary (default `target/release/npu-model-rs` under the root). `penguin_identity` refuses a checkout with the wrong pin or changes in the checked paths and a binary that does not report the `atlas` hardware and `rtl` numerics.

`penguin_model.py` runs the binary once per launch. It writes `program.bin`, preloads memory with `--dram` and `--vmem`, reads it back with `--dump-dram` and `--dump-vmem`, and takes cycles, halt, error, and every executed DMA transfer from `--json`. It parses per-unit instruction and busy-cycle counts from stdout and can request the Kanata trace.

`penguin_runtime.py` holds `PenguinFunctionalRuntime`, a drop-in for `FunctionalModelRuntime` with the same callback ABI, checks, and `runtime.json` record. It passes `--interlocked` by default, so the model stalls on hazards as the RTL does. `ATLAS_PENGUIN_INTERLOCKED=0` instead refuses any schedule that needs a stall. Every launch starts its registers and MXU buffers from `--seed 217`, the seed npu_model's checkers used. Every executed transfer must reach DRAM (`mem` is `dram`), its DRAM range must lie in the device window (loads may reach the resident arena after it), and its VMEM range must lie in VMEM, after the model runs and before its memory is taken back, and a violation fails the launch; load and store counts come from the list, and each image's first launch is traced to cross-check them. The receipt keeps `bounds_checked_before_execution: false`, because penguin reports transfers only after it runs, and adds `bounds_checked_per_transfer: true` with the transfer count. The active-window readback and immutable-range checks also apply.

`penguin_numerics.py` builds `penguin_rtl_math/lib.rs`, a C ABI over penguin-perfmodel's `rtl-math` crate, so Python numerics oracles use the model's own arithmetic in place of `npu_model.configs.numerics` and `rtl_math`.

`ATLAS_REFERENCE_MODEL=npu_model` selects the LEGACY backend, the pinned npu_model (`b97b2f5`, `numerics="rtl"`) with `functional_runtime.py`, `ATLAS_NPU_MODEL_ROOT`, and the qualification below.

## Qualification (LEGACY backend)

Only the LEGACY npu_model backend uses a qualification. `qualify.py` records `qualification.json`. Run it by path in `ATLAS_MODEL_CHECKER_PYTHON` with the C compiler the checker uses (`cc` on `PATH` unless `--compiler` names it), into a directory that does not exist yet:

```
python qualify.py --model-root NPU_MODEL --model-pin b97b2f5a97e432141c4ef8504bec396651d77a8f \
  --out QUALIFICATION_DIR --cache CACHE_DIR [--compiler CC]
```

It refuses a model checkout whose HEAD is not the pin or whose `numerics.py` and `rtl_math.py` differ from the pin's blobs. It builds `qualified_native_dot.c` from this directory and compares it bit for bit with npu_model's original Python `product` and `inner_product_matmul`: all 65,536 product table entries, all 65,536 BF16 seed codes for 4 vectors, 24 directed cases, 12 random 32 by 32 matrices, 4 other shapes, and 8 chained steps. It then checks that the qualified proxy matches, delegates other arithmetic, and refuses a missing record, a stale record, and K 16 (the proxy accepts only K 32). Only then does it write `qualification.json`; the first difference stops it, and every case after the product table leaves the differing operands in `failure.npz`. The output folder also keeps the `bootstrap-qualification.json` and `deliberately-stale.json` records the proxy checks use. `memory-qualification.json` comes from Merlin's sparse memory qualification, not from this command.

## Independence

The gate runs this file by path, never as `atlas_mlir.exactness`, so `atlas_mlir/__init__.py` and the compiler are not imported. The directory has no `__init__.py`; its modules import one another by name, and `sources.py` first loads each of them, and Atlas's decoder, from the files the gate hashed: `tools` becomes a package of `--atlas-root`'s `tools/` alone, so neither the import path's order nor a same-named module or package elsewhere can supply other code, and a name already loaded from another file is refused. The staged step workers (`chiprunner/composed_sim.py` and `ddr_sim.py`) bind the same way. Outside this directory the modules load only these declared interfaces:

- penguin-perfmodel at the pinned revision, run as a subprocess, whose checkout and binary `penguin_identity` checks before and after execution. The LEGACY backend instead imports npu_model at its pin, which `model_checkout_identity` and `authenticate_model` check before, during, and after execution.
- Merlin's `merlin.runtime.uniform_sparse_memory`, whose source hash the memory qualification binds.
- Atlas's instruction decoder, `tools/check_program_decode.py` (with `tools/check_variant_inventory.py`) and `tools/model_instructions.py`, and `docs/selected-variant-inventory.json`. They decode words only. With the LEGACY backend each decoded program is also re-encoded by npu_model and must equal the image bytes.
- numpy, torch, gcc, and git.

`test/test_exactness_imports.py` checks the import statements here; `test/test_exactness_isolation.py` runs the checker's and a step worker's binding and execution in a fresh interpreter with an import audit hook, and fails on a compiler module loaded at any depth (dynamic imports included) or a declared module loaded from another file. Outside a kit, the step worker's runner also reads its memory windows from the SoC declaration (`atlas_mlir_native.soc`); the checker does not.

## Files that must stay byte-identical (LEGACY backend)

`qualified_native_dot.py` and `qualified_native_dot.c`: the native dot qualification records their SHA-256, with the compiler, Python, torch, and numpy it ran on, and `load_qualified_math` refuses any other bytes. Changing either needs a new qualification. `model_runtime.py` and `functional_runtime.py` are kept as they were qualified, except that `functional_runtime.py` also executes kits that declare `provider.imem_residency` (resident images; see `docs/host-launch.md`), each start bound to its published image and entry word; the npu_model modules they import are the set `authenticate_model` hashes into every execution record.
