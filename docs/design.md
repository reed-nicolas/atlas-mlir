# Atlas compiler design

This page explains how a model reaches Atlas, who decides what, and which optional schedules exist. It replaces the earlier per-optimization notes.

## Flow

1. An atlas-torchao export carries FP8 codes and int32 exponents.
2. model2MLIR captures it, and Merlin's application compiler partitions the graph into host and device regions.
3. The Atlas native provider (`python/atlas_mlir_native`) admits each device region under the [FP8 numerical contract](fp8-numerical-contract.md) and lowers it to Atlas virtual SSA.
4. `atlas-opt` lowers virtual SSA to machine IR, and `atlas-emit` writes the instruction words ([compiler pipeline](compiler-pipeline.md)).
5. Merlin emits the host C that launches each image; Baremetal-IDE links the host ELF ([C integration](baremetal-c-integration.md), [host launch](host-launch.md)).
6. `atlascc deploy` runs these steps, checks the result against an independent reference, and writes a kit ([deployment](deployment.md)).

Exports that are already quantized keep their codes and exponents unchanged ([already-quantized intake](already-quantized-intake.md)).

## Who decides what

Merlin owns the target-neutral parts: capture, the semantic graph, partitioning, liveness, placement, residency planning, host math, and the host C.

Atlas owns the device facts: the device families and their admission rules, the FP8 contract, tile sizes and memory capacities, the lowering of each admitted region, and every instruction word.

The authored path declares the Atlas families in `python/atlas_mlir_native/families.py`, rows of plain data that the compiler, the VPU emitter, and the reference evaluator read. The older `_FAMILIES` in `compiler_interface.py` is built on `merlin.compiler.backend`, which the pinned Merlin no longer has, so it is not the live declaration. A row with a `lowered` pattern runs each admitted standalone BF16 instance as its own VPU device region. The instance is a chain of parallel linalg.generic ops over one source site, with the row's body ops and a fresh tensor.empty per stage. Each stage is the previous stage's only reader. The first stage takes distinct BF16 inputs in source order. VADD and VMUL admit static singleton-head, singleton-token, trailing-feature, and NCHW channel maps alongside identity maps. They can also bind a same-site, single-use scalar constant and splat when the saved source has an exact BF16 literal and matching BF16 tensor boundaries. That operand lives in the image and occupies no input DMA slot. The reference checks the maps and literal against the source before running the same row. A direct Atlas device producer must be listed on the row.

Authored quantization and the virtual quantizer diagnostic use `TileReduction` in `vpu_image.py` for row and column extrema, VPU carries across tiles, and one aligned scalar load of the two extrema. The tile row binds `x` and declares the tensor or head axes. The diagnostic starts with already resolved groups. Its exceptional finite-only scan reads the group's original BF16 words. `_StagedProgram` interleaves pointwise and row reductions on pre-grouped `chunk_rows` inputs. It gathers rounded partials in logical order and applies each step's BF16 pad. Staged sequences bind `x`, any named `w` and `b` tensors, and the automatic BF16 `inv_n` when declared. The independent evaluator works on the same logical groups. The native binding's row lowering, exponent-restoration scale construction, exact-float domain reductions, and seeded contraction reductions retain their own kernels.

Authored softmax, LayerNorm, and single-site RMSNorm require the captured chip BF16 policy and a matched source computation. Their caller validates the axis or normalized suffix, selects the affine operands, resolves epsilon, and lays the inputs out as logical groups. The shared staged plan packs widths through 32 one group per tile row and gives each wider group ceil(width / 1024) consecutive tiles. Each reduction pads its own logical lanes. The second LayerNorm sum restores zero in the tail after squaring the centered input. The authored rows use the shared staged builder and logical evaluator.

The authored layout rows bind saved `permute`, `transpose`, and `cat` operations to their imported operands, results, and axes. BF16 permutations and BF16 or FP32 concats use counted, aligned DMA runs that preserve whole elements. An aligned uint8 swap of the last two physical axes uses counted 32×32 XLU tiles. If the full XLU image exceeds the per-launch instruction budget, Atlas can prove a smaller image and dispatch it on disjoint batches of complete matrices. A live layout moves only after the image passes the memory window, instruction, and timing checks. The shared reference source check verifies the claims and evaluates the saved layout on its logical element bits.

Atlas supplies the region plan today through a priority order and a selected fusion list. That grouping is temporary. Its replacement is declared implementation families with Merlin selecting the cover.

Authored casts use the imported ATen operation with a parallel identity map, one typed `arith.truncf` or `arith.extf`, and a fresh result. The exact-float publisher bounds and checks each slice with the same native emitter used for standalone exact-float requests. In DDR, when fewer launches result, slices may extend past the staging window up to the instruction budget; they are layout optional in the linked-DDR retry below. A refusal of any of them halves the streamed frame, and the windowed slices remain once the frame reaches the window envelope or no longer saves a launch. Atlas uses unsigned word arithmetic for FP32-to-BF16 round-to-nearest-even and canonicalizes FP32 NaNs to C10's `0x7fc0`. BF16-to-FP32 shifts the raw word left by 16, preserving NaN payloads and signed zeros. Merlin keeps slice results in its application workspace until the full invocation succeeds.

An authenticated cast can share an authored FP32 pointwise image when its widened
result feeds only that row or the row's FP32 result feeds only the narrowing
cast. The image reads or writes dense BF16 at that boundary and uses the
standalone conversion arithmetic. The compiler commits the coverage only after
the folded image passes the DMA, timing, memory and instruction-count checks.

Authored live gathers bind one dense leading-axis INT64 index tensor to the
imported embedding or advanced-index body. The image DMA-loads the indices
into VMEM and reads each as two scalar words. The preflight checks both words
before any table access. Embedding admits nonnegative indices and advanced
indexing also supports the source's negative-index wrapping. An invalid slice
stores a nonzero status word and skips every data transfer to the result.
The caller reads the logical result only after every slice returns zero.

Aligned rows use counted row DMA. Four-byte rows use an aligned beat and a
scalar extract, or a VMEM lookup when the complete table fits in a 2 KiB slot.
The latter groups output rows into aligned DMA stores. Placement caps
row-wise DMA at 64 indices and cached lookups at 131,072 indices. A cached
lookup halves its slice until the shared image gate proves it. The gate proves
the actual trip counts, transfer bounds and instruction budget for each
published slice.

## Numerics

Authored FP32 addition lowers to scalar integer instructions. Capture binds both saved tensor operands
and the static broadcast maps. Placement requires the same operands and an ordinary parallel add, with
only the importer's exact BF16 promotion allowed when one operand is BF16. The image widens such a
word by shifting it left 16 bits, aligns the operands with guard, round and sticky bits, and rounds once
to nearest, ties to even. Signed zero, subnormals and finite overflow follow FP32 arithmetic. NaN
operands and opposite infinities set the device status and the caller refuses the result. The terminal
QK image retains its BF16 transport, while the separate add handles general FP32 results and projected
mask loads. Subtraction uses the same image arithmetic with the right operand sign bit inverted.
Projected FP32 multiplication retains the complete 48-bit significand product in two scalar words. It then rounds
once after normalization and, for a subnormal result, exponent adjustment. It refuses NaN operands
and zero times infinity. Binary rows preserve the source's individual rounding points.

Authored activation quantize places fixed tensor scales and BF16 dynamic head scales with `ref` arithmetic and `uint8` codes on Atlas. For a static FP32 source, each tile rounds the original FP32 words to BF16 with ties to even and canonicalizes NaNs before PACK. The chunks all use the declared tensor exponent and stitch the codes in source order.

A dynamic launch carries at most 256 heads. When a whole head exceeds the launch budget, two full-tile halves can each publish an unsigned finite BF16 absolute maximum. The authored phase relays the aligned records through the existing memory callbacks after each launch completes. The PACK image merges the two maxima for each head, writes its exact signed exponent, and uses that exponent for all of its tiles. A zero maximum also represents an all-nonfinite half. The DMA declaration includes the reduction and PACK transfers and the extra scan cost for each exceptional half.

Each image must pass the lowered functional instruction proof before device placement (128,000,000 instructions by default, the per-launch budget of the Penguin exactness check). Saved publications replay under the limit they were proved under, which is the frozen 1,000,000 unless a row-block schedule or counted route records its own. The host packer handles plans that fail qualification and dynamic tensor scales. The host poll budget is an estimate-based hang guard, not a completion proof. A host waits `ceil(4 × 1,078 × B / 56)` polls, 77 per proved instruction, before it reports `TIMEOUT`. F2 TL100 measured at most 1,078 Atlas cycles per retired instruction as a whole-run average and 56.03 Atlas cycles per poll as an average over one kit, and 4 is the margin, so a false timeout needs more than 4,312 Atlas cycles per proved instruction. A timed-out launch returns `TIMEOUT` and the host reads no output; Penguin and the F2 runner keep their own outer limits. In an authored deployment, B is the largest `launch_instruction_bound` of any placed image, resident images included. That bound already holds the two resident entry instructions, so the default maximum is 9,856,000,000 polls. A provider deployment reads B from every instruction proof of every placed image, refuses an image without an admitted proof, and adds the two entry instructions once under IMEM residency. Until their integration checks run on the current Merlin, provider placement, counted row-block publication, replay, and export, and counted quantized C export refuse an effective per-launch limit above 1,000,000 before they import anything else. The refusal names both limits and asks for an execution instruction limit of 1,000,000 or an authored deployment; authored deployments are not restricted. The budget must fit the RV64 host's 64-bit `size_t`, and the generated header asserts it. New v2 restoration proofs still record `default_functional_instruction_limit: 1000000` and `instruction_limit_source: explicit_invocation_execution_budget`; nothing reads these fields, and changing them would change v2 proof bytes.

Each admitted device route declares its arithmetic, and admission refuses inputs outside the declared domain. Authored MXU1 contractions keep the ascending K32 order and the BF16 readout after each K32 step. The final image multiplies the raw readout by the BF16 power-of-two scale and applies any intrinsic bias with truncating BF16 add. QK, PV, and bias-free linears with an FP32 result widen the scaled BF16 words to FP32. The first image that needs a scale or bias slice DMA-loads its 32 BF16 channels from the declared device window and broadcasts the words into a program VMEM slot. Terminal images for the slice's row tiles reuse the slot. The [numerical contract](fp8-numerical-contract.md#authored-deployment-readout) defines the admitted exponents and results. The [K32 domain proof](already-quantized-k32-domain.md) bounds every intermediate readout, and the [PACK scale audit](pack-scale-domain.md) covers the raw scale codes.

When an authenticated FP32 multiply by `0.125` is the sole reader of a QK result, the terminal image still rounds the intrinsic scale to BF16 first. The VPU then multiplies each readout word by BF16 `2^-3`, which is exact for signed zeros and for finite words with a biased exponent of at least four, so widening the resulting words gives the exact FP32 product. Eight more BF16 multiplies, minimums, and subtractions make the result infinite for nonzero words below that exponent, and infinities and NaNs stay non-finite, so any other word signals the existing readout refusal. A finite product cannot overflow because the scale is less than one.

When a QK or PV reduction fits one image, consecutive output tiles run in one launch, across matrices with different scales. The host stages each tile's operand panels and scale slice in the packed input area, and a counted loop in the image loads each tile's scale as column streams do, computes the tiles in order with the unchanged arithmetic, and stores each result tile. The image gate proves the run against the instruction budget, selected memory, and IMEM. When the gate or a DDR layout refusal rejects a run, the planner tries smaller runs, and each tile keeps its own launch only when no run of two or more tiles is admitted.

A packed contraction image reads every operand panel and writes every result frame by DMA through private staging, so in DDR its boundary may extend past the 262,144-byte input window. There, consecutive output tiles of one column slice run in one image up to the largest count the image gate admits, and a reduction that the window would split into seeded segments runs whole in one image. On chip, the windows are device memory, and both bounds stay. A refused image keeps the windowed schedule.

In DDR, consecutive 32-column slices of one contraction also share a launch. A counted loop in the image repeats one row batch per slice: each slice loads its own weight panels, scale, and bias, reads the row batch's activation panels from one frame that the host writes once per launch, and applies the unchanged unseeded reduction and terminal readout, so every output word is the same as with one launch per slice. The resident side frame keeps the last slice's scale and bias. The planner first tries every slice in one run and otherwise bisects for a width whose run and column tail the image gate proves against the instruction budget, IMEM, and every DMA span in the deployment memory. Both publication passes consider column streams for eligible dense-weight contractions. When a call has more row tiles than one row batch admits, one image can instead repeat the slice loop for each of several equal row batches, each reading its own activation panels; the planner takes it only when it needs no more launches than one launch per row batch. The packed pass keeps resident weights at one slice per image. A dense-weight call is eligible only with at least two slices, an admissible unseeded row schedule, and a passing image proof. If the complete DDR publication layout then exceeds the window, publication retries with half the refused width for that row batch. Below two slices it keeps one launch per slice. When neither pass fits, publication reports the first overflow with the last one as its context.

These DDR images may exceed what the boundary window admits: row batches and QK or PV runs longer than the window bound, whole reductions, column streams, and cast slices. Each is layout optional. When the linked layout of workspace, public buffers, parameters, and instruction images overflows DDR, publication refuses the placed layout-optional image with the largest staging footprint and plans the application again through the image gate. Refusals from every planner share one set, and each planner reads only its own key type. A column stream then halves its width, and the other planners skip the refused image and settle on a smaller count. A cast uses its streamed slices only when every one of them, tail included, passes the image gate and no layout refusal names it; otherwise it halves the streamed frame and tries again, and it keeps its windowed slices once the frame reaches the window envelope or no longer saves a launch. This repeats until the layout fits or only the windowed schedule remains. Allocations are checked against the window before parameter rebinding, and the layout including images is checked after it.

Pointwise VPU images, FP32 pointwise rows, and staged row reductions also stream beyond the indexed tile windows in DDR. The planner first proves the existing indexed schedule, then grows a counted DMA loop through private staging until the shared image gate refuses it or the whole call fits, then evens the count over the same number of launches when the gate admits that. Each iteration runs the same pointwise sequence or complete staged row reduction, including its masks and rounding boundaries. On chip the indexed schedule stays; a refused stream keeps the last proved schedule. Each stream is layout optional in the same linked-DDR retry: a refused stream halves its bound like a column stream, down to the indexed schedule. A streamed staged reduction reloads its masks in every group, and its published DMA bytes count them that way.

When no larger count cuts launches, the planner also proves the stream at the indexed count of two or more tiles or groups and keeps it when its image is smaller; a staged stream must also move no more DMA bytes, so masked reductions of several groups keep the indexed image. The stream is layout optional in the same retry, and a refusal keeps the indexed image. Because smaller images can let a linked layout fit, a plan that keeps any such stream is checked against the indexed plan: publication sizes the layout once more without same-count streams, and if that search refuses different images, it publishes again from the indexed plan's refusals; if the indexed plan does not fit, publication reports its overflow. Launches and DMA bytes then equal the indexed plan's, and only image words change.

No schedule on this page changes arithmetic. Each one changes only where operands live or how often they are loaded, and each candidate still passes the instruction-memory, allocation, DMA, timing, and publication checks that the default schedule passes. A candidate that fails a check is refused, not relaxed.

## Pipelines

`--native-pipeline mandatory` is the default and the only pipeline deploy uses. `--native-pipeline optimized` reschedules the program; only the compiler verifiers and encoding checks examine the rescheduled program, while the native semantic checks run on the mandatory lowering of the same virtual program. See [native binding](native-merlin-binding.md) for the full option list.

## Optional schedules

These are off by default. Each is a field of `CodegenOptions` in `python/atlas_mlir_native/options.py`, so each enters the compilation identity and the materialization cache key. Pass the same flags to `native-verify` as to `native-compile`.

| Option | What it changes |
| --- | --- |
| `--quantized-operand-reuse row-cache` | Keeps an FP8 activation row in VMEM across output-column tiles, up to 64 K32 tiles. |
| `--quantized-operand-reuse prefix-cache` | As `row-cache`, and for wider rows keeps the first 64 tiles and streams the rest in order. |
| `--quantized-operand-reuse wide-cache` | Keeps up to 192 K32 activation tiles (192 KiB); longer rows cache a bounded prefix. |
| `--quantized-operand-reuse paired-cache` | Processes pairs of M32 tile rows so each weight column loads once for both rows (at most 96 KiB of slots). |
| `--quantized-operand-reuse panel-cache` | Chooses a panel of 2, 4, 8, 16, or 32 tile rows by weight and partial-result traffic. |
| `--looped-operand-reuse resident-a` | Keeps up to 24 activation tiles in registers across the N loop; requires the mandatory pipeline. |
| `--staging-storage vmem` or `vmem-inputs` | Moves private BF16 intermediates, and with `vmem-inputs` repeated immutable inputs, into invocation-local VMEM. |

The selection rules use tensor shapes, layouts, and resource limits only. No model name, calibration value, or observed input enters a selection.

## Recipe

Atlas declares no recipe. Deploy uses the mandatory pipeline and places every window in Merlin's memory budget of a declared region (see [deployment.md](deployment.md)).

## Measured effect

These numbers come from Rust-model runs with RTL numerics on earlier branches. They were not rerun on this head, and none ran on silicon.

| Fixture | Baseline | With the earlier dispatch-reduction recipe and later folds |
| --- | --- | --- |
| One TinyLlama decoder layer | 226,725,080 cycles, 586 dispatches | 82,772,819 cycles, 59 dispatches |
| One SmolVLA vision block | not recorded on the same basis | 766,046,001 cycles, 147 dispatches |

Every output word of both fixtures matched the independent selected-arithmetic reference in those runs.

## Open work

One dispatch per layer is not reached. The distinct images of one layer total more than the 131,072-byte IMEM, and adjacent kernels disagree on physical layout and lifetime, so they cannot be concatenated without a shared layout contract.

The optimized pipeline and its switches follow separately, once the board spill limit is fixed.

The priority order and fusion list are replaced by declared families with Merlin selecting the cover, as stated above.

### Shared static activation quantization

After authenticating the original calls and before placement, the authored importer declares static tensor quantizers to Merlin's common subexpression pass.
Merlin requires a pure operation with identical SSA operands, typed results, properties, and attributes except for source locations.
Both codes and exponents remain live through their last readers.
The deployment lists all original source sites with their corresponding reference sites in order, and the independent evaluator still evaluates the original calls.

### Inverse BF16 transposes

After quantizer sharing, the importer offers authenticated BF16 permutations to Merlin's layout library.
The source must be a contiguous input, a checked cast result, or an ordered reshape of a linear result.
Merlin requires a block free of unknown effects and writes, private destinations, and an exact inverse at every use of the first transpose.
It replaces all readers of the restored value, including ordered returns, before placement computes buffer lifetimes.
The mixed program records the first site for each removed inverse in `inverse_transposes`.
The captured program and independent evaluator retain the original operations.
A transpose with additional imported result identities stays in place.
Reloading a program without the map preserves its original copies. With a map, the importer repeats the proof and checks every recorded site.
