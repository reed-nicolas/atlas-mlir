# Atlas compiler design

This page explains how a model reaches Atlas, who decides what, and which optional schedules exist. It replaces the earlier per-optimization notes.

## Flow

1. An atlas-torchao export carries FP8 codes and int32 exponents.
2. model2MLIR captures it, and Merlin's application compiler partitions the graph into host and device regions.
3. The Atlas native provider (`python/atlas_mlir_native`) admits each device region under the [FP8 numerical contract](fp8-numerical-contract.md) and lowers it to Atlas virtual SSA.
4. `atlas-opt` lowers virtual SSA to machine IR, and `atlas-emit` writes the instruction words ([compiler pipeline](compiler-pipeline.md)).
5. Merlin's runtime links the host and device regions. The generated host C launches the Atlas images ([host launch](host-launch.md)).
6. `atlascc deploy` drives compilation, links the host ELF, checks the outputs against the reference evaluator, and writes a kit ([deployment](deployment.md)). Exactness here covers the chip numerical profile in Penguin. Penguin at `6184baa` leaves RTL timing unverified for same-path vector loads or stores issued less than 34 cycles apart.

Exports that are already quantized keep their codes and exponents unchanged ([already-quantized intake](already-quantized-intake.md)).

The reference evaluator recomputes each output from the source graph and the saved tensors. It reads placement metadata to choose device arithmetic, and it shares the family rows in `families.py` and the layout rules in `layout_transport.py` with the compiler, so it is independent of the emitted programs but not of those rules.

## Who decides what

Merlin owns the target-neutral parts: capture, the semantic graph, partitioning, liveness, placement, residency planning, host math, and the host C.

Atlas owns the device facts: the device families and their admission rules, the FP8 contract, tile sizes and memory capacities, the lowering of each admitted region, and every instruction word.

The authored path declares the Atlas families in `python/atlas_mlir_native/families.py`, rows of plain data that the compiler, the VPU emitter, and the reference evaluator read. The older `_FAMILIES` in `compiler_interface.py` is built on `merlin.compiler.backend`, which the pinned Merlin no longer has, so it is not the live declaration. A row with a `lowered` pattern runs each admitted standalone BF16 instance as its own VPU device region. The instance is a chain of parallel linalg.generic ops over one source site, with the row's body ops and a fresh tensor.empty per stage. Each stage is the previous stage's only reader. The first stage takes distinct BF16 inputs in source order. VADD and VMUL admit static singleton-head, singleton-token, trailing-feature, and NCHW channel maps alongside identity maps. They can also bind a same-site, single-use scalar constant and splat when the saved source has an exact BF16 literal and matching BF16 tensor boundaries. That operand lives in the image and occupies no input DMA slot. The reference checks the maps and literal against the source before running the same row. A direct Atlas device producer must be listed on the row.

Authored quantization and the virtual quantizer diagnostic use `TileReduction` in `vpu_image.py` for row and column extrema, VPU carries across tiles, and one aligned scalar load of the two extrema. The tile row binds `x` and declares the tensor or head axes. The diagnostic starts with already resolved groups. Its exceptional finite-only scan reads the group's original BF16 words. `_StagedProgram` interleaves pointwise and row reductions on pre-grouped `chunk_rows` inputs. It gathers rounded partials in logical order and applies each step's BF16 pad. Staged sequences bind `x`, any named `w` and `b` tensors, and the automatic BF16 `inv_n` when declared. The independent evaluator works on the same logical groups. The native binding's row lowering, exponent-restoration scale construction, exact-float domain reductions, and seeded contraction reductions retain their own kernels.

Authored softmax, LayerNorm, and RMSNorm require the captured chip BF16 policy and a matched source computation. Their caller validates the axis or normalized suffix, selects the affine operands, resolves epsilon, and lays the inputs out as logical groups. The shared staged plan packs widths through 32 one group per tile row and gives each wider group ceil(width / 1024) consecutive tiles. Each reduction pads its own logical lanes. The second LayerNorm sum restores zero in the tail after squaring the centered input. The authored rows use the shared staged builder and logical evaluator. Capture can bind the [standalone rows](merlin-oot.md#standalone-rows) before lowering, including an RMSNorm expressed with a private last-axis mean. The feature weight multiply remains separate.

The authored layout rows bind saved `permute`, `transpose`, and `cat` operations to their imported operands, results, and axes. BF16 permutations and BF16 or FP32 concats use counted, aligned DMA runs that preserve whole elements. An aligned uint8 swap of the last two physical axes uses counted 32×32 XLU tiles. If the full XLU image exceeds the per-launch instruction budget, Atlas can prove a smaller image and dispatch it on disjoint batches of complete matrices. A live layout moves only after the image passes the memory window, instruction, and timing checks. The shared reference source check verifies the claims and evaluates the saved layout on its logical element bits.

For a last-axis BF16 concat of a negated high half and a materialized low half, Merlin checks the declared operand order, shared base, and private intermediates. Atlas admits equal, unit-stride halves with aligned rows. One counted image subtracts the high words from BF16 zero and copies the low words to their final positions. The image must reproduce the standalone negation digest and preserve every copied word. Otherwise the separate operations remain available.

For a private BF16 rotation followed by a product and a sum with the unrotated product, Merlin can select the larger window at the add. Both tables must have the rank-four input shape or broadcast over heads independently. Each aligned half must fit a BF16 register. The image reads both halves once per row, subtracts high from positive zero, rounds the products separately, and adds them in source order. Only the sum leaves the image. The reference still evaluates the original source families and checks both operand maps. Refusing the larger window leaves the half rotation available.

For dense leading-axis gathers with one runtime INT64 index tensor, Atlas authenticates both source edges and the complete imported computation. Merlin can select the private empty and gather under the window policy. Static index maps keep their separate lowering. Live rows use counted DMA for power-of-two widths from 32 to 2,048 bytes. Four-byte rows use a scalar extract from a 32-byte beat or a cached table of at most 2,048 bytes. The admitted counts are at most 64 indices for row DMA and 131,072 for cached lookups.

Atlas proves every aligned slice, including the tail, before placing the call. A refusal halves the batch in aligned units and retries the whole schedule. Failure at the minimum keeps the original route. Binding a DDR table to its immutable parameter address requires a fresh image proof. Each image checks both words of every index before reading rows. Embedding forbids negatives. Tensor indexing accepts negative indices down to minus the extent. Split calls and caller-staged tables also check all indices before staging. The caller reads the private result only after every slice reports success.

Atlas supplies the region plan today through a priority order and a selected fusion list. That grouping is temporary. Its replacement is declared implementation families with Merlin selecting the cover.

Authored casts use the imported ATen operation with a parallel identity map, one typed `arith.truncf` or `arith.extf`, and a fresh result. The exact-float publisher bounds and checks each slice with the same native emitter used for standalone exact-float requests. In DDR, Atlas tries a larger cast frame only when it saves launches. If a slice fails its proof or the linked layout overflows, the planner halves the frame and retries above the original window size. It retains the window schedule when no smaller stream saves a launch. Atlas uses unsigned word arithmetic for FP32-to-BF16 round-to-nearest-even and canonicalizes FP32 NaNs to C10's `0x7fc0`. BF16-to-FP32 shifts the raw word left by 16, preserving NaN payloads and signed zeros. Merlin keeps slice results in its application workspace until the full invocation succeeds.

An authenticated cast can share an authored FP32 pointwise image when its widened
result feeds only that row or the row's FP32 result feeds only the narrowing
cast. The image reads or writes dense BF16 at that boundary and uses the
standalone conversion arithmetic. The compiler commits the coverage only after
the folded image passes the DMA, timing, memory and instruction-count checks.

For a private split rotation, Merlin can select a single window from the BF16 input through the final BF16 cast. The two 32-wide views of the widened input feed four FP32 products. The image loads both coefficient rows once per token, keeps separately rounded products in scratch, and computes low times cosine minus high times sine and high times cosine plus low times sine. It narrows once and checks the accumulated invalid flag before publishing the result. An escaping intermediate or a failed image proof leaves the original operations available.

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

For FP32 binary rows, Atlas proves a tile count within the selected I/O windows. On DDR it also tries larger frames when they reduce the launch count. It evens the slices when the proof admits that width and retries a smaller frame if the linked layout overflows.

Authored activation quantize places fixed tensor scales and BF16 dynamic head scales with `ref` arithmetic and `uint8` codes on Atlas. For a static FP32 source, each tile rounds the original FP32 words to BF16 with ties to even and canonicalizes NaNs before PACK. The chunks all use the declared tensor exponent and stitch the codes in source order.

A dynamic launch carries at most 256 heads. When a whole head exceeds the launch budget, two full-tile halves can each publish an unsigned finite BF16 absolute maximum. The authored phase relays the aligned records through the existing memory callbacks after each launch completes. The PACK image merges the two maxima for each head, writes its exact signed exponent, and uses that exponent for all of its tiles. A zero maximum also represents an all-nonfinite half. The DMA declaration includes the reduction and PACK transfers and the extra scan cost for each exceptional half.

Each authored image must pass the lowered functional instruction proof before device placement. The default is 128,000,000 dynamic instructions per launch, including two instructions for possible resident entry. Penguin uses the same instruction ceiling. The host packer handles plans that fail qualification and dynamic tensor scales.

The host poll budget is an F2 estimate. The largest observed whole-run average was 1,078 Atlas cycles per retired instruction. One kit averaged 56.03 cycles per poll. Using 56 and a fourfold margin gives 77 polls per instruction. The host uses the larger of 10,000,000 polls and 77 times the largest proved launch bound among placed images after parameter binding, including resident variants. The default maximum is 9,856,000,000 polls. Missing or invalid bounds, a budget that exceeds RV64 size_t, and a shorter caller wait are refused. Authored launches use the estimate as an idle guard. Each running status or newly observed retirement restarts the budget. A halted device without confirmed completion can time out. A device stuck running requires external supervision. The host propagates failures before reading results.

The legacy native provider and counted quantized paths require Merlin APIs missing on this pin. They refuse limits above 1,000,000 before loading those APIs. Their saved schedules retain the recorded limit, and versioned proofs retain their original default field. Provider placement requires admitted bounds for every program and adds two entry instructions once for IMEM residency.

Each admitted device route declares its arithmetic, and admission refuses inputs outside the declared domain. Authored MXU1 contractions keep the ascending K32 order and the BF16 readout after each K32 step. The final image multiplies the raw readout by the BF16 power-of-two scale and applies any intrinsic bias with truncating BF16 add. QK, PV, and bias-free linears with an FP32 result widen the scaled BF16 words to FP32. Outside counted streams, the first image that needs a scale or bias slice DMA-loads its 32 BF16 channels from the declared device window and broadcasts the words into a program VMEM slot. Terminal images for the slice's row tiles reuse the slot. The [numerical contract](fp8-numerical-contract.md#authored-deployment-readout) defines the admitted exponents and results. The [K32 domain proof](already-quantized-k32-domain.md) bounds every intermediate readout, and the [PACK scale audit](pack-scale-domain.md) covers the raw scale codes.

When an authenticated FP32 multiply by `0.125` is the sole reader of a QK result, the terminal image still rounds the intrinsic scale to BF16 first. The VPU then multiplies each readout word by BF16 `2^-3`, which is exact for signed zeros and for finite words with a biased exponent of at least four, so widening the resulting words gives the exact FP32 product. Eight more BF16 multiplies, minimums, and subtractions make the result infinite for nonzero words below that exponent, and infinities and NaNs stay non-finite, so any other word signals the existing readout refusal. A finite product cannot overflow because the scale is less than one.

Some authored matches admit one shape or literal set and refuse anything else: the QK fold only a multiply by `0.125`, the FP32 rotary update only a last dimension of 64 in two halves of 32 (`authored_rotary.py`), its trig multiply only the literal 1.0, and the constant integer rows only the literals in `reference_eval/constant_rows.py` (compare with 0 or 1, add 0, subtract 1). GELU with `approximate` none runs the same tanh arithmetic as `approximate` tanh, as the chip profile does, so both rows share one digest.

When a QK or PV reduction fits one image, a launch can span matrices with different scales. The host queues tiles in the driver context and stages both operand panels and a 64-byte scale slice per tile. The counted loop reloads each scale, computes the tiles in order, and stores each result tile. The image gate proves the run against the instruction budget, selected memory, and IMEM. When the gate or a DDR layout refusal rejects a run, the planner tries smaller runs, and each tile keeps its own launch only when no run of two or more tiles is admitted.

A packed contraction image reads every operand panel and writes every result frame by DMA through private staging, so in DDR its boundary may extend past the 262,144-byte input window. There, consecutive output tiles of one column slice run in one image up to the largest count the image gate admits, and a reduction that the window would split into seeded segments runs whole in one image. On chip, the windows are device memory, and both bounds stay. A refused image keeps the windowed schedule.

In DDR, consecutive 32-column slices of one contraction also share a launch. A counted loop in the image repeats one row batch per slice: each slice loads its own weight panels, scale, and bias, reads the row batch's activation panels from one frame that the host writes once per launch, and applies the unchanged unseeded reduction and terminal readout, so every output word is the same as with one launch per slice. The resident side frame keeps the last slice's scale and bias. The planner first tries every slice in one run and otherwise bisects for a width whose run and column tail the image gate proves against the instruction budget, IMEM, and every DMA span in the deployment memory. Both publication passes consider column streams for eligible dense-weight contractions. The packed pass keeps resident weights at one slice per image. A dense-weight call is eligible only with at least two slices, an admissible unseeded row schedule, and a passing image proof. If the complete DDR publication layout then exceeds the window, publication retries with half the refused width for that row batch. Below two slices it keeps one launch per slice. When neither pass fits, publication reports the first overflow with the last one as its context.

Within a column stream, Atlas can keep the first K32 panel and replace the remaining unrolled panels with a counted loop in virtual SSA. Each iteration carries the state token and each row's BF16 partial, advances the activation and weight addresses, and runs the same ordered operations. The scale and optional bias stay after the loop. Images with explicit weight or partial residency keep their original schedules. For either MXU, Atlas keeps the smaller image only when all continuations match with constant strides and the loop passes the image checks and instruction budget.

These DDR images may exceed what the boundary window admits: row batches and QK or PV runs longer than the window bound, whole reductions, and column streams. Each is layout optional. When the linked layout of workspace, public buffers, parameters, and instruction images overflows DDR, publication refuses the placed layout-optional image with the largest staging footprint and plans the application again through the image gate. Refusals from every planner share one set, and each planner reads only its own key type. A column stream then halves its width, and the other planners skip the refused image and settle on a smaller count. This repeats until the layout fits or only the windowed schedule remains. Allocations are checked against the window before parameter rebinding, and the layout including images is checked after it.

Pointwise VPU images and staged row reductions also stream beyond the indexed tile windows in DDR. The planner first proves the existing indexed schedule, then grows a counted DMA loop through private staging until the shared image gate refuses it or the whole call fits. Each iteration runs the same pointwise sequence or complete staged row reduction, including its masks and rounding boundaries. On chip the indexed schedule stays; a refused stream keeps the last proved schedule. Each stream is layout optional in the same linked-DDR retry: a refused stream halves its bound like a column stream, down to the indexed schedule. A streamed staged reduction reloads its masks in every group, and its published DMA bytes count them that way.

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

## Connected dispatch

The authored DDR path binds supported source operations to numerical tile contracts before calling Merlin's prepared-program pipeline. The Atlas design lists legal transitions. The OOT manifest advertises the chain schedule and the raw mappings. The design limits raw chains to whole programs, and the plan prefers chains. A partial raw cover keeps the existing tile route. Only the authenticated authored path enables quantizer, scaled product, sign clamp, and row reduction chains within a larger program. Merlin chooses the cover and writes one `merlin_iface.dispatch` per selected chain. Inspect `compiled/mixed/interface.mlir` and the dispatch search in `compiled/mixed/program.json` for the member sites, SSA edges, and reuse requests.

For a full 32 by 32 BF16 tile, the static reference quantizer returns E4M3 codes and an i32 exponent. MXU1 uses the codes and unmodified weight bytes. The scale computation consumes the same quantizer's exponent and the stored per-channel weight exponents. A scaled Linear can exit directly after one or two 32-channel readouts. For one readout, a following ReLU can also feed another quantizer without a host round trip. Adjacent branches can start from the same BF16 argument when the selected design declares `shared_input`. The image loads that tile once, preserves each branch's quantizer exponent and readout, and stores each yielded result in its own output range in definition order. Each selected chain produces one timed image. Any failed image proof stops compilation.

The default Atlas design keeps adjacent projections separate. To try the shared-input example, run `python "$MERLIN/examples/designs/atlas/experiments/shared_input.py" "$PWD/shared-input"` with a fresh output directory. Select it for that deployment with `MERLIN_OOT_DESIGN="$PWD/shared-input" atlascc deploy EXPORT -o OUT`. The two designs have separate authenticated recipes and replay plans.

The scaled product requires a bias and immutable parameters. Both admission and the independent evaluator read the scale and bias limits from the design numerics. Exponent sums in [-100, 95] keep the [K32 domain](already-quantized-k32-domain.md) within the normal BF16 range for every nonzero product. Bias magnitudes below BF16 word `0x7b00` exclude ambiguity at the upper bound. The device truncates the BF16 bias sum where FX rounds to nearest even. The device ReLU sign clamp maps negative zero and negative NaNs to positive zero where FX preserves them.

The authored DDR path also accepts an authorized last-axis RMSNorm or softmax followed by BF16 multiplication by a feature vector. The chip profile rounds FP32 softmax scores to BF16 at entry. The product rounds to BF16 with ties to even. A counted loop loads constant masks and the feature vector once per image launch. It writes the scaled result and, when observed, the original row to separate result slots in definition order. The compiler checks source operands, output order, and the image proofs before publication.

A standalone row that exceeds the tile windows can use the same counted loop. It tries one image first, then smaller groups if the image fails admission. It keeps the existing window schedule available. A selected chain always requires one admitted launch.

Other linear shapes, dynamic quantizers, on-chip placement, and forwarded views keep their existing routes. An intervening host scan separates two dispatches. A raw reduction chain uses the existing native tile compiler and carries the unchanged weight or rounded partial retention requests. The standalone raw compiler rejects mixed mappings, which require the authenticated authored parameter binding.

## Packed projections with GELU

The Merlin example `examples/designs/atlas/experiments/gelu_chain.py` exports a separate design with a BF16 GELU between a scaled, biased MXU1 tile and a static quantizer. The ordinary design keeps its existing replay identity. On the example design, the authored binding requires the standalone tanh approximation, its full BF16 table digest, and a 32 by 32 tile. Merlin selects the adjacent chain and retains the code and exponent edges of each quantizer. Atlas runs the same VPU steps as the standalone operation and restores the row layout before the second pack. Wider intermediate tensors and other activation contracts retain the existing routes.

## Product of two projections

The Merlin example `examples/designs/atlas/experiments/join.py` declares two adjacent projections of the same 32 by 32 BF16 input followed by a dense BF16 product. Each projection uses its own static exponent and scaled, biased MXU1 readout. The joined image loads the input once and multiplies the readouts in the original operand order. It returns any live intermediate before the product in definition order. A broadcast multiply retains its standalone route.

With this design, if a proposed image fails admission, the backend withdraws that chain at its specific sites and asks Merlin to select again. Each remaining chain still requires a single proved image. The backend checks the source bindings and exact operand order separately.
