# DEC9 FP32 rows, round 16

**DESIGN16.** Making every immutable operand resident requires representation-aware placement and address generation across contractions and vector routes. This exceeds the roughly 150-line limit; no compiler or Merlin runtime change is included. The three reviewed compiler commits remain unchanged.

TinyLlama re-stages **2,086,412,800 B per invocation** from dense sources in the existing immutable parameter area to shared DMA scratch. The copies that Atlas consumes usually use a different physical layout. FP8 weight panels account for **2,068,840,448 B** of those writes across 155 tensors. They are staged twice, once for each 32-row group in the 64-token call. The same pattern occurs in SmolVLA prefix, SmolVLA denoise, and DiT step. [Named tensor ledger](receipts/round16/before-tensors.tsv) · [TinyLlama phase and address ledger](receipts/round16/before-tinyllama-staging.tsv)

Storing a second packed copy of TinyLlama’s FP8 weights would take **1,034,420,224 B**, against **696,487,456 B** free in the existing target window after data and image reservations. The copy alone exceeds the available space by **337,932,768 B**. Each of the 155 dense sources has exactly one device linear consumer, so publishing only the packed representation can reclaim the dense space. Doing that requires a new binding for weights and a corresponding proof of the final DMA addresses, as do the other parameter formats. That exceeds the round’s roughly 150-line implementation scope. Candidate measurements require that implementation. [Parameter window and two-call counts](receipts/round16/before-tinyllama-host.json) · [Weight consumers](receipts/round16/before-weight-consumers.json)

## TinyLlama parameter inventory

The names below are exact except that `N` ranges from 0 through 21 and the grouped names expand as indicated. Every listed source is already in the **1,101,991,552 B** one-time load. The table counts the physically emitted writes for each individual tensor. [Per-phase trace](receipts/round16/before-tinyllama-staging.tsv)

| Tensor | Tensors | Dense B each | Writes per tensor per call | B per write | Total B per call |
| --- | ---: | ---: | ---: | ---: | ---: |
| `model.model.layers.N.self_attn.{q,o}_proj.weight_codes` | 44 | 4,194,304 | 8,192 | 1,024 | 369,098,752 |
| `model.model.layers.N.self_attn.{k,v}_proj.weight_codes` | 44 | 524,288 | 1,024 | 1,024 | 46,137,344 |
| `model.model.layers.N.mlp.{gate,up,down}_proj.weight_codes` | 66 | 11,534,336 | 22,528 | 1,024 | 1,522,532,352 |
| `model.lm_head.weight_codes` | 1 | 65,536,000 | 128,000 | 1,024 | 131,072,000 |
| `model.model.layers.N.{input,post_attention}_layernorm.weight` | 44 | 4,096 | 128 | 2,048 | 11,534,336 |
| `model.model.norm.weight` | 1 | 4,096 | 128 | 2,048 | 262,144 |
| `_atlas_constant_where` | 1 | 8,192 | 5,632 | 1,024 | 5,767,168 |
| `model.model.rotary_emb.inv_freq` | 1 | 128 | 4 | 2,048 | 8,192 |
| `_atlas_constant_unsqueeze_10` | 1 | 512 | 1 | 512 | 512 |
| **Total** | **203** | | | | **2,086,412,800** |

- **Weight layouts.** The host packs each column block and K32 panel into a 32×32 byte register tile, padding edge tiles as needed. `atlas_tile_*` writes each panel to the same small operand ports, including the first weight port at `0x90000400`. The physical panels are absent from the resident blob. The same weight panel is written for both activation row groups, and different layers reuse the same staging addresses.
- **Vector layouts.** The normalization weights and rotary inverse frequencies are broadcast into the vector operand layout. The attention mask `_atlas_constant_where` is expanded to head tiles in each of 22 masked-score phases. These generated copies also reuse the vector staging ports. The 512-byte `_atlas_constant_unsqueeze_10` cast input uses a direct copy to its fixed scratch port. The three resident embedding tables continue to use their placed addresses and contribute zero re-staging writes.
- **Runtime-derived values and image constants.** Outside the **2,086,412,800 B** above, the driver writes **852,480 B** of packed scales from fixed activation exponents and the 155 resident weight-exponent tensors. It also stages **40,960 B** derived through the closed rotary path. `to_2` produces a 256 B FP32 position tensor staged in four 2,048 B broadcasts, and `cos` and `sin` each produce 16,384 B FP32 tensors staged in eight 2,048 B writes. The driver writes **33,792 B** from compiler literals and masks, and another **90,112 B** of scales depend on live operands. [Generated write phases](receipts/round16/before-tinyllama-staging.tsv) · [Two-call categories](receipts/round16/before-tinyllama-host.json)

## Four-model measurements

Each baseline runs two invocations of the generated C driver, loading the sealed parameter blob once. The counter measures data writes and reads at the tile I/O callbacks. Acknowledged launches and zero-filled device readbacks exercise the finite schedule and match the published launch counts. Device DMA comes from separate RTL Penguin `6184baa` image executions weighted by that schedule. The fresh deployment and per-image replay records matched round 15 for all four models. No candidate was implemented, so after-change transfers are unmeasured. The table reports both baseline invocations, which have identical data-transfer totals. The sealed counters and staging categories pass the independent reconciliation in [models-audit.log](receipts/round16/models-audit.log). [Measurement ledger](receipts/round16/before-models.tsv) · [Host counter](scripts/round16/host-transfers.py) · [Model publication and replay](scripts/round16/model.py)

| Model | Atlas IDs | Host-only IDs | Launches | DMA load B | DMA store B | Host data write B/call | Host data read B/call |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TinyLlama logits | 1,140 | 493 | 41,673 | 4,506,048,768 | 286,168,800 | 4,484,574,464 | 285,912,668 |
| SmolVLA prefix | 2,100 | 382 | 599,931 | 22,673,367,616 | 5,790,612,896 | 22,621,532,544 | 5,788,482,091 |
| SmolVLA denoise | 1,079 | 298 | 18,505 | 596,096,896 | 117,678,432 | 579,036,928 | 117,134,004 |
| DiT step | 302 | 108 | 3,027 | 213,437,056 | 11,314,752 | 212,903,808 | 11,289,072 |

| Model | One-time parameter B | Re-staged parameter B/call | Weight panel B/call | Distinct weight panel B | Fixed scale B/call | Closed derivation B/call |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TinyLlama logits | 1,101,991,552 | 2,086,412,800 | 2,068,840,448 | 1,034,420,224 | 852,480 | 40,960 |
| SmolVLA prefix | 252,961,664 | 7,538,950,144 | 6,371,457,024 | 244,832,256 | 598,016 | 3,145,728 |
| SmolVLA denoise | 100,346,176 | 213,342,208 | 210,587,648 | 102,017,024 | 233,856 | 0 |
| DiT step | 100,861,568 | 101,251,648 | 100,564,992 | 100,564,992 | 94,784 | 0 |

- **SmolVLA prefix.** The driver stages 181 weight-code tensors. Of those, 73 are used by two linear phases. It also stages **1,167,493,120 B** of vector layouts, including **301,989,888 B** from each of the two folded attention masks. Two runtime-expanded views of the vision position embedding weight each incur 768 writes of 2,048 B. The available window has **191,755,040 B** free, so adding the packed weight copy would exceed it by **53,077,216 B**. [Phase and address trace](receipts/round16/before-smolvla-prefix-staging.tsv) · [Weight consumers](receipts/round16/before-weight-consumers.json)
- **SmolVLA denoise.** The driver stages 116 weight-code tensors and **2,754,560 B** of vector layouts from bias and normalization tensors. Panel padding increases the unique physical weight footprint by **2,193,664 B** over the dense codes. [Phase and address trace](receipts/round16/before-smolvla-denoise-staging.tsv)
- **DiT step.** The driver stages 34 weight-code tensors, **94,784 B** of packed bias, and **591,872 B** of vector layouts from the rotary caches and folded arange. Each physical weight panel is written once per call. Calls still overwrite the shared staging ports. [Phase and address trace](receipts/round16/before-dit-step-staging.tsv)

The host data totals exclude IMEM writes. The first and second invocations respectively wrote **445,540 / 333,424 B** to IMEM in TinyLlama, **741,380 / 779,044 B** in SmolVLA prefix, **203,996 / 95,932 B** in SmolVLA denoise, and **94,252 / 29,504 B** in DiT. Neither invocation wrote into the resident parameter section in any model. [TinyLlama](receipts/round16/before-tinyllama-host.json) · [Prefix](receipts/round16/before-smolvla-prefix-host.json) · [Denoise](receipts/round16/before-smolvla-denoise-host.json) · [DiT](receipts/round16/before-dit-step-host.json)
## Design

The existing parameter allocation is the right owner for both dense and device-ready immutable bytes. A gather image reads one contiguous table at a known address. Linear and convolution images instead read several 1,024-byte weight panels from fixed, interleaved activation and weight ports. The generated host code selects the weight column and K offset, packs the panel, and writes it to a port reused by other tiles and phases. `atlas_host_start` uses its buffer list for ownership and synchronization. The list supplies no operand addresses to the running program. Changing the buffer list alone would leave the image reading scratch. The vector generators also have compile-time port addresses and perform different broadcast, cast, padding, and lane-order transforms. [Authored allocation, packing, and dispatch](python/atlas_mlir_native/authored_application.py#L216) · [Host start](runtime/atlas_host.c#L310)

1. Plan immutable operands by authenticated source, physical layout, and consumer. Bind dense, aligned spans directly for DMA when the existing bytes match the port layout. Materialize FP8 panels, BF16 bias and vector layouts, fixed readout-scale words, and generated masks once where their bytes depend exclusively on compile-time inputs. Keep live exponent combinations staged. Reuse the FP8 packing rules in `quantized_resident.py`, which already serves the outlined counted contraction path. Retain dense originals only where a host consumer, return, or incompatible device layout needs them. Compute packed bytes and alignment before resolving addresses so the same allocation owns both representations and enforces capacity. [Existing counted FP8 packing](python/atlas_mlir_native/quantized_resident.py#L57)
2. Give authored contractions a counted weight address calculation within each phase's exact placed span. Preserve ascending K32 order, continuation accumulation, readout rounding, bias, and ragged zero padding. Keep image reuse within the phase by encoding the placed base and proving bounded column and K offsets. Bind vector and bias ports to the placed representations, keeping live buffers disjoint. An address-specific image per tile can establish correctness on a small test, but makes each changed operand address another image variant and can shift traffic from data writes to IMEM uploads. The existing gather generator demonstrates checked computed DMA addresses. This lane did not need to assume a new Merlin launch ABI to design the counted approach. [Computed-address gather](python/atlas_mlir_native/live_gather_device.py#L17)
3. Prove the final-address images through `ImageSelection`, including memory spans, DMA ordering, delay floors, and the instruction budget. Match the same addresses in image plans, launch ownership buffers, and the exactness checker's device preload. Preserve the independent source oracle. Test multi-column, multi-row, multi-K, biased, ragged, and reused inputs and a capacity refusal. Run each generated driver twice on one sealed parameter load, compare actual write and read callbacks and IMEM words, then repeat the four-model replay and the 29 executed kit pairs. [Shared image gate](python/atlas_mlir_native/authored_images.py#L58) · [Exactness preload](python/atlas_mlir/exactness/check_model.py#L167)

## Review

REVIEW-10 gave `484a8cb`, `3bb228b`, and `3a1a53a` a GO with no amendments requested. The independent boundary runs passed 155, 161, and 161 tests respectively. Each run skipped three capture tests for unavailable fixtures and deselected two refusal-message assertions reproduced on `425f2af`. [REVIEW-10](../../fp32-review/REVIEW-10.md)

## Kit exactness and cleanup

All **29** positive kits are EXACT. All **29** executed one-byte mutations changed the output and matched the integration mutation hashes. The audit verified the same executable and instruction images within each pair, unchanged independent expected outputs, bounds-checked DMA, and **89** distinct images through the delay and DMA-ring gates. Twenty-six pairs used the stock checker; GELU-after-bias, quick GELU, and scalar multiply used the compact executed checker. [Kit ledger](receipts/round16/kits.tsv) · [Executed receipts](receipts/round16/kit-executions.json) · [Kit audit](receipts/round16/kits-audit.log)

The round's model and kit build, fixture, and replay scratch was removed after sealing the receipts. The shared compiler and Penguin binaries retain their prior digests. [Cleanup ledger](receipts/round16/cleanup.tsv) · [Retained tools](receipts/round16/tools-retained.log)
