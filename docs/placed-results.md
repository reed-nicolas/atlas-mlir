# Results of the placed deployments

36 of the 37 test models pass. In penguin-perfmodel, the program must match the [Atlas reference](../python/atlas_mlir/exactness/README.md) byte for byte on every stored input, and a run with one input byte changed must give another output. The reference shares the simulator's vector arithmetic, and it can differ from PyTorch's saved outputs. A separate board runner ran these programs on the chip on every stored input but two of `smolvla_denoise` ([known limits](#known-limits)), checked the output and the changed input in the same way, and timed them, at 500 MHz and 0.95 V with a memory link of 150 MHz, including the host's work. Every output was right in every run, but for `add_bias` ([known limits](#known-limits)). Its second input failed in every run at 500 MHz, so its changed input was not run.

## Models and versions

Of the 32 small models, 11 were built and run in penguin-perfmodel at `def3fa303` with Merlin `369087bbe`, and `gelu_tanh_after_bias` at `4f4de9ba7` with Merlin `097c49266`. The programs of the other 21 have changed since. `gelu_tanh_input`, `maxpool`, `silu_after_cat`, `decoder`, `dit_step`, and `smolvla_denoise` were built again at [`f4341b2a8`](https://github.com/reed-nicolas/atlas-mlir/commit/f4341b2a8248f8745033097c30a859b7ad0022a6) with Merlin `004226fe1`. `llama_attention`, `add_residual`, `qlinear`, `mul_scalar`, `quick_gelu`, `silu`, `silu_input`, and `mul_inputs` were built at [`278239801`](https://github.com/reed-nicolas/atlas-mlir/commit/278239801fa6ea40bbb1b37d97e872d1508f3b19) with Merlin `d270e8266`, and `qlinear_silu`, `qlinear_gelu_none`, `qlinear_gelu_tanh`, `two_mlp`, `torchao_linear`, `mlp_cumsum_mlp`, `attention`, `add_inputs`, `add_of_products`, and `mul_gate` at versions before it that give the same programs. `add_bias` has changed too, but its row keeps the older build, since the new one ran only at 450 MHz, in 79 ms against 113 ms before. Their table rows use those builds. The pull requests have changed compiler, deploy, and test code since these builds. All runs used model2MLIR `dcfe12ae1`, or `2f699c9e1` for the models built again, penguin-perfmodel `6184baa9c`, atlas-torchao `eea3faeed`, and LLVM 23.1.2.

The chip ran the files of these builds. For the 11 small models they were built at `4f4de9ba7` with Merlin `097c49266`, and the build at `def3fa303` gives the same programs and ELFs byte for byte. The build at `278239801` gives the same programs for every small model but `add_bias`. The four large models have no chip run of that version yet.

The modeled cycles of these 32 models are 12% higher together than at `819677ee1`, mostly because large transfers are now split into short ones of 32 bytes, and the model charges each of them. On the chip they take 51% less time together, and none is slower. `decoder`'s modeled cycles rose by 12% in the same way, from 43,094,573 with 8 launches, and its chip time fell from 1,170 to 467 ms. Modeled cycles are no estimate of chip time. For the 32 small models they come to 0.10 s at 500 MHz, and the chip takes 0.58 s with the host's work and the memory link. `smolvla_denoise` has 69 launches and takes 1.95 s on the chip, where an earlier version had 106 and took 13.1 s. Its modeled cycles fell by 2.6%.

| Model | Launches | Modeled cycles | DMA load | DMA store | Calls | On Atlas | Chip, ms | Of peak | Of the roofline | Earlier compiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qlinear_silu` | 1 | 4,730 | 3,072 | 2,048 | 9 | 3 of 3 | 0.19 | 0.0165% | 19.7% | 0.73 |
| `qlinear_gelu_none` | 1 | 4,965 | 3,072 | 2,048 | 12 | 3 of 3 | 0.19 | 0.0169% | 20.1% | 0.74 |
| `qlinear_gelu_tanh` | 1 | 4,965 | 3,072 | 2,048 | 12 | 3 of 3 | 0.20 | 0.0160% | 19.1% | 0.75 |
| `two_mlp` | 1 | 7,159 | 4,224 | 2,048 | 10 | 6 of 6 | 0.21 | 0.0311% | 23.5% | 0.74 |
| `torchao_linear` | 1 | 7,548 | 4,224 | 4,096 | 7 | 2 of 2 | 0.24 | 0.0262% | 25.1% | 0.90 |
| `mlp_cumsum_mlp` | 1 | 37,600 | 6,272 | 2,048 | 426 | 7 of 7 | 0.32 | 0.0200% | 15.2% | 1.3 |
| `qlinear_k32` | 1 | 92,748 | 34,688 | 61,440 | 91 | 2 of 2 | 1.1 | 0.00274% | 27.6% | 5.5 |
| `llama_attention` | 1 | 213,872 | 112,672 | 18,432 | 478 | 26 of 51 | 2.0 | 0.258% | 48.5% | 121 |
| `attention` | 1 | 213,980 | 112,672 | 18,432 | 478 | 26 of 51 | 2.0 | 0.258% | 48.5% | 121 |
| `rope` | 1 | 340,136 | 336,896 | 65,536 | 360 | 6 of 11 | 4.8 | 0.128% | 52.0% | 56.4 |
| `modulate` | 1 | 384,240 | 394,240 | 65,536 | 352 | 5 of 5 | 6.0 | 0.102% | 41.0% | 42.1 |
| `add_residual` | 1 | 492,507 | 459,776 | 98,304 | 960 | 3 of 3 | 9.1 | 0.217% | 42.4% | 118 |
| `add_inputs` | 1 | 559,419 | 460,800 | 99,328 | 960 | 3 of 3 | 7.9 | 0.249% | 48.7% | 118 |
| `relu_after_residual` | 2 | 707,643 | 452,928 | 14,336 | 266 | 9 of 10 | 11.7 | 0.00345% | 3.78% | 21.9 |
| `qlinear` | 1 | 713,747 | 786,432 | 32,768 | 1,168 | 2 of 2 | 7.8 | 0.422% | 83.1% | 126 |
| `mul_scalar` | 1 | 1,032,097 | 1,044,480 | 122,880 | 1,980 | 3 of 3 | 12.9 | 0.334% | 67.0% | 296 |
| `gelu_tanh` | 1 | 1,100,051 | 1,085,440 | 131,072 | 1,744 | 3 of 3 | 13.2 | 0.186% | 69.9% | 162 |
| `gelu_tanh_input` | 1 | 1,143,638 | 1,181,696 | 33,792 | 1,696 | 3 of 3 | 13.5 | 0.181% | 68.5% | 121 |
| `quick_gelu` | 1 | 1,500,643 | 1,150,976 | 393,216 | 4,848 | 5 of 5 | 20.9 | 0.378% | 52.8% | 1,030 |
| `add_of_products` | 1 | 1,552,680 | 1,574,912 | 34,816 | 1,552 | 5 of 5 | 16.3 | 0.201% | 77.9% | 248 |
| `silu` | 1 | 1,707,927 | 1,601,536 | 262,144 | 3,886 | 3 of 3 | 21.3 | 0.338% | 64.0% | 381 |
| `relu` | 1 | 1,821,273 | 234,560 | 225,280 | 261 | 6 of 6 | 9.9 | 0.0569% | 6.50% | 96.0 |
| `affine` | 1 | 1,832,685 | 242,752 | 225,280 | 281 | 7 of 7 | 10.0 | 0.0564% | 6.45% | 105 |
| `relu_after_add` | 1 | 1,853,514 | 275,520 | 225,280 | 281 | 7 of 7 | 15.4 | 0.0366% | 4.18% | 102 |
| `mul_gate` | 1 | 1,862,936 | 1,863,680 | 262,144 | 3,246 | 3 of 3 | 28.4 | 0.253% | 53.6% | 387 |
| `silu_input` | 1 | 1,870,883 | 1,770,496 | 95,232 | 3,886 | 3 of 3 | 20.5 | 0.352% | 67.5% | 289 |
| `mul_inputs` | 1 | 2,034,766 | 2,032,640 | 95,232 | 3,246 | 3 of 3 | 24.8 | 0.290% | 62.1% | 300 |
| `qconv2d` | 1 | 2,605,634 | 349,248 | 225,280 | 297 | 5 of 5 | 14.9 | 0.0377% | 10.3% | 97.0 |
| `relu_after_affine` | 2 | 3,147,321 | 996,416 | 425,984 | 613 | 8 of 8 | 40.7 | 0.0138% | 3.80% | 161 |
| `maxpool` | 1 | 3,724,923 | 611,456 | 701,440 | 1,740 | 7 of 7 | 25.8 | 0.0303% | 6.22% | 543 |
| `add_bias` ([limit](#known-limits)) | 1 | 5,175,762 | 3,489,792 | 1,572,864 | 20,736 | 3 of 3 | 112 | 0.525% | 24.1% | 2,850 |
| `silu_after_cat` | 1 | 11,989,462 | 13,856,768 | 198,656 | 14,406 | 3 of 4 | 121 | 0.0110% | 89.2% | 793 |
| `gelu_tanh_after_bias` | 5 | 42,388,520 | 23,199,744 | 5,505,024 | 186,624 | 7 of 7 | 428 | 1.10% | 14.0% | not run |
| `decoder` | 5 | 48,256,697 | 48,634,272 | 2,748,096 | 97,046 | 40 of 65 | 467 | 0.593% | 75.9% | 12,500 |
| `dit_step` | 8 | 93,384,397 | 104,400,384 | 3,092,864 | 114,825 | 259 of 441 | 931 | 0.0565% | 86.0% | not run |
| `smolvla_denoise` | 69 | 175,577,398 | 147,662,336 | 23,450,112 | 340,640 | 671 of 1,198 | 1,950 | 0.277% | 42.4% | not run |

The columns before the times are of one run in penguin-perfmodel, and its cycles are modeled without the host. DMA is in bytes of DRAM, calls are the placed tiles and lanes, and "On Atlas" counts the operations of the source model that run there. The host can still move data between them. The [earlier compiler](https://github.com/ucb-bar/atlas-mlir/pull/65) is atlas-mlir `5f8095ec8`, on the same chip at the same settings. All chip times are of the first input. In penguin-perfmodel at [`483efd85c`](https://github.com/reed-nicolas/atlas-mlir/commit/483efd85c045a2b5c21a0c0ad862ad97d98a4e03) of December 14, the 32 small models took 1,322 launches, `decoder` 774, `dit_step` 1,852, `gelu_tanh_after_bias` 566, and `smolvla_denoise` 10,316.

The two shares have the [definitions of `atlascc perf`](https://github.com/ucb-bar/atlascc/blob/8c7b1515562b98c58a2e588d65063da1d20b1339/docs/perf/METHODOLOGY.md#utilization-definitions) and are over the whole run on the chip, the host's work included. "Of peak" is `mfu`, the MACs of the model over what both matrix units could do in that time. "Of the roofline" is `roofline_efficiency`, that share over the largest one that the slowest unit allows any program. For every model here the slowest unit is the memory link, which every weight, input, and output must cross once. This limit is an estimate from DMA rates that we measured on this board. The chip has no counters for busy units, so for the share of peak while Atlas runs (`mfu_atlas`) the time that the host waits stands for Atlas' time. It is 0.64% for `decoder`, 0.059% for `dit_step`, and 0.37% for `smolvla_denoise`.

On Atlas, the matrix unit MXU1 runs the matrix products and convolutions, the VPU the elementwise operations, reductions, softmax, and packs to FP8, and the transpose unit the transposes. In the 32 small models these are 45, 114, and 2 operations, and 22 more only move data. By penguin-perfmodel's counters, DMA is busy in 63% of their modeled cycles, MXU1 in 9.2%, and the VPU in 2.4%, and units can be busy at the same time. Every operation of these models that computes runs on Atlas. The 57 others only name, move, or cast data.

## Known limits

- `tinyllama` has no result at this commit yet. A plain PyTorch run of its export does not give the saved outputs. It does not for three of the four inputs of `smolvla_denoise` either, and their saved outputs were recorded again on our machine from the unchanged model. `tinyllama` matches the Atlas reference in simulation on both inputs as 23 programs in order, built at [`a3f5510f3`](https://github.com/reed-nicolas/atlas-mlir/commit/a3f5510f3fabef9a4f2bf8b2397b2b3f9e82f76e), each started from the state that the reference has at its place. Its weights take 1,051 MiB, where the board's design declares 1,024 MiB of memory.
- `deploy` refuses a host region that needs a BF16 helper of LLVM that is not verified, for example for a direct conversion of an integer or FP64 to BF16, or for `math.exp` on BF16 itself. And `mlir-opt` 23.1.2 can crash when two results of a program share one buffer. No model of the table meets either.
- `deploy` refuses an export whose saved outputs PyTorch does not repeat on this host, which can happen between processors. For an export from a processor without AVX512_BF16 on a host that has it, try `ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI` for that deploy alone.
- `add_bias` is not reliable on the chip at 500 MHz and 0.95 V. Its first input came out wrong in 12 of 36 runs, and its second in all 15. At 475 MHz they were right in 13 of 13 and 16 of 16 runs, and at 450 MHz in 12 of 12 and 15 of 15. The errors that we could decode fit single bits of the chip's vector memory that are read wrong, though no read of the program starts before its data is there. Spacing out the products helped. With at most 83 products in 6,792 cycles, the second input was right at 500 MHz in 20 of 20 runs, but the compiler does not have this rule. The RTL gives the right output for the same program and the second input, so the error comes from the chip at this clock and voltage. Whether other chips have it is not known.
- The other inputs of the table were right on the chip in every run, those of the small models that were built again in one run and all others in at least five. Inputs 1 and 3 of `smolvla_denoise` ran on the chip with the build before and not yet with this one.
