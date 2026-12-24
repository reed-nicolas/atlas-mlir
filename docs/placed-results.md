# Results of the placed deployments

35 of the 37 test models pass. In penguin-perfmodel, the program must match the [Atlas reference](../python/atlas_mlir/exactness/README.md) byte for byte on every stored input, and a run with one input byte changed must give another output. The reference shares the simulator's vector arithmetic, and it can differ from PyTorch's saved outputs. A separate board runner ran the same programs on the chip, checked their outputs and the changed input in the same way, and timed them, at 500 MHz and 0.95 V with a memory link of 150 MHz, including the host's work.

## The models at this commit

Except for `dit_step`, all runs used Merlin `0b9f36cec`, model2MLIR `dcfe12ae1`, penguin-perfmodel `6184baa9c`, atlas-torchao `eea3faeed`, and LLVM 23.1.2, at an earlier version of this branch, `819677ee1`. Since then only host compilation, tests, and docs changed. The 32 small models were built again with the code of this commit, and their ELF files are byte for byte those that ran on the chip. The host regions of `decoder` and `gelu_tanh_after_bias` were compiled again and are equal to theirs too. The capture and the lowered program of `dit_step` were made at `523d1d84b` with Merlin `76caa3e19`, and its Atlas images at `78a01a61e`. Its host regions on the board are those of this commit.

| Model | Launches | Modeled cycles | DMA load | DMA store | Calls | On Atlas | Chip, ms | Earlier compiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qlinear_silu` | 1 | 4,396 | 3,072 | 2,048 | 9 | 3 of 3 | 0.32 | 0.73 |
| `qlinear_gelu_none` | 1 | 4,567 | 3,072 | 2,048 | 12 | 3 of 3 | 0.32 | 0.74 |
| `qlinear_gelu_tanh` | 1 | 4,567 | 3,072 | 2,048 | 12 | 3 of 3 | 0.32 | 0.75 |
| `two_mlp` | 1 | 6,163 | 4,224 | 2,048 | 10 | 6 of 6 | 0.35 | 0.74 |
| `torchao_linear` | 1 | 6,566 | 4,224 | 4,096 | 7 | 2 of 2 | 0.40 | 0.90 |
| `mlp_cumsum_mlp` | 1 | 36,964 | 6,272 | 2,048 | 426 | 7 of 7 | 0.61 | 1.3 |
| `qlinear_k32` | 1 | 75,177 | 34,688 | 61,440 | 91 | 2 of 2 | 2.1 | 5.5 |
| `attention` | 2 | 294,355 | 264,384 | 106,688 | 474 | 26 of 51 | 13.4 | 121 |
| `llama_attention` | 2 | 294,382 | 264,384 | 106,688 | 474 | 26 of 51 | 13.4 | 121 |
| `rope` | 1 | 306,680 | 336,896 | 65,536 | 360 | 6 of 11 | 9.8 | 56.4 |
| `relu_after_residual` | 2 | 328,971 | 434,496 | 10,240 | 258 | 6 of 10 | 16.9 | 21.9 |
| `modulate` | 1 | 348,783 | 394,240 | 65,536 | 352 | 5 of 5 | 11.0 | 42.1 |
| `add_residual` | 1 | 425,225 | 459,776 | 98,304 | 960 | 3 of 3 | 16.3 | 118 |
| `add_inputs` | 1 | 494,564 | 508,928 | 147,456 | 960 | 3 of 3 | 18.4 | 118 |
| `qlinear` | 1 | 604,057 | 786,432 | 32,768 | 1,168 | 2 of 2 | 22.4 | 126 |
| `mul_scalar` | 1 | 873,224 | 1,044,480 | 122,880 | 1,980 | 3 of 3 | 26.5 | 296 |
| `gelu_tanh_input` | 1 | 996,052 | 1,246,208 | 98,304 | 1,696 | 3 of 3 | 29.1 | 121 |
| `gelu_tanh` | 1 | 1,001,774 | 1,085,440 | 131,072 | 1,744 | 3 of 3 | 26.5 | 162 |
| `quick_gelu` | 1 | 1,231,737 | 1,150,976 | 393,216 | 4,848 | 5 of 5 | 38.3 | 1,030 |
| `add_of_products` | 1 | 1,272,065 | 1,638,400 | 98,304 | 1,552 | 5 of 5 | 57.9 | 248 |
| `silu` | 1 | 1,438,524 | 1,601,536 | 262,144 | 3,886 | 3 of 3 | 41.9 | 381 |
| `silu_input` | 1 | 1,562,067 | 1,900,544 | 225,280 | 3,886 | 3 of 3 | 47.7 | 289 |
| `mul_gate` | 1 | 1,608,186 | 1,863,680 | 262,144 | 3,246 | 3 of 3 | 51.7 | 387 |
| `mul_inputs` | 1 | 1,754,374 | 2,162,688 | 225,280 | 3,246 | 3 of 3 | 57.3 | 300 |
| `relu` | 1 | 1,786,254 | 234,560 | 225,280 | 261 | 6 of 6 | 14.5 | 96.0 |
| `affine` | 1 | 1,792,339 | 242,752 | 225,280 | 281 | 7 of 7 | 14.8 | 105 |
| `relu_after_add` | 1 | 1,816,372 | 275,520 | 225,280 | 281 | 7 of 7 | 20.3 | 102 |
| `qconv2d` | 1 | 2,570,912 | 349,248 | 225,280 | 297 | 5 of 5 | 20.8 | 97.0 |
| `relu_after_affine` | 2 | 3,050,676 | 996,416 | 425,984 | 613 | 8 of 8 | 96.6 | 161 |
| `add_bias` | 1 | 3,854,107 | 3,489,792 | 1,572,864 | 20,736 | 3 of 3 | 165 | 2,850 |
| `maxpool` | 1 | 4,071,045 | 1,037,440 | 1,127,424 | 1,740 | 7 of 7 | 52.8 | 543 |
| `silu_after_cat` | 1 | 10,620,335 | 14,004,224 | 346,112 | 14,406 | 3 of 4 | 277 | 793 |
| `decoder` | 8 | 43,094,573 | 51,926,016 | 5,494,016 | 97,346 | 40 of 65 | 1,170 | 12,500 |
| `gelu_tanh_after_bias` | 13 | 43,290,505 | 29,491,200 | 11,796,480 | 186,624 | 7 of 7 | 980 | not run |
| `dit_step` | 9 | 84,843,052 | 107,854,912 | 5,155,328 | 114,633 | 259 of 441 | 2,260 | not run |

The columns before the times are of one run in penguin-perfmodel, and its cycles are modeled without the host. DMA is in bytes, calls are the placed tiles and lanes, and "On Atlas" counts the operations of the source model that run there. The host can still move data between them. The [earlier compiler](https://github.com/ucb-bar/atlas-mlir/pull/65) is atlas-mlir `5f8095ec8`, on the same chip at the same settings.

## Known limits

- `smolvla_denoise` and `tinyllama` have no result at this commit yet. A plain PyTorch run of their exports does not give the saved outputs. An older version ran `smolvla_denoise` once on the chip, in 23.8 s for one of its four inputs, and matched an output that was recorded again on our machine from the unchanged model. The weights of `tinyllama` take 1,051 MiB, where the board's design declares 1,024 MiB of memory.
- `deploy` refuses a host region that needs a BF16 helper of LLVM that is not verified, for example for a direct conversion of an integer or FP64 to BF16, or for `math.exp` on BF16 itself. And `mlir-opt` 23.1.2 can crash when two results of a program share one buffer. No model of the table meets either.
- `deploy` refuses an export whose saved outputs PyTorch does not repeat on this host, which can happen between processors. For an export from a processor without AVX512_BF16 on a host that has it, try `ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI` for that deploy alone.
- The chip ran all four inputs of `dit_step`, and one of the two inputs of each other model.
