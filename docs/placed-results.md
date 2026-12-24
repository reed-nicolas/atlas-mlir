# Results of the placed deployments

35 of the 37 test models pass. In penguin-perfmodel, the program must match the [Atlas reference](../python/atlas_mlir/exactness/README.md) byte for byte on every stored input, and a run with one input byte changed must give another output. The reference shares the simulator's vector arithmetic, and it can differ from PyTorch's saved outputs. A separate board runner ran the programs on the chip, at the versions named below, checked their outputs and the changed input in the same way, and timed them, at 500 MHz and 0.95 V with a memory link of 150 MHz, including the host's work.

## The models at this commit

The 32 small models were built and run in penguin-perfmodel at `a7e6c9098` and `decoder` at `c4aaedb9e`, both with Merlin `19d0d83d2`, and `gelu_tanh_after_bias` and `dit_step` at `4f4de9ba7` with Merlin `097c49266`. Since `a7e6c9098` only tests and docs changed. The three large models were not built again there, but the native source and the lowering code are the same, and their loops pass the final loop check. All runs used model2MLIR `dcfe12ae1`, penguin-perfmodel `6184baa9c`, atlas-torchao `eea3faeed`, and LLVM 23.1.2.

The chip times of the 32 small models are of [`3c9abd437`](https://github.com/reed-nicolas/atlas-mlir/commit/3c9abd437a9371426a917dbb95dea87be682e3e9) with Merlin `d94430fa2`. Launches, modeled cycles, and expected outputs are the same there as at the final version, and so are the Atlas programs of 29 models. In `add_bias`, `affine`, and `relu_after_affine` only addresses differ. The host code changed a little since then, so the exact files of the final version have not run on the chip.

The modeled cycles of these 32 models are 15% higher together than at `819677ee1`, mostly because large transfers are now split into short ones of 32 bytes, and the model charges each of them. On the chip they take 39% less time together, and none is slower.

The chip has not run the new programs of the three large models. Their chip times are of earlier ones, `decoder` with 8 launches and `gelu_tanh_after_bias` with 13, both at `819677ee1` with Merlin `0b9f36cec`, and `dit_step` with 9, whose chip file equals the one that a plain deploy at `7b2ffac31` with the same Merlin gives for the first input.

| Model | Launches | Modeled cycles | DMA load | DMA store | Calls | On Atlas | Chip, ms | Earlier compiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qlinear_silu` | 1 | 4,733 | 3,072 | 2,048 | 9 | 3 of 3 | 0.28 | 0.73 |
| `qlinear_gelu_none` | 1 | 4,968 | 3,072 | 2,048 | 12 | 3 of 3 | 0.27 | 0.74 |
| `qlinear_gelu_tanh` | 1 | 4,968 | 3,072 | 2,048 | 12 | 3 of 3 | 0.27 | 0.75 |
| `two_mlp` | 1 | 7,162 | 4,224 | 2,048 | 10 | 6 of 6 | 0.29 | 0.74 |
| `torchao_linear` | 1 | 7,551 | 4,224 | 4,096 | 7 | 2 of 2 | 0.33 | 0.90 |
| `mlp_cumsum_mlp` | 1 | 37,603 | 6,272 | 2,048 | 426 | 7 of 7 | 0.53 | 1.3 |
| `qlinear_k32` | 1 | 92,748 | 34,688 | 61,440 | 91 | 2 of 2 | 1.3 | 5.5 |
| `rope` | 1 | 340,136 | 336,896 | 65,536 | 360 | 6 of 11 | 5.0 | 56.4 |
| `llama_attention` | 1 | 343,595 | 248,224 | 106,688 | 478 | 26 of 51 | 5.5 | 121 |
| `attention` | 1 | 343,703 | 248,224 | 106,688 | 478 | 26 of 51 | 5.5 | 121 |
| `modulate` | 1 | 384,240 | 394,240 | 65,536 | 352 | 5 of 5 | 6.3 | 42.1 |
| `add_residual` | 1 | 492,555 | 459,776 | 98,304 | 960 | 3 of 3 | 10.7 | 118 |
| `add_inputs` | 1 | 615,338 | 508,928 | 147,456 | 960 | 3 of 3 | 12.0 | 118 |
| `relu_after_residual` | 2 | 707,643 | 452,928 | 14,336 | 266 | 9 of 10 | 12.4 | 21.9 |
| `qlinear` | 1 | 713,939 | 786,432 | 32,768 | 1,168 | 2 of 2 | 13.8 | 126 |
| `mul_scalar` | 1 | 1,032,142 | 1,044,480 | 122,880 | 1,980 | 3 of 3 | 14.5 | 296 |
| `gelu_tanh` | 1 | 1,100,051 | 1,085,440 | 131,072 | 1,744 | 3 of 3 | 13.4 | 162 |
| `gelu_tanh_input` | 1 | 1,218,457 | 1,246,208 | 98,304 | 1,696 | 3 of 3 | 15.3 | 121 |
| `quick_gelu` | 1 | 1,500,691 | 1,150,976 | 393,216 | 4,848 | 5 of 5 | 22.6 | 1,030 |
| `add_of_products` | 1 | 1,626,074 | 1,638,400 | 98,304 | 1,552 | 5 of 5 | 40.8 | 248 |
| `silu` | 1 | 1,707,960 | 1,601,536 | 262,144 | 3,886 | 3 of 3 | 22.7 | 381 |
| `relu` | 1 | 1,821,273 | 234,560 | 225,280 | 261 | 6 of 6 | 10.6 | 96.0 |
| `affine` | 1 | 1,832,685 | 242,752 | 225,280 | 281 | 7 of 7 | 10.8 | 105 |
| `relu_after_add` | 1 | 1,853,514 | 275,520 | 225,280 | 281 | 7 of 7 | 15.9 | 102 |
| `mul_gate` | 1 | 1,862,969 | 1,863,680 | 262,144 | 3,246 | 3 of 3 | 29.9 | 387 |
| `silu_input` | 1 | 2,021,830 | 1,900,544 | 225,280 | 3,886 | 3 of 3 | 26.4 | 289 |
| `mul_inputs` | 1 | 2,185,821 | 2,162,688 | 225,280 | 3,246 | 3 of 3 | 33.6 | 300 |
| `qconv2d` | 1 | 2,605,634 | 349,248 | 225,280 | 297 | 5 of 5 | 15.5 | 97.0 |
| `relu_after_affine` | 2 | 3,147,321 | 996,416 | 425,984 | 613 | 8 of 8 | 83.8 | 161 |
| `maxpool` | 1 | 4,212,494 | 1,037,440 | 1,127,424 | 1,740 | 7 of 7 | 33.8 | 543 |
| `add_bias` | 1 | 5,175,762 | 3,489,792 | 1,572,864 | 20,736 | 3 of 3 | 118 | 2,850 |
| `silu_after_cat` | 1 | 12,160,395 | 14,004,224 | 346,112 | 14,406 | 3 of 4 | 125 | 793 |
| `gelu_tanh_after_bias` | 5 | 42,388,520 | 23,199,744 | 5,505,024 | 186,624 | 7 of 7 | 980 | not run |
| `decoder` | 5 | 51,410,075 | 51,587,616 | 5,285,120 | 97,046 | 40 of 65 | 1,170 | 12,500 |
| `dit_step` | 8 | 96,365,523 | 107,527,936 | 5,093,888 | 114,825 | 259 of 441 | 2,260 | not run |

The columns before the times are of one run in penguin-perfmodel, and its cycles are modeled without the host. DMA is in bytes, calls are the placed tiles and lanes, and "On Atlas" counts the operations of the source model that run there. The host can still move data between them. The [earlier compiler](https://github.com/ucb-bar/atlas-mlir/pull/65) is atlas-mlir `5f8095ec8`, on the same chip at the same settings.

On Atlas, the matrix unit MXU1 runs the matrix products and convolutions, the VPU the elementwise operations, reductions, softmax, and packs to FP8, and the transpose unit the transposes. In the 32 small models these are 45, 114, and 2 operations, and 22 more only move data. By penguin-perfmodel's counters, DMA is busy in 64% of their modeled cycles, MXU1 in 8.9%, and the VPU in 2.3%, and units can be busy at the same time. The 25 operations of `attention` that do not run on Atlas do no arithmetic: 23 only rename, cut, join, or reorder data, and two cast a result to BF16 that Atlas already gives in BF16.

## Known limits

- `smolvla_denoise` and `tinyllama` have no result at this commit yet. A plain PyTorch run of their exports does not give the saved outputs. An older version ran `smolvla_denoise` once on the chip, in 23.8 s for one of its four inputs, and matched an output that was recorded again on our machine from the unchanged model. `tinyllama` matches the Atlas reference in simulation on both inputs as 23 programs in order, built at [`a3f5510f3`](https://github.com/reed-nicolas/atlas-mlir/commit/a3f5510f3fabef9a4f2bf8b2397b2b3f9e82f76e), each started from the state that the reference has at its place. Its weights take 1,051 MiB, where the board's design declares 1,024 MiB of memory.
- `deploy` refuses a host region that needs a BF16 helper of LLVM that is not verified, for example for a direct conversion of an integer or FP64 to BF16, or for `math.exp` on BF16 itself. And `mlir-opt` 23.1.2 can crash when two results of a program share one buffer. No model of the table meets either.
- `deploy` refuses an export whose saved outputs PyTorch does not repeat on this host, which can happen between processors. For an export from a processor without AVX512_BF16 on a host that has it, try `ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI` for that deploy alone.
- The chip ran all four inputs of `dit_step`, and one of the two inputs of each other model.
