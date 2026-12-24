# Results of the placed deployments

In penguin-perfmodel, the program must match the [Atlas reference](../python/atlas_mlir/exactness/README.md) byte for byte on every stored input. Changing one input byte must change the output. The reference shares the simulator's vector arithmetic, and it can differ from PyTorch's saved outputs. 35 of the 37 test models pass, not all at one commit.

Launches, cycles, DMA bytes, and calls are of one run in penguin-perfmodel, and its cycles are modeled without the host. A separate board runner timed one input per model on the chip, at 500 MHz and 0.95 V with a memory link of 150 MHz, including the host's work. It also checked a one-byte input change. The [earlier compiler](https://github.com/ucb-bar/atlas-mlir/pull/65) is atlas-mlir `5f8095ec8`, on the same chip at the same settings.

## The small models at this commit

The code of this commit is that of atlas-mlir [`e369e5d9f`](https://github.com/reed-nicolas/atlas-mlir/commit/e369e5d9f38464a3f79937d2a3d8496d780eb458), but for its pins, this page, one correction of docs and comments, and the last commit. That one takes four lane functions from Merlin's Atlas spec, and the Atlas programs of the 32 small models stay the same byte for byte. It changes the digest of the design from `9ae4f201`, which all runs of this page have, to `e9274898`. Its model2MLIR also refuses a rule without a replacement, which no rule here is. The runs of this page have these commits, with model2MLIR `9530de166`, penguin-perfmodel `6184baa9c`, and atlas-torchao `eea3faeed`.

| Run | atlas-mlir | Merlin | Inputs in penguin-perfmodel | Inputs on the chip |
|---|---|---|---:|---:|
| 32 small models, LLVM 24 | `94d3925d8` | `a5eff69fd` | 2 each | 1 each, for 29 of them |
| `affine`, `attention`, and `llama_attention`, LLVM 24 | `8907e3002` | `baf0ed9d0` | 2 each | 1 each |
| 32 small models, LLVM 23.1.2 | `8907e3002` | `baf0ed9d0` | 2 each | 1 each |
| `decoder`, LLVM 24 | `102a02816` | `843efa76f` | 2 | 1 |
| `gelu_tanh_after_bias`, LLVM 24 | `7538c6fd9` | `91ca062e5` | 2 | 1 |
| `dit_step`, LLVM 24 | `7538c6fd9` | `91ca062e5` | 4 | 1 |

`94d3925d8` differs from the code above only in one test file, and `8907e3002` only in its pins. The runs of `baf0ed9d0` used a local commit with the same source and other tests. The atlascc of the runs with LLVM 23.1.2 is `3c2d3ce9`.

Merlin has a repair after `a5eff69fd`. It changes the host programs of the three models in the second row, which have equal launches, modeled cycles, and DMA with it, and the table below has their chip times with it. The host regions of the other 29 models compile to equal objects. One line of the repair came after `baf0ed9d0`. It changes none of the 39 host objects of these models, with LLVM 24 and with 23.1.2. All chip times are of one evening, and a second run of the 32 programs before the repair differs by at most 3.2 percent for any model.

The host programs of this page were built with a development version of LLVM, 24.0.0git at `eec153d7`. `setup.sh` of atlascc installs LLVM 23.1.2. With it, all 32 small models were deployed again. Their Atlas programs equal those of the table byte for byte, and they pass on both inputs in penguin-perfmodel and in simulation. On the chip they take 1.990 s together, against 1.991 s with LLVM 24. Every model above 2 ms is within 0.5 percent of the time in the table, and the six shorter ones within 4.7 percent. `decoder`, `gelu_tanh_after_bias`, and `dit_step` were not repeated with it.

Two limits of LLVM 23.1.2 stop a deployment, and no model of the table meets them. A host region that also computes with BF16 can call a helper that `deploy` refuses, and `mlir-opt` crashes when two results of a program share one buffer.

| Model | Launches | Modeled cycles | DMA load | DMA store | Calls | On Atlas | Chip with LLVM 24, ms | Earlier compiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qlinear_silu` | 1 | 4,396 | 3,072 | 2,048 | 9 | 3 of 3 | 0.32 | 0.73 |
| `qlinear_gelu_none` | 1 | 4,567 | 3,072 | 2,048 | 12 | 3 of 3 | 0.30 | 0.74 |
| `qlinear_gelu_tanh` | 1 | 4,567 | 3,072 | 2,048 | 12 | 3 of 3 | 0.31 | 0.75 |
| `two_mlp` | 1 | 6,163 | 4,224 | 2,048 | 10 | 6 of 6 | 0.35 | 0.74 |
| `torchao_linear` | 1 | 6,566 | 4,224 | 4,096 | 7 | 2 of 2 | 0.49 | 0.90 |
| `mlp_cumsum_mlp` | 1 | 36,964 | 6,272 | 2,048 | 426 | 7 of 7 | 0.58 | 1.3 |
| `qlinear_k32` | 1 | 75,177 | 34,688 | 61,440 | 91 | 2 of 2 | 2.2 | 5.5 |
| `attention` | 2 | 302,854 | 264,384 | 106,688 | 474 | 26 of 51 | 17.0 | 121 |
| `llama_attention` | 2 | 302,881 | 264,384 | 106,688 | 474 | 26 of 51 | 17.0 | 121 |
| `qconv2d` | 1 | 305,913 | 377,920 | 40,960 | 400 | 2 of 5 | 92 | 97 |
| `relu` | 1 | 305,979 | 377,920 | 40,960 | 420 | 3 of 6 | 82 | 96 |
| `rope` | 1 | 306,680 | 336,896 | 65,536 | 360 | 6 of 11 | 13.1 | 56 |
| `affine` | 1 | 311,725 | 386,112 | 40,960 | 440 | 4 of 7 | 89 | 105 |
| `relu_after_residual` | 2 | 328,971 | 434,496 | 10,240 | 258 | 6 of 10 | 17.0 | 22 |
| `relu_after_add` | 1 | 335,828 | 418,880 | 40,960 | 440 | 4 of 7 | 87 | 102 |
| `modulate` | 1 | 348,783 | 394,240 | 65,536 | 352 | 5 of 5 | 18.3 | 42 |
| `add_residual` | 1 | 425,225 | 459,776 | 98,304 | 960 | 3 of 3 | 30 | 118 |
| `add_inputs` | 1 | 494,564 | 508,928 | 147,456 | 960 | 3 of 3 | 33 | 118 |
| `qlinear` | 1 | 604,057 | 786,432 | 32,768 | 1,168 | 2 of 2 | 29 | 126 |
| `maxpool` | 1 | 698,062 | 789,568 | 174,080 | 2,084 | 3 of 7 | 203 | 543 |
| `mul_scalar` | 1 | 873,224 | 1,044,480 | 122,880 | 1,980 | 3 of 3 | 32 | 296 |
| `relu_after_affine` | 2 | 884,013 | 980,032 | 241,664 | 694 | 5 of 8 | 176 | 161 |
| `gelu_tanh_input` | 1 | 996,052 | 1,246,208 | 98,304 | 1,696 | 3 of 3 | 32 | 121 |
| `gelu_tanh` | 1 | 1,001,774 | 1,085,440 | 131,072 | 1,744 | 3 of 3 | 33 | 162 |
| `quick_gelu` | 1 | 1,231,737 | 1,150,976 | 393,216 | 4,848 | 5 of 5 | 56 | 1,030 |
| `add_of_products` | 1 | 1,272,065 | 1,638,400 | 98,304 | 1,552 | 5 of 5 | 119 | 248 |
| `silu` | 1 | 1,438,524 | 1,601,536 | 262,144 | 3,886 | 3 of 3 | 55 | 381 |
| `silu_input` | 1 | 1,562,067 | 1,900,544 | 225,280 | 3,886 | 3 of 3 | 56 | 289 |
| `mul_gate` | 1 | 1,608,186 | 1,863,680 | 262,144 | 3,246 | 3 of 3 | 78 | 387 |
| `mul_inputs` | 1 | 1,754,374 | 2,162,688 | 225,280 | 3,246 | 3 of 3 | 86 | 300 |
| `add_bias` | 1 | 3,854,107 | 3,489,792 | 1,572,864 | 20,736 | 3 of 3 | 259 | 2,850 |
| `silu_after_cat` | 1 | 10,620,335 | 14,004,224 | 346,112 | 14,406 | 3 of 4 | 277 | 793 |

Calls are the placed tiles and lanes. The column before the times counts the operations of the source model that run on Atlas.

## The large models at earlier commits

| Model | Commit | Inputs | Launches | Modeled cycles | DMA load | DMA store | On Atlas | Chip, ms | Earlier compiler, ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `decoder` | [`102a02816`](https://github.com/reed-nicolas/atlas-mlir/commit/102a02816719cf1b454e6e9616fc5cc8ee78c157) | 2 | 7 | 44,272,460 | 52,894,720 | 6,458,624 | 40 of 65 | 1,640 | 12,500 |
| `dit_step` | [`7538c6fd9`](https://github.com/reed-nicolas/atlas-mlir/commit/7538c6fd959ca2bcc4286c4f63e90b3ffd82a20d) | 4 | 16 | 85,434,764 | 108,151,872 | 5,659,136 | 259 of 441 | 6,090 | not run |
| `gelu_tanh_after_bias` | [`7538c6fd9`](https://github.com/reed-nicolas/atlas-mlir/commit/7538c6fd959ca2bcc4286c4f63e90b3ffd82a20d) | 2 | 25 | 51,930,320 | 35,782,656 | 18,087,936 | 7 of 7 | 3,580 | not run |

## The two without a result

A plain run of the exports of `smolvla_denoise` and `tinyllama` did not give their recorded outputs on any host that was tried, so the expected outputs are recorded again from the unchanged model. For `smolvla_denoise`, another summation order in the BF16 linears gives the recorded outputs exactly, for the inputs that were checked. For `tinyllama` no such order is known.

- In a diagnostic run, `smolvla_denoise` matched such an output for one of its four inputs, in penguin-perfmodel and once on the chip, where it took 23.8 s. It is not counted, and that program cannot be rebuilt from public commits, since it used a local Merlin commit and a patched xDSL.
- `tinyllama` has not run with this compiler. Its weights take 1,051 MiB, and the board's design declares 1,024 MiB of memory.

## Exports from another processor

`atlascc deploy` first replays the unchanged PyTorch graph on the host, and refuses the export when an output differs from the recorded one. Host replay matched the saved outputs for 35 of 35 exports on an Intel Xeon Gold 6338 and for 26 of 35 on an AMD EPYC 9274F, which refuses `qlinear`, `add_bias`, `mul_gate`, `mul_inputs`, `silu`, `silu_input`, `gelu_tanh_after_bias`, `decoder`, and `dit_step`.

PyTorch computes its matrix products with oneDNN, which picks its kernels by the instructions of the processor. The likely cause is that it picks kernels on the AMD host that the Intel host cannot run, and that these round a few values differently. For an export that was made on a processor without AVX512_BF16, set `ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI` for that deploy alone. The setting raised the matches on the AMD host to 34 of 35. The first six listed above were also deployed and passed there with it, at `731d91a07` and with the programs of that commit. In `dit_step` one linear layer with a single input row still rounds differently, and the reason is not known.

Do not set it for an export that was made on such an AMD host itself. A linear layer that was exported there deploys and passes without the setting, and is refused with it.
