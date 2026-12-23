# Results of the placed deployments

32 of the 37 test models pass at atlas-mlir `7b4c2e8e7` with Merlin `28d5e060d`, model2MLIR `21050bf`, penguin-perfmodel `6184baa`, and atlas-torchao `eea3fae`.

A model passes when three things hold for each of its inputs. The export deploys through Merlin's placed program. Its simulation in penguin-perfmodel returns exactly the bytes of the [golden](../python/atlas_mlir/exactness/README.md). The same ELF with one input byte changed runs to its end and returns other bytes.

Cycles are those that penguin-perfmodel counts for Atlas, and the time of the host is not in them. DMA is the bytes that Atlas loads and stores in one run. Calls are the placed tiles and lanes in the images. The last column counts the operations of the source model that run on Atlas. No image ran on the RTL.

| Model | Launches | Cycles | DMA load | DMA store | Calls | On Atlas |
|---|---:|---:|---:|---:|---:|---:|
| `qlinear_silu` | 1 | 4,723 | 3,072 | 2,048 | 9 | 3 of 3 |
| `qlinear_gelu_none` | 1 | 4,921 | 3,072 | 2,048 | 12 | 3 of 3 |
| `qlinear_gelu_tanh` | 1 | 4,921 | 3,072 | 2,048 | 12 | 3 of 3 |
| `torchao_linear` | 1 | 7,045 | 4,224 | 4,096 | 7 | 2 of 2 |
| `mlp_cumsum_mlp` | 1 | 38,042 | 6,272 | 2,048 | 426 | 7 of 7 |
| `two_mlp` | 1 | 6,675 | 4,224 | 2,048 | 10 | 6 of 6 |
| `qlinear_k32` | 1 | 76,680 | 34,688 | 61,440 | 91 | 2 of 2 |
| `modulate` | 2 | 414,595 | 427,008 | 98,304 | 352 | 5 of 5 |
| `relu_after_residual` | 3 | 595,009 | 735,552 | 77,824 | 654 | 6 of 10 |
| `rope` | 1 | 297,612 | 336,896 | 65,536 | 360 | 6 of 11 |
| `add_inputs` | 1 | 554,781 | 508,928 | 147,456 | 960 | 3 of 3 |
| `add_residual` | 1 | 538,693 | 459,776 | 98,304 | 960 | 3 of 3 |
| `qlinear` | 1 | 816,485 | 786,432 | 32,768 | 1,168 | 2 of 2 |
| `gelu_tanh_input` | 1 | 1,003,066 | 1,246,208 | 98,304 | 1,696 | 3 of 3 |
| `gelu_tanh` | 1 | 1,060,550 | 1,251,328 | 165,888 | 1,744 | 3 of 3 |
| `add_of_products` | 1 | 1,272,074 | 1,638,400 | 98,304 | 1,552 | 5 of 5 |
| `silu_input` | 1 | 1,757,229 | 1,900,544 | 225,280 | 3,886 | 3 of 3 |
| `silu` | 1 | 2,004,265 | 1,863,680 | 524,288 | 3,886 | 3 of 3 |
| `mul_inputs` | 1 | 1,949,536 | 2,162,688 | 225,280 | 3,246 | 3 of 3 |
| `mul_gate` | 1 | 2,196,562 | 2,125,824 | 524,288 | 3,246 | 3 of 3 |
| `attention` | 2 | 304,578 | 264,384 | 106,688 | 474 | 26 of 51 |
| `llama_attention` | 2 | 304,310 | 264,384 | 106,688 | 474 | 26 of 51 |
| `qconv2d` | 1 | 306,931 | 377,920 | 40,960 | 400 | 2 of 5 |
| `relu` | 1 | 306,997 | 377,920 | 40,960 | 420 | 3 of 6 |
| `relu_after_add` | 2 | 416,883 | 480,320 | 92,160 | 450 | 4 of 7 |
| `affine` | 2 | 454,446 | 531,520 | 92,160 | 450 | 4 of 7 |
| `relu_after_affine` | 2 | 885,031 | 980,032 | 241,664 | 694 | 5 of 8 |
| `silu_after_cat` | 1 | 10,639,727 | 14,004,224 | 346,112 | 14,406 | 3 of 4 |
| `add_bias` | 3 | 6,548,332 | 4,276,224 | 2,359,296 | 20,736 | 3 of 3 |
| `maxpool` | 1 | 908,801 | 643,200 | 641,024 | 1,252 | 2 of 7 |
| `mul_scalar` | 1 | 1,053,367 | 1,044,480 | 122,880 | 1,980 | 3 of 3 |
| `quick_gelu` | 1 | 2,583,522 | 2,052,096 | 1,040,384 | 4,848 | 5 of 5 |

`qlinear_gelu_none` and `qlinear_gelu_tanh` compile to the same image, since GELU always runs in its tanh form.

These have no result at this revision:

- `gelu_tanh_after_bias`, no run at this revision.
- `decoder`, passed at an earlier revision and was not repeated at this one.
- `dit_step`, the run has not ended.
- `smolvla_denoise`, the run has not ended.
- `tinyllama`, its weights take 986.5 MiB, and the DDR window has 768 MiB.
