# Results of the placed deployments

32 of the 37 test models pass at atlas-mlir `2ad4f1781` with Merlin `f7d41aff8`, model2MLIR `9530de1`, penguin-perfmodel `6184baa`, and atlas-torchao `eea3fae`.

A model passes when three things hold for each of its inputs. The export deploys through Merlin's placed program. Its simulation in penguin-perfmodel returns exactly the bytes of the [golden](../python/atlas_mlir/exactness/README.md). The same ELF with one input byte changed runs to its end and returns other bytes.

The runs are software simulation. Cycles are modeled by penguin-perfmodel for Atlas, and the time of the host is not in them. DMA is the bytes that Atlas loads and stores in one run. Calls are the placed tiles and lanes in the images. The last column counts the operations of the source model that run on Atlas.

| Model | Launches | Cycles | DMA load | DMA store | Calls | On Atlas |
|---|---:|---:|---:|---:|---:|---:|
| `qlinear_silu` | 1 | 4,396 | 3,072 | 2,048 | 9 | 3 of 3 |
| `qlinear_gelu_none` | 1 | 4,567 | 3,072 | 2,048 | 12 | 3 of 3 |
| `qlinear_gelu_tanh` | 1 | 4,567 | 3,072 | 2,048 | 12 | 3 of 3 |
| `torchao_linear` | 1 | 6,666 | 4,224 | 4,096 | 7 | 2 of 2 |
| `mlp_cumsum_mlp` | 1 | 37,094 | 6,272 | 2,048 | 426 | 7 of 7 |
| `two_mlp` | 1 | 6,296 | 4,224 | 2,048 | 10 | 6 of 6 |
| `qlinear_k32` | 1 | 76,349 | 34,688 | 61,440 | 91 | 2 of 2 |
| `modulate` | 2 | 396,202 | 427,008 | 98,304 | 352 | 5 of 5 |
| `relu_after_residual` | 3 | 595,069 | 735,552 | 77,824 | 654 | 6 of 10 |
| `rope` | 1 | 297,612 | 336,896 | 65,536 | 360 | 6 of 11 |
| `add_inputs` | 1 | 495,634 | 508,928 | 147,456 | 960 | 3 of 3 |
| `add_residual` | 1 | 428,343 | 459,776 | 98,304 | 960 | 3 of 3 |
| `qlinear` | 1 | 604,055 | 786,432 | 32,768 | 1,168 | 2 of 2 |
| `gelu_tanh_input` | 1 | 997,122 | 1,246,208 | 98,304 | 1,696 | 3 of 3 |
| `gelu_tanh` | 1 | 1,060,550 | 1,251,328 | 165,888 | 1,744 | 3 of 3 |
| `add_of_products` | 1 | 1,272,074 | 1,638,400 | 98,304 | 1,552 | 5 of 5 |
| `silu_input` | 1 | 1,562,065 | 1,900,544 | 225,280 | 3,886 | 3 of 3 |
| `silu` | 1 | 1,771,506 | 1,863,680 | 524,288 | 3,886 | 3 of 3 |
| `mul_inputs` | 1 | 1,754,372 | 2,162,688 | 225,280 | 3,246 | 3 of 3 |
| `mul_gate` | 1 | 1,963,803 | 2,125,824 | 524,288 | 3,246 | 3 of 3 |
| `attention` | 2 | 304,578 | 264,384 | 106,688 | 474 | 26 of 51 |
| `llama_attention` | 2 | 304,310 | 264,384 | 106,688 | 474 | 26 of 51 |
| `qconv2d` | 1 | 305,963 | 377,920 | 40,960 | 400 | 2 of 5 |
| `relu` | 1 | 306,029 | 377,920 | 40,960 | 420 | 3 of 6 |
| `relu_after_add` | 2 | 415,915 | 480,320 | 92,160 | 450 | 4 of 7 |
| `affine` | 2 | 453,478 | 531,520 | 92,160 | 450 | 4 of 7 |
| `relu_after_affine` | 2 | 884,063 | 980,032 | 241,664 | 694 | 5 of 8 |
| `silu_after_cat` | 1 | 10,626,765 | 14,004,224 | 346,112 | 14,406 | 3 of 4 |
| `add_bias` | 2 | 4,967,983 | 4,276,224 | 2,359,296 | 20,736 | 3 of 3 |
| `maxpool` | 1 | 734,287 | 815,232 | 198,656 | 2,084 | 3 of 7 |
| `mul_scalar` | 1 | 873,222 | 1,044,480 | 122,880 | 1,980 | 3 of 3 |
| `quick_gelu` | 1 | 2,309,012 | 2,052,096 | 1,040,384 | 4,848 | 5 of 5 |

`qlinear_gelu_none` and `qlinear_gelu_tanh` compile to the same image, since GELU always runs in its tanh form.

These have no result at this revision:

- `gelu_tanh_after_bias`, passed on earlier code in 26 launches and 51,931,435 modeled cycles, and has not finished at this revision.
- `decoder`, passed on both inputs at atlas-mlir `4adbd8f25` with Merlin `5ef9ba0b0`, in 8 launches, 45,022,658 modeled cycles, and 60,401,920 DMA bytes, with 40 operations on Atlas and 25 on the host.
- `dit_step`, passed the check of the deploy on its four inputs at atlas-mlir `4b909902d` with Merlin `c8dab9a53`, in 112 launches and 99,927,760 modeled cycles, and two of the four were also simulated with `atlascc run`.
- `smolvla_denoise`, no finished run.
- `tinyllama`, cannot run as it is, since its weights take 986.5 MiB and the DDR window has 768 MiB.

## AMD hosts

On an AMD EPYC 9274F, `atlascc deploy` refuses the stored exports of `qlinear`, `add_bias`, `mul_gate`, `mul_inputs`, `silu`, and `silu_input`. The unchanged PyTorch graph gives another output there than the one that was recorded with the export on an Intel host. The cause is not proven. A linear layer that was exported on that AMD host itself deploys there and passes.

## RTL simulation

Three of the models also passed in RTL simulation with programs of atlas-mlir `4adbd8f25`, which are the programs of the table above. One input returned the golden bytes, and with one byte of it changed the run returned exactly the other bytes that penguin-perfmodel gives. They are:

- `attention`
- `rope`
- `qlinear`

Ten more passed in the same way with programs of earlier revisions:

- `llama_attention`
- `relu_after_residual`
- `qconv2d`
- `modulate`
- `qlinear_gelu_tanh`
- `add_of_products`
- `add_inputs`
- `mul_inputs`
- `silu`
- `quick_gelu`
