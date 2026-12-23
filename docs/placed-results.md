# Results of the placed deployments

32 of the 37 test models pass at atlas-mlir `7538c6fd9` with Merlin `91ca062e5`, model2MLIR `9530de1`, penguin-perfmodel `6184baa`, and atlas-torchao `eea3fae`.

A model passes when three things hold for each of its inputs. The export deploys through Merlin's placed program. Its simulation in penguin-perfmodel returns exactly the bytes of the [golden](../python/atlas_mlir/exactness/README.md). A copy of the ELF with one input byte changed runs to its end and returns other bytes.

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

## More inputs

The 32 programs also returned the exact golden bytes on 1,434 further inputs, 41 to 61 for each model, in penguin-perfmodel. These hold random values, zeros of both signs, subnormals, the words around the limits of the quantizers, NaN, infinities, and words from all of BF16. In 23 of the models, 361 of these inputs also ran with the linked RISC-V ELF on the simulated board.

Only the final outputs are compared, and a quantizer maps NaN to 0. So a NaN or an infinity reaches an output for only 81 of these inputs, in 7 models. `relu_after_residual` returns only two words, so its runs say little.

## Models without a result at this revision

- `gelu_tanh_after_bias`, passed on both inputs at atlas-mlir `2ad4f1781` with Merlin `f7d41aff8`, in 25 launches, 51,930,320 modeled cycles, and 53,870,592 DMA bytes, with its 7 operations on Atlas.
- `decoder`, passed on both inputs at atlas-mlir `731d91a07` with Merlin `91ca062e5`, in 8 launches, 45,022,658 modeled cycles, and 60,401,920 DMA bytes, with 40 operations on Atlas and 25 on the host.
- `dit_step`, passed the check of the deploy on its four inputs at atlas-mlir `4adbd8f25` with Merlin `5ef9ba0b0`, in 57 launches, 96,743,317 modeled cycles, and 130,033,216 DMA bytes, and two of the four were also simulated with `atlascc run`.
- `smolvla_denoise`, no finished run.
- `tinyllama`, does not fit this board, since its weights take 1,051 MiB and the board has 1,024 MiB of DDR.

## Exports from another processor

`atlascc deploy` first replays the unchanged PyTorch graph on the host, and refuses the export when an output differs from the recorded one. This replay alone ran for the exports of 35 models. On an Intel Xeon Gold 6338, all 35 reproduce their recorded outputs. On an AMD EPYC 9274F it refuses nine of them, which are `qlinear`, `add_bias`, `mul_gate`, `mul_inputs`, `silu`, `silu_input`, `gelu_tanh_after_bias`, `decoder`, and `dit_step`.

PyTorch computes its matrix products with oneDNN, which picks its kernels by the instructions of the processor. The likely cause is that it picks kernels on the AMD host that the Intel host cannot run, and that these round a few values differently. For an export that was made on a processor without AVX512_BF16, set `ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI` for that deploy alone. With it, 34 of the 35 pass this replay on the AMD host. The first six of the nine were also deployed there in full with it, at atlas-mlir `731d91a07` and with the host code of that revision. They pass with the Atlas programs of the table above. In `dit_step` one linear layer with a single input row still rounds differently, and the reason is not known.

Do not set it for an export that was made on such an AMD host itself. A linear layer that was exported there deploys and passes without the setting, and is refused with it.

## RTL simulation

Seventeen of the models also passed in RTL simulation. For each, one input returned the golden bytes, and with one byte of it changed the run returned exactly the other bytes that penguin-perfmodel gives.

### The whole program of this revision

- `qlinear_k32`
- `mlp_cumsum_mlp`

### The same Atlas programs by digest, with older host code

- `attention`
- `rope`
- `qlinear`
- `mul_gate`
- `llama_attention`
- `maxpool`
- `modulate`
- `relu_after_residual`

### Programs of earlier revisions

- `qconv2d`
- `qlinear_gelu_tanh`
- `add_of_products`
- `add_inputs`
- `mul_inputs`
- `silu`
- `quick_gelu`
