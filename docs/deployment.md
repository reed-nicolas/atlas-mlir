# Deploy and run an authored export

The [atlascc CLI](https://github.com/ucb-bar/atlascc) drives the compiler and runs packaged deployments.

```sh
atlascc deploy EXPORT -o OUT
atlascc deploy EXPORT -o OUT --jtag
atlascc run OUT
atlascc run OUT --simulate
```

The default placement is DDR for FireSim and for boards with an SPI DDR loader.
`--jtag` places the application in scratchpad for a JTAG load and refuses a
scratchpad overflow. `atlascc run OUT` requires a supported board transport;
live SPI DDR runs currently refuse. Omit `-o` to use `EXPORT-deployment`.
`--simulate` runs the packaged positive and negative in Spike. Single-ELF
simulation uses the packaged inputs.

Authored exports use placed capture by default.
A connected device entry runs as one image. Merlin links separate images and compiled host regions when the graph crosses a host operation.
On DDR, images with no host region between them run back to back in one launch. The next launch starts where an image no longer fits instruction memory, needs a tensor in another layout or place, cannot move its ports, or would bring the loops of the launch to its cycle limit. Each image is compiled and checked alone, and the joined program is checked again.
A tile that only images make and read stays in banks 3 to 5 of VMEM from its store to its last reader, also over the end of a launch, and then its place serves the next tile. The tiles that save the most traffic for their room and time come first, and the others go through DRAM. While a launch runs with an image that may use these banks itself, such as a loop that holds many tiles, no tile stays there. Nothing else may write these banks between the launches of a run. In the DMA record of the exactness run, `kept_load` and `kept_store` count the bytes that such tiles move.
For example, two MLPs around a cumulative sum along the first dimension run as two images and one host region. With a sum along the last dimension they run as one image without a host region.
The SophiaLake target disables MXU FP8 pop for both placement checks and deploy because the instruction can emit NaN near saturation.
The required two-MLP test compares both packaged images with independent OOT builds. It uses the workflow's `ATLAS_BAREMETAL_IDE` checkout and RISC-V GCC on `PATH`.
Deploy checks each fixture against its sealed hardware replay and runs a one-byte input mutation.
Each placed deployment includes the program of each launch in `kit/application/tiles/<launch>/program.bin`, the compile record of its images in `kit/application/tiles/<launch>/<image>/compile.json`, and the placed checks in `kit/qualification/check.json`.
It also includes `kit/application/image-graph.json` with the ordered groups and host builds.
Equal images are compiled once, and each keeps its own copy of the compile record.
A later fixture copies the lowered program of fixture zero, and then its images, when its program, weights, design, tools, and sources are equal by SHA-256. It makes its own otherwise, and also where fixture zero ended before it finished them, so it can take the program and still compile the images.
It checks that program on its own inputs against its own golden, and makes the checks of its launches, objects, and kit itself. `shared_build` in its `deploy-status.json` holds the digests of what it took.
Where a fixture took both, the receipts show one compile. `tests/test_image_graph_deploy.py` shows that a second one gives the same images and host objects.
A dispatch name in an image's `compile.json` or `abi.json` is a position in that image, and `indices` in the group gives its dispatch in the program.
Use `atlascc run OUT --simulate` for fixture zero and `atlascc run OUT/fixtures/1 --simulate` for the second fixture.
A failed placement or check stops deployment.

If an authored rule refuses capture, `atlascc deploy EXPORT -o OUT --allow-retained` permits the retained provider for fixture zero.
Without permission, `deploy-status.json` records `REFUSED`, the attempted provider, and the rule's reason.
A successful deploy and each run's `provider.json` record the selected provider.
A retained EXACT compares against that provider's reference and does not qualify a placed image.

Use Merlin and model2MLIR at the pins of `pyproject.toml`, with xDSL 0.75,
Torch 2.10, and `ml-dtypes`. Set `MERLIN_OOT_DESIGN` to Merlin's
`examples/designs/atlas/spec` and `ATLAS_OOT_BIN_DIR` to the Atlas native
build's `bin` directory. The authored K32 and K64 path binds the device tile
images and uses the original authenticated archive for the independent
reference.

## Host ELF checks

The final ELF check refuses any `fence.i`, any `vfmv.f.s`, and any FP-register
write followed by an FP load to the same register, naming the address: the
chip's Shuttle core keeps ucb-bar/shuttle issues 19 and 20 and the bug PR 22
fixes. It decodes the executable section bytes with the core's 16- and 32-bit
instruction lengths, so `.word` and `.insn` encodings, and instructions that
straddle data directives, are checked too. The Shuttle decoder follows immediate
targets within executable sections. The scalar gate sweeps each executable section
linearly from its start and verifies its file-backed load placement. It refuses vector
instructions. `csrrs` with `x0` only reads. `csrrc` and `csrrci` only clear bits, and
write and set immediates cannot set VS in bits 10:9. The gate allows a register
write to `mstatus` only as the fourth instruction of the generated startup's
fixed 24-byte status sequence. All 24 bytes must match at the ELF entry. It
refuses other register writes to `mstatus`, `sstatus` and `vsstatus`, and any
`csrrw`, `csrrs` with a nonzero register source, or `csrrwi` or `csrrsi` with a
nonzero immediate on `mie`. Startup clears `mie`, enables FS for the hard-float
ABI, and clears VS after the FS write.

The loader starts the hart in M-mode at the ELF entry, and every later control
transfer, including trap entry and return, lands on an instruction boundary of
the linear decode of an executable section. Executable sections hold only
instructions, and nothing outside the ELF's own code (a debugger or another
image) changes `mstatus` or `mie`.

`deploy(..., allow_host_vector=True)` warns once about the lowest-address vector
instruction, or the lowest-address refused CSR write. Every opted-in receipt records
`host vector unchecked against Saturn errata`. Other deployment checks still apply.

Every fetched instruction, including fallthrough across a section end, must come
from the unchanged bytes of a checked executable section. On the target, only
`mie` controls maskable interrupt enables (no writable delegated aliases); initial
entry and each recovery sequence must run without traps or non-maskable interrupts.

## JTAG package validation

```sh
python OUT/kit/bench/run_kit.py OUT/kit --dry-run
python OUT/kit/bench/check_rung.py kit --bundle OUT/kit --dry-run
```

atlascc supplies the complete runner mapping for JTAG deployment; the compiler refuses JTAG packaging without it. Staged JTAG packages also require
`composed_tcl.py` for the bench transport. Both checks must pass. A dry pass provides no execution evidence or transport permission.

## Board DDR package layout

Without `--jtag`, `atlascc deploy EXPORT -o OUT` always places the application in the board's DDR as one ELF for the board loader; there is no automatic choice between the on-chip window and DDR. Every DDR fact comes from the declared SoC (`atlas_mlir_native/penguin_sophialake.json`, region `ddr`: 1 GiB at 0x80000000 on SophiaLake). The authored compiler publishes an `oot_fixed_window`, performs a sizing link, and validates the final host end against that fixed window. `AuthoredStages.measure` returns no second-build arguments. The host begins at the DDR base, which is also the ELF entry. The stack is the declaration's `host_stack` (8,192 bytes); the link refuses a generated stack bound above it. The writable window load holds the bound inputs, outputs, and scratch. The parameters end the window data in their own read-only load (section `.atlas_parameters`, named by the Atlas provider), followed by the instruction images, which the host copies to IMEM. Every ELF load lies in DDR, and nothing loads into VMEM: the program's DMA fills it. A bench-staged plan keeps every tensor on the bench host, so a board deployment refuses it. Reference, objects, bind, the EXACT gate with its executed mutation, link, and packaging are the same stages as above. The package has the ELF, its negative, the expected output bytes, and `bench/soc.json`, the declaration it was placed against, and no bench runner. `atlascc run OUT --simulate` runs it on the simulated board, and `atlascc run OUT` refuses until the board's SPI loader exists. A board program ends the way the declared board host learns that it ended (`board_program` in the declaration): both known DDR hosts, the FireSim tethered image and SophiaLake's UART-TSI host, start the chip over TSI and end the run on a `tohost` write, so the image is built with `PENGUIN26_EXIT_TOHOST=ON` and has `tohost` and `fromhost`; `--jtag` images keep it off. Puffin's host is unconfirmed. A 0 exit code means only that `main` returned 0; the pass rule stays the `ATLAS STATUS`, `HASH`, and `COMPLETE` records. The image's clock comes from the board it runs on: the declaration's `carriers` list gives each board its placement (`onchip` or `ddr`) and the chip clock it supplies. `--jtag` picks the placement, which picks the carriers, and deploy takes every carrier of that placement (`albatross` at 100 MHz with `--jtag`; `firesim-tethered` and `puffin` at 500 MHz without it). A second carrier of one placement with another clock needs a carrier-named target, which is not built yet. Deploy refuses when no carrier has the placement, when one declares no clock, or when they disagree; there is no clock flag. The clock sets `SYS_CLK_FREQ`, `MTIME_FREQ`, and the UART divisor (clock / baud - 1: 867 at 100 MHz, 4339 at 500 MHz), is compiled into the published deployment, and the package names its carriers in `bench_facts`. The board budget is 12,000,000,000 chip cycles, recorded as `platform_assumptions.timeout_cycles` and as `timeout_seconds` at the carrier clock (120 s at 100 MHz, 24 s at 500 MHz). The serial-TL link clock belongs to each FPGA bitstream, not to a carrier, so no package byte depends on it.

A board deployment puts the constants that the instruction images read where they are read, so the host does not copy them, apart from the exceptions below. They form one read-only load (section `.atlas_resident`, `resident` in the deployment, the memory plan, and the loader manifest) at the end of the DDR, and the device window ends where this arena starts. Each tile, or each range that a loop reads, has a place of its own at a multiple of 4,096 bytes, in the layout that its image reads. A constant that images read in two layouts has a place for each, and launches that read the same piece share it. A tile that a host region only cuts, joins, permutes, repeats, or pads from constants is a constant too: the link makes it, equal ones are one, and the region on the board leaves it out. The linker changes only the words that set DRAM addresses, walks the moved image again to compare every address, and splits no launch for a constant that has a place here. A constant that a host region reads stays in the parameters, also when an image reads it too. The host still copies constants from the parameters for an image whose address words cannot move, for a loop range that also holds other tensors, and in every `--jtag` deployment. The device window bounds every store, so neither the host's port copies nor an Atlas store may reach the arena, and loads may. The EXACT check compares each constant with the bytes that the loader writes, runs every launch with its live ports and its constants as separate memory, compares the host's copy of the arena after the run, and refuses a store of the device into it. The final link checks the arena in the ELF against the published bytes. `atlascc run --simulate` refuses a run that changed any read-only load. Deploy refuses a model whose window and arena do not fit the DDR.

A launch in the board's DDR also loads a tile straight from the host's tensor if its 32 rows of 64 bytes stand there at one distance that is a multiple of 32 bytes. It still goes through its port where the image cannot take another address for it, for example as part of a loop's range, or if a word of its address also serves another tile. The host checks before the launch that the tile stands at the address in the program, at a multiple of 32 bytes. As for a port, the host has to be coherent, or its cache hook has to write these rows back. On the chip, Atlas loaded 64 KiB right while the last 16 KiB were still dirty in the host's cache.

A launch in the board's DDR also reads a tensor where an earlier launch stored it, and the host does not carry it in between. That needs the same type, layout, and size on both sides, a reader that can move, and no launch in between that cannot. A loop reads its whole range in place where the tiles already lie at its distances in one range that a launch stored, whoever else reads them there. Else one launch must be able to store all tiles of it side by side, and no launch before may read one of them elsewhere. An image that reads one tile of a loop's range alone gets one more word behind the LUI of its address where the tile stands at no multiple of 4,096 bytes. The stored tensor keeps its place until its last such reader is through, and the EXACT check refuses a program in which something else is written there. The host still reads the rows that an output or a host region uses. These places only move up. If the DDR has no room for them, a loop shares a stored range only with loops that read the same one. Deploy has no other way back to copies, so a program that nearly fills the DDR can be refused although it would fit with them.

When the host joins or turns tiles into the output, it reads those that nothing else takes straight from the ports where their launch stored them, unless a launch that cannot move comes after it. The EXACT check runs the same reads.

The board kit also contains `memory-plan.json` and `loader-manifest.json`, both covered by `SHA256SUMS`, and both naming the SoC declaration by identity and SHA-256. The memory plan records the measured host exclusion, device window, linker sections, allocations, host symbols, and instruction image addresses. The loader manifest describes every PT_LOAD and the resident weight range as offsets into the same `chip.elf`, with SHA-256 hashes for chunks of at most 1 MiB and separate zero-fill tails. Weights are never duplicated in a second load image. Loading over SPI on Puffin is assumed. `atlascc run` loads from these files; they do not establish loader or board execution. Resume identity is each chunk's destination, length, and hash on one board session, so chunks shared by another ELF, such as its weights, are not loaded again; any write over a chunk's range forgets it. Every chunk must be verified at its destination and all zero-fill tails cleared before entering the ELF. The negative ELF remains a qualification artifact and is not selected by this loader manifest.

The F2 packaging scripts build the PMU payload for the TL200 FireSim image
agfi-00698ddb0f8dd80db in the deployment directory. The harness prints the ordered snapshot after STATUS
and before HASH. The F2 runner checks these records.
Simulation uses the ELF pair under simulation/ with counters disabled.

## Existing staged packages

A staged application (`mode: bench_staged`) is an ordered schedule of step packages, with the bench host holding every tensor. Each step package gets measured objects, and its sizing link must place them, its stack, and its heap inside its own host window; a step that does not fit is blocked, named in `deploy-status.json`, and the deployment's status is `PACKAGED_BLOCKED` instead of `PACKAGED`. The composed plan binds application inputs from the capture, step inputs, weights, and outputs as byte ranges of whole values, and references the application outputs with the independent source reference; every output reference must be nonzero. Before any link, the composed plan runs in simulation, each step as its generated application with every launch in the pinned functional model, and so does its declared negative, one byte change of the first application input that must fail at a referenced output. Bind chooses it with the independent reference: the first, middle, and last nonzero elements, each with bit 6 and then bit 7 of its most significant byte flipped, are evaluated in that order on the source inputs, and the first whose reference changes an application output is executed; `bundle/manifest.json` (`staged.negative`) records it and every candidate tried, and bind refuses if none changes an output (a trained model can absorb a single saturated pixel). Its receipt is `OUT/composed-check.json`. Each step is then linked with zero bytes in its input ranges (the runner writes inputs and weights before every start), and the package holds the step ELFs, values, ranges, references, negative, receipt, and runner. Simulation needs Spike, `dtc`, the pinned model, and `COMPOSED_MODEL_PYTHON`; each step runs with the checker's `penguin_runtime.py` in `python/atlas_mlir/exactness`.

`atlascc run OUT --simulate` reruns the package with each linked ELF unchanged in Spike and the simulated Atlas devices, then its negative. A `PACKAGED_BLOCKED` package simulates each blocked step as its application, and `atlascc run OUT` refuses it. Intermediate step boundaries are not referenced: only application outputs are compared. Staged packages carry simulation evidence only; no staged deployment is qualified on silicon.

On refusal or failed checking, preserve the status, receipts, and complete logs.
Stop, diagnose the reported stage, and use a fresh output for a corrected deploy.
Never edit a receipt or substitute reference bytes to obtain a pass. Clock
metadata is the declared carrier clock (100 MHz and UART divisor 867 for
`--jtag` kits), from the 115200 baud the SoC description declares for UART0; it
is not a measurement of the board clock.

Inherited Atlas priority grouping and selected fusion lists remain temporary.
Their replacement is declared implementation families with Merlin selecting the
cover. No model-specific policy or schedule is added by deployment packaging.
