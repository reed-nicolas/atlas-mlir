# Instruction memory and reduction unrolling

## Capacity and control flow

The selected source configuration provides **128 KiB of IMEM**, or 32,768
four-byte instructions. CMake derives the compiler capacity from
`runtime/selected-host-map.json`; the host tools consume the same selection.
This replaces the former 2,048-word generated-program restriction.

Lowering checks the untimed size. Stream rewriting resolves branches again
when waits, scheduling or delays change layout. An out-of-range conditional
branch becomes an inverted short branch around a long `JAL`; its original
delay slot still executes on both paths. The jump gets its own NOP slot.
Layout expansion repeats until offsets stabilize. Generated correspondence,
physical hazards, and timing remain checked.

The native lowering needs no indirect return. Two steps on the final words of a placed image add some. `call_blocks` in
`tools/call_blocks.py` replaces a DMA command of 1 KiB or more in whole groups of 256
bytes, also in a loop, by `JAL link, routine` with a `DELAY` of 3 in the delay slot, in which a scalar load right
before the call ends. The routine stands behind the last word of the image, one for loads and one for stores, moves
the block by commands of 32 bytes on four DRAM lines, waits for them, and returns by `JALR x0, link, 1`. The link
names the delay slot of the call, so the return adds one. Every other word stays, also the `DELAY` before a command
and the wait behind it. A call right behind a `VSTORE` to the bank of its block, or when one of the two
addresses is not known, gets a `DELAY`, since its first transfer could come while the store holds the bank. An image may
grow, since a block pays for the words by its time.

Strict Penguin then runs the new words, first with a NOP for each transfer and each wait, so that no stall hides two
instructions that are too close, and then as they are, on random operands and against the words before. A refusal,
another result, or another moved byte stops the build, and so does a transfer that would hold its slot of the DMA ring
across a call of a routine. An image in which a loaded value may reach a branch or an address keeps its commands, since
one run says nothing about its other paths. A command stays where a scalar load stands two or three words before it,
since a wait between them could bring the write of the load and that of the link into one cycle.
`tools/transfer_calls.py` admits this form, that of a run below, and no other `JALR`. The delay, DMA order, and launch
checks follow the routine at each of its calls, and the DMA order check refuses a routine that returns before its own
transfers are complete.

`call_runs` in `tools/call_runs.py` then keeps one copy of each run of words that the image repeats. Two runs are equal
when only DRAM addresses differ. A call states these addresses in registers that the image does not use, and the run
copies each of them with an `ADDI` in place of its `LUI`, so its words keep their cycles. A run is called by `JAL link`
with a NOP in the delay slot and returns by `JALR x0, link, 1`. It can call the routines, but no run, and it never holds
part of a loop. `check_runs` takes the calls back and refuses an image that is then not the same word for word. An image
whose calls break an issue floor shares no run. Only runs that save 16 words or more are called. The option
`share-bodies` of `--compose-atlas-program`, which is off by default and which no driver passes, joins whole functions
that differ only in DMA addresses, before allocation, while these runs repeat inside one function.

Final encoding checks capacity after spills, DMA waits, delay instructions,
branch expansion and termination. Set `program-size-limit-bytes`
on `--lower-atlas-virtual-to-machine` to test a smaller limit. Compilation
fails when an image exceeds the selected capacity.

Each binary starts at word zero and is linked independently. Program sets use
explicit host dispatch between images, preserving carried BF16 state where the
streaming policy admits it. Their combined byte count is not one resident image.

## K unrolling

M and N are output dimensions; K is the ordered contraction reduction.
Factor 4 groups four continuation tile steps into each K-loop iteration.
The first tile still resets the accumulator. Cleanup handles incomplete groups.
Layer and denoising loops are not unrolled by this setting, and a factor of four
does not imply a fourfold speedup.

Compare the final word count and execution cycles for each compiled variant.
Keep allocation and capacity failures in the results. See
[single-program profiling](single-program-profiling.md) for the measurement scope.
