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

The native lowering needs no indirect return. The one step that adds some is `call_blocks` in
`tools/line_loads.py`, which works on the final words of a placed image. It replaces a DMA command of 1 KiB or
more in straight code by `JAL link, routine`. The routine stands behind the last word of the image, one for loads
and one for stores, moves the block by commands of 32 bytes on four DRAM lines, waits for them, and returns by
`JALR x0, link, 1` with a NOP in its delay slot. The link names the delay slot of the call, so the return adds one.
The word before the command, a `DELAY` or a scalar word, moves into the delay slot of the call.
The wait of the command goes if a `DELAY` can take its cycle over or a call stands beside it, so that all other
instructions keep the distance that the scheduler has checked.
A `DELAY` before a command is waited for in full. A transfer that stays a command and is still in flight is waited for
before the call. Strict Penguin then runs the new words, first with a NOP for each transfer and each wait, so that no
stall hides two instructions that are too close, and then as they are, on random operands and against the words before.
Where it refuses the timing the image keeps its commands. Another result stops the build. An image in which a loaded
value may reach a branch or an address keeps its commands, since one run says nothing about its other paths.
`tools/transfer_calls.py` admits this one form and no other `JALR`,
and the delay, DMA order, and launch checks follow the routine at each of its calls.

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
