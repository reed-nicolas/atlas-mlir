# Experimental host service

Set `ATLAS_HOST_FILL=1` for a placed DDR deployment to replace profitable pairs of resident half-line loads. The default is off. The transformation leaves the number of device instruction words unchanged. The serialized service uses one slot. The linker reserves each retained value from its producer through its last reader, including launches in between. The mailbox and any second slot use pages free for the entire launch. The second slot also needs a bank free of local Atlas accesses, separate from the mailbox, a spare register, and proof of every tile reader. Retained bus ports can occupy other pages in that bank. If a page does not fit, ordinary DMA stays in place.

With the existing `--allow-host-vector` opt-in, a 256-bit RVV host feeds eight scalar loads to one whole-register store. The core must run in machine mode. Other vector lengths, scalar builds, and cores without V use scalar stores. The opt-in does not qualify an ELF against Saturn errata. Spike needs `zvl256b` to exercise this path.

The host clears and verifies each ready word while idle. The device drains DMA and prior local reads before releasing a slot. The host publishes the generation only after copying, fencing, and observing the corresponding request. A missing or wrong ready word leaves Atlas waiting. On error, stop the caller and reset the device before reusing ports. Keep an external watchdog for stalled bus accesses.

The ordinary Penguin CLI has no callback for a CPU write during a launch. Use a complete prebuilt release of the pinned Penguin revision with RTL numerics. Set `TCH` to that release's matching `target/release/deps/libtch-<hash>.rlib`. From the atlas-mlir checkout, link the event adapter and retain its hashes.

```sh
export ATLAS_HOST_FILL_DRIVER="$PWD/build/host-events"
bash tools/host_fill/link.sh "$TCH" "$ATLAS_HOST_FILL_DRIVER"
export ATLAS_HOST_FILL_SHA256=$(sha256sum "$ATLAS_HOST_FILL_DRIVER" | cut -d' ' -f1)
export ATLAS_HOST_FILL=1
```

Keep that environment for deploy and simulated board runs. Each request suspends the same Penguin core at the request store. The adapter checks the program counter, generation, first source address, and count of prior DMAs. The checker poisons each destination before its earliest permitted copy, waits for publication, checks the token and all copied bytes, and passes those bytes to Penguin. The independent strict run takes each slab from the immutable preload. The placed verifier reconstructs the original load order, compares the remaining DMAs, and checks the application outputs. A missing or mismatched adapter fails the check. Simulated cycles exclude host and link delays.

The service requires directly addressable immutable preload data and uncached VMEM. The DDR harness supplies a cache synchronization callback for ordinary ports. The generated caller accepts that contract or coherent memory and leaves port synchronization to the host runtime. No device writer may touch the immutable weights.
