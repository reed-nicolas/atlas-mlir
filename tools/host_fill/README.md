# Experimental host service

Set `ATLAS_HOST_FILL=1` for a placed DDR deployment to replace profitable resident loads in two sweeps or groups of four lines. The default is off. The transformation leaves the number of device instruction words unchanged. The serialized service uses one slot. The linker reserves each retained value from its producer through its last reader, including launches in between. The mailbox and any second slot use pages free for the entire launch. The second slot also needs a bank free of local Atlas accesses, separate from the mailbox, a spare register, and proof of every tile reader. Retained bus ports can occupy other pages in that bank. If a page does not fit, ordinary DMA stays in place.

With the existing `--allow-host-vector` opt-in, a 256-bit RVV host feeds eight scalar loads to one whole-register store. The core must run in machine mode. Other vector lengths, scalar builds, and cores without V use scalar stores. The opt-in does not qualify an ELF against Saturn errata. Spike needs `zvl256b` to exercise this path.

The host clears and verifies each ready word while idle. The device drains DMA and prior local reads before releasing a slot. The host publishes the generation only after copying, fencing, and observing the corresponding request. Each wait admits only the exact generation. After 1,048,576 failed reads Atlas executes EBREAK before any consumer. The eight DMA waits and delay precede the request. The host shares its poll budget across all requests and the final halt. An access that never returns still needs a platform watchdog.

A failed service quarantines the host and the static port descriptors. Ignore partial results. Stop the serving CPU before recovery. The platform owner calls `atlas_host_recover` with its synchronous reset and drain callback. A successful callback must quiesce the device and all outstanding memory writes. STOP alone is insufficient. Reset failure, stale halt status, or failed cache synchronization keeps the ports pinned. Successful recovery invalidates program residency. Reload all inputs and rerun the whole application from the beginning. The one-shot DDR harness returns a failing status and publishes no output hash on error. It has no in-process board reset.

A host that publishes the correct ready word before completing its copy violates the protocol. The hardware does not authenticate the payload. The checker below rejects this fault.

The ordinary Penguin CLI has no callback for a CPU write during a launch. Use a complete prebuilt release of the pinned Penguin revision with RTL numerics. Set `TCH` to that release's matching `target/release/deps/libtch-<hash>.rlib`. From the atlas-mlir checkout, link the event adapter and retain its hashes.

```sh
export ATLAS_HOST_FILL_DRIVER="$PWD/build/host-events"
bash tools/host_fill/link.sh "$TCH" "$ATLAS_HOST_FILL_DRIVER"
export ATLAS_HOST_FILL_SHA256=$(sha256sum "$ATLAS_HOST_FILL_DRIVER" | cut -d' ' -f1)
export ATLAS_HOST_FILL=1
```

Keep that environment for deploy and simulated board runs. Each request suspends the same Penguin core at the request store. The adapter checks the program counter, generation, first source address, and count of prior DMAs. The checker poisons each destination before its earliest permitted copy, waits for publication, checks the token and all copied bytes, and passes those bytes to Penguin. The independent strict run takes each slab from the immutable preload. The placed verifier reconstructs the original load order, compares the remaining DMAs, and checks the application outputs. A missing or mismatched adapter fails the check. Simulated cycles exclude host and link delays.

The service requires directly addressable immutable preload data and uncached VMEM. The DDR harness supplies a cache synchronization callback for ordinary ports. The generated caller accepts that contract or coherent memory and leaves port synchronization to the host runtime. No device writer may touch the immutable weights.
