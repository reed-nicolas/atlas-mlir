# Source f32 matmul host

This example consumes a previously verified source-grid host bundle with
the generated headers, runtime sources and hashes checked by `build.sh`.
Set `TMPDIR` to a writable scratch directory and run from the repository root.

```sh
bash examples/handoff/source_mn/build.sh HOST_DATA FRESH_OUTPUT_DIR
```

For a fresh application use [atlascc deploy](../../../docs/deployment.md).
