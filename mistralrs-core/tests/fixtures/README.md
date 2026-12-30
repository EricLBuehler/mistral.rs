# CPU and Metal conformance fixtures

Run the reference checks from the workspace root with `cargo test -p mistralrs-core --lib external_conformance`. The tests embed both files and need no Python environment or model download.

* `llama.safetensors` contains a randomly initialized two-layer Transformers Llama, three token sequences, uncached single-sequence logits, and per-layer keys and values for a batched three-token prompt and three decode steps. The generator checks cached logits against the single-sequence runs. Rust checks all vocabulary entries, reordered and repeated rows, and continuation after rejecting a token.
* `sdpa.safetensors` contains grouped queries, keys, values, and PyTorch scaled dot product attention outputs. Explicit masks allow either the entire causal prefix or the last three positions including the current token. Rust checks full attention and right-aligned suffixes of lengths three and one.

Both references use float32. Rust checks every element with absolute tolerance 0.000002 for float32 execution, including standalone attention. On CPUs using float16 KV storage, the model checks allow 0.0002 for cached keys and values and 0.0001 for logits. Run the tests again with `MISTRALRS_CPU_KV_F32=1` to check full precision in a fresh process. On a Metal-capable Mac, run the same references on both devices with `MISTRALRS_METAL_PLATFORMS=macos cargo test -p mistralrs-core --features metal --lib external_conformance`. Metal uses float32 throughout. The attention test also zero-pads the 16-wide heads to 64 while keeping the original scale to exercise fused attention against the same PyTorch outputs.

To regenerate from the workspace root with Python 3.12, run

```sh
uv run --no-project --python 3.12 --with torch==2.8.0 --with transformers==4.57.3 --with safetensors==0.8.0 python scripts/generate_conformance.py
cargo test -p mistralrs-core --lib external_conformance
```

The seed fixes the inputs for this environment. Random initialization and floating point results can vary across platforms or library versions. Review changes to both files before accepting regenerated references.
