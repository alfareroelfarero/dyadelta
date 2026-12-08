# Upstream integration

The measured research adapter implements VQ-Bench's native Rust Quantizer trait. It is not a full ANN index or an accepted upstream contribution.

## Current candidate

- Fork: https://github.com/alfareroelfarero/vq-bench/tree/85f61364a831bece471d109212aa1114ac298007
- Upstream base: `10250332708c4b09fad60feb7301486ea4c3d786`
- Registry name: `dyadelta`
- Exact archived source: [dyadelta.rs](../benchmarks/candidate-2026-12-08/integration/dyadelta.rs), Git blob `4f4b039b3ac96c2bdfd72db6b7a0f33c7d2e69c7`.
- Configuration: b=2 or 4, debias=false, sweeps=0, unit=true except Llama.
- [Candidate reproduction and results](../benchmarks/candidate-2026-12-08/README.md)

The supplied preflight archive `dyadelta-preflight-1796723136460648593.zip` (SHA-256 `3a7c7ca138bac031ee49c4bd51bc27c0ec272349715048117e628bfbea04fc74`) was CRC-checked. Its `build-status.json`, `logs/git-checkout.log`, `logs/full-tests.log`, `logs/build.log`, and `synthetic-status.json` report the exact candidate fork commit `85f61364a831bece471d109212aa1114ac298007`, Rust 1.100.1, 287 passed tests (233 + 54), one ignored, zero failed, successful release build and ten successful synthetic dataset smokes. The recorded binary SHA-256 `5b38661458d4106811df5181427600b1b37d2cab5b8bc81ea26b028bde0d12fd` matches the binary hash reported in the candidate run provenance. The binary and datasets were not supplied for independent rehashing; this is supplied execution evidence, not a fresh local or independent replication.

The Apache-2.0 text and original notice used by the fork are preserved, along with upstream's MIT license. Legal and dependency review remain open.

## Historical adapters

The immutable reference modules `src/quantizers/riq_tangent.rs` and `src/quantizers/riq_tangent_next.rs` are retained for the historical three-dataset comparison. Run `scripts/prepare_vqb.py` to install them into a fresh pinned upstream checkout; their registry names are `riq_tangent` and `riq_tangent_next`. The script checks exact source hashes. The root standalone crate is a separate implementation and is not included in the benchmark adapter build.
