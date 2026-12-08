# Release gates

Reference snapshot: e08a09c98e982c061c376d0d387b0acff087803b. Historical adapter source, notebook and aggregate JSON are immutable; new implementations are versioned separately.

| Gate | Current evidence | Closure |
|---|---|---|
| 01 reference | pinned Git blobs, SHA-256, 54 records | run integrity verifier |
| 02 safe inputs | standalone checked Result API | native tests and review |
| 03 Rust SDK | dependency-free crate and example | compile and test supported platforms |
| 04 format | DYAD v1 envelope, documented legacy import | roundtrip/corruption tests and compatibility review |
| 05 mathematics | contract/property matrix | passing native tests |
| 06 robustness | deterministic mutation and concurrency tests | coverage-guided fuzz campaign |
| 07 performance | prepared query, direct packed score and synthetic harness | repeated hardware-controlled measurements |
| 08 fitting | stable chart, early convergence exit | quality/time ablation on independent datasets |
| 09 reproducibility | pinned adapter, notebook and hash-gated runner | dataset hashes and complete run logs |
| 10 inference | paired raw reader/bootstrap and prospective protocol | current raw captures and multi-seed confidence intervals |
| 11 supply chain | no standalone dependencies, locked source and rights checklist | CI, upstream dependency and rights review |
| 12 release | documentation and release candidate | all publication gates, no unsupported claims |

No gate is closed merely because a file was added. The historical benchmark is not evidence that the standalone implementation passes. Do not publish a stable release or change repository visibility until rights, security and reproducibility have been reviewed.

See [audit record](AUDIT_2026-12-08.md) for actually executed checks and blockers. The standalone Cargo manifest has publish=false intentionally.

## Candidate evidence update (2026-12-08)

- Candidate fork at 85f61364a831bece471d109212aa1114ac298007: filtered native tests 6/6 passed in the supplied log; 16/20 real configurations completed, 16 exact result files and configs imported. This does not close standalone native validation or fresh GitHub CI.
- Remaining before a stable release: raw capture recovery, two disk-blocked datasets, matched-protocol competitive runs, multi-seed uncertainty, independent replication, CI and rights/history review. Research pre-release documentation prepared; no tag, DOI or stable release is claimed.
- See [candidate report](../benchmarks/candidate-2026-12-08/README.md).

## Prepublication distinction

The supplied preflight archive `dyadelta-preflight-1796723136460648593.zip` (SHA-256 `3a7c7ca138bac031ee49c4bd51bc27c0ec272349715048117e628bfbea04fc74`) was CRC-checked. Its `build-status.json`, `logs/git-checkout.log`, `logs/full-tests.log`, `logs/build.log`, and `synthetic-status.json` report the exact candidate fork commit `85f61364a831bece471d109212aa1114ac298007`, Rust 1.100.1, 287 passed tests (233 + 54), one ignored, zero failed, successful release build and ten successful synthetic dataset smokes. The recorded binary SHA-256 `5b38661458d4106811df5181427600b1b37d2cab5b8bc81ea26b028bde0d12fd` matches the binary hash reported in the candidate run provenance. The binary and datasets were not supplied for independent rehashing; this is supplied execution evidence, not a fresh local or independent replication.

A research preview may report incomplete datasets and single-seed comparisons if clearly labeled. Before public distribution, however, require verified redistribution authority, a clean history-free publication snapshot, a reviewed content manifest, and an honest build/test status. Do not expose the private development history. Production readiness, standalone CI and independent multi-seed comparisons remain separate gates.
