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
