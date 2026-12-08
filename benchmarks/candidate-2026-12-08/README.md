# Candidate evaluation — 2026-12-08

## Evidence and scope

Sixteen candidate-only configurations completed across eight full VIBE bases (6,098,929 distinct base vectors; 8,000 evaluation queries across datasets). Two datasets were skipped before execution because the disk guard reported insufficient space: HotpotQA 28.50 GiB required, MS MARCO 70.46 GiB required, both with 18.28 GiB available. No subsampling. This is a research release candidate, not an accepted upstream benchmark or independently replicated result.

The 16 result files and 16 configs are byte-identical to the supplied diagnostics archive (Git blob hashes verified). SHA-256 checksums in the original archive matched all 16 results, 16 configs and eight merged reports. The merged reports and full archive are not included here; their original hashes are recorded in [provenance.json](provenance.json). Original raw capture hashes and sizes are recorded but the 758,598,460 bytes of raw files were absent from the diagnostics archive. Dataset bytes and executable were not provided for independent rehashing; their hashes are run-reported. No null metric has been imputed.

Pinned [candidate source](https://github.com/alfareroelfarero/vq-bench/tree/85f61364a831bece471d109212aa1114ac298007), [upstream](https://github.com/pinecone-io/vq-bench/tree/10250332708c4b09fad60feb7301486ea4c3d786), VIBE revision 07b387891a221b7b073b83d2f752b76462e5fa03, Rust 1.100.1, x86_64 Linux, Intel Xeon 2.20 GHz, one thread, seed 1, n_fit=25000, n_reconstruct=10000, n_eval=1000, 100 shipped candidates per query, fresh streamed encoding in independent batches. All use debias=false and sweeps=0; Llama alone uses unit=false. Recall@100=1 is tautological for a 100-candidate pool and does not measure global retrieval. Llama exp_sos at temperature .05 is null in the original outputs; KL/TV and score error are unfavorable on Llama and require investigation. Raw timing is candidate scoring, not full ANN latency; encode_peak_bytes is harness-reported allocation, not process RSS.

## Candidate measurements

| Dataset | b | Bits/dim | Recall@1 | Recall@10 | MSE reconstruction | Median scoring (µs) |
|---|---:|---:|---:|---:|---:|---:|
| arxiv | 2 | 2.01051 | 84.40% | 86.99% | 0.0473323 | 190.661 |
| arxiv | 4 | 4.01051 | 93.90% | 95.70% | 0.00382101 | 189.703 |
| ccnews | 2 | 2.01068 | 84.90% | 87.64% | 0.0523987 | 190.758 |
| ccnews | 4 | 4.01068 | 95.40% | 96.06% | 0.00427465 | 192.858 |
| coco | 2 | 2.01087 | 22.00% | 39.03% | 0.0238647 | 191.025 |
| coco | 4 | 4.01087 | 65.90% | 76.06% | 0.00192983 | 189.657 |
| imagenet | 2 | 2.01573 | 68.70% | 76.93% | 0.0765394 | 126.385 |
| imagenet | 4 | 4.01573 | 85.30% | 89.13% | 0.0128019 | 125.451 |
| laion | 2 | 2.01575 | 47.90% | 52.46% | 0.0944348 | 125.566 |
| laion | 4 | 4.01575 | 77.40% | 80.85% | 0.0164281 | 125.199 |
| landmark | 2 | 2.01059 | 82.40% | 87.26% | 0.0246893 | 193.66 |
| landmark | 4 | 4.01059 | 95.70% | 96.03% | 0.00199789 | 189.34 |
| llama | 2 | 2.31301 | 7.90% | 22.04% | 12.0683 | 31.978 |
| llama | 4 | 4.31302 | 46.00% | 59.56% | 1.05209 | 31.876 |
| yahoo | 2 | 2.02102 | 77.60% | 80.80% | 0.116133 | 96.462 |
| yahoo | 4 | 4.02103 | 93.80% | 94.07% | 0.00914448 | 96.221 |

## Exploratory cross-protocol comparison (not a leaderboard)

Official source: [August 2026 aggregate](https://github.com/pinecone-io/vq-bench/blob/10250332708c4b09fad60feb7301486ea4c3d786/docs/results/aug-2026.json), Git blob 4e42d4f72decef6bf23a196a4fdd1aa1f46d5779. Select the 12 nominal b=2 or b=4 baselines (PQ/OPQ/OPQ-par use 256 centroids, section_dim=4 or 2), plus Dyadelta. One-bit RaBitQ, ITQ and ITQ-asym are excluded from this specific matched-nominal-rate summary. Each dataset and bit setting has equal weight; rank is 1 + number of strictly greater recall values. No timing comparison across environments, no statistical significance or matched-protocol dominance asserted. The published baseline used 1000 candidates and n_reconstruct=1000, 40 threads; this candidate run used 100 candidates and n_reconstruct=10000, one thread. Dataset revisions and fitting protocol must also be reconciled before making causal accuracy claims. Nominal rate differs from actual bits/dim.

| Method | Mean 2b | Mean 4b | Mean | Mean rank | Numerical firsts |
|---|---:|---:|---:|---:|---:|
| OPQ | 72.79% | 87.94% | 80.36% | 2.31 | 3 |
| OPQ-par | 72.82% | 87.81% | 80.31% | 1.94 | 6 |
| Dyadelta | 66.64% | 85.93% | 76.29% | 2.94 | 6 |
| EDEN-prod | 57.98% | 83.39% | 70.69% | 4.63 | 1 |
| EDEN-MSE | 57.67% | 83.36% | 70.52% | 5.06 | 0 |
| E-RaBitQ | 57.92% | 82.30% | 70.11% | 5.94 | 0 |
| PQ | 57.63% | 82.53% | 70.08% | 6.25 | 0 |
| TurboQuant-MSE | 55.68% | 81.52% | 68.60% | 7.38 | 0 |
| TurboQuant-prod | 50.27% | 76.55% | 63.41% | 9.31 | 0 |
| Scalar | 40.34% | 76.34% | 58.34% | 10.13 | 0 |
| QJL | 48.21% | 57.68% | 52.94% | 10.88 | 0 |
| MinMax | 29.73% | 64.43% | 47.08% | 11.63 | 0 |
| SimHash | 37.83% | 47.53% | 42.68% | 12.63 | 0 |

Descriptively Dyadelta is third by mean Recall@10, has six numerical firsts and 12 top-three values, and exceeds E-RaBitQ in 14 of 16 numerical comparisons. This is not a verified rank or victory. Actual serialized bits/dim is lower than the published E-RaBitQ at all 16 matched nominal rates; savings 1.79–7.50%, under the reported storage accounting. OPQ/OPQ-par and PQ on LAION are important comparators. COCO and Llama are clear weaknesses relative to OPQ. See [comparison.csv](comparison.csv), [comparison-summary.csv](comparison-summary.csv), [storage-comparison.csv](storage-comparison.csv).

## Reproduction

Run from the pinned candidate fork with the exact archived configuration for each dataset/bit pair. Use Linux with HDF5 development libraries, Rust 1.100.1, and verify dataset provenance before execution. Use at least 100 GiB free disk for the largest datasets. From the root of the pinned checkout:

```sh
cargo +1.100.1 test --release --locked dyadelta
cargo +1.100.1 build --release --locked
./target/release/vqb show quantizers
# After obtaining and formatting the VIBE dataset using the pinned checkout:
./target/release/vqb data info yahoo
./target/release/vqb run /absolute/path/to/yahoo-dyadelta-b2-seed1.json --dry-run
./target/release/vqb run /absolute/path/to/yahoo-dyadelta-b2-seed1.json --fresh --stream
```

Use the fork's data commands and compare source/formatted hashes against provenance. Preserve all per-run JSON, raw, logs, config, and model metadata. For untested HotpotQA and MS MARCO use the same normalized config with only dataset and bit setting changed. Do not mix independent timings as though interleaved. The above manual sequence was derived from the recorded run commands, not re-executed in this audit.

## Native preflight evidence

The supplied preflight archive `dyadelta-preflight-1796723136460648593.zip` (SHA-256 `3a7c7ca138bac031ee49c4bd51bc27c0ec272349715048117e628bfbea04fc74`) was CRC-checked. Its `build-status.json`, `logs/git-checkout.log`, `logs/full-tests.log`, `logs/build.log`, and `synthetic-status.json` report the exact candidate fork commit `85f61364a831bece471d109212aa1114ac298007`, Rust 1.100.1, 287 passed tests (233 + 54), one ignored, zero failed, successful release build and ten successful synthetic dataset smokes. The recorded binary SHA-256 `5b38661458d4106811df5181427600b1b37d2cab5b8bc81ea26b028bde0d12fd` matches the binary hash reported in the candidate run provenance. The binary and datasets were not supplied for independent rehashing; this is supplied execution evidence, not a fresh local or independent replication.

See [preflight-evidence.txt](preflight-evidence.txt) for the recorded test/build summary (derived from the supplied archive, not a full log).
