# Dyadelta

**Relational tangent-space vector quantization for compact similarity search.**

Dyadelta is a research implementation of a lossy vector quantizer for normalized embeddings, with an explicit norm-storage mode for non-unit vectors in the benchmark adapter. It encodes an embedding relative to one of four learned unit anchors, quantizes its tangent direction, and stores an adaptive angular index. Similarity can be evaluated directly on packed codes.

This repository contains the exact Rust implementations used in the December 2026 VQ-Bench experiment, an integration tool, the original experimental notebook and all 54 aggregate result records. It is a research release candidate, not an ANN index, production SDK or LLM training system. A separate experimental standalone Rust crate is included; the published results apply only to the unchanged VQ-Bench adapters.

## Latest candidate evaluation (2026-12-08)

**16 completed configurations / 20 planned, eight full VIBE datasets, 6,098,929 base vectors.** Six filtered native Dyadelta tests passed in the pinned VQ-Bench fork. Two datasets were skipped by the disk guard, not by quantizer failure. All 16 original result JSONs and configs are preserved with checksums. See [candidate evidence and protocol](benchmarks/candidate-2026-12-08/README.md), [summary CSV](benchmarks/candidate-2026-12-08/summary.csv), [provenance](benchmarks/candidate-2026-12-08/provenance.json), and [exploratory comparison](benchmarks/candidate-2026-12-08/comparison-summary.csv).

| Dataset | Recall@10 2b | Recall@10 4b |
|---|---:|---:|
| arxiv | 86.99% | 95.70% |
| ccnews | 87.64% | 96.06% |
| coco | 39.03% | 76.06% |
| imagenet | 76.93% | 89.13% |
| laion | 52.46% | 80.85% |
| landmark | 87.26% | 96.03% |
| llama | 22.04% | 59.56% |
| yahoo | 80.80% | 94.07% |

The August 2026 published baselines used 1000 candidates per query versus 100 for this run. The exploratory comparison is not an official ranking or evidence of statistically established accuracy superiority. See the candidate report for scope, weaknesses and missing raw captures.

Verify the imported evidence with `python3 scripts/verify_candidate_results.py`.

## Historical same-protocol comparison (three datasets)

Fixed configuration: **RIQ Tangent Next**, no refinement, no debias, unit-vector mode. Best baseline Recall and fastest baseline median latency are separate extrema among the tested EDEN, E-RaBitQ and TurboQuant configurations at the same nominal bit budget.

| Dataset | b | Dyadelta Recall@10 | Best baseline Recall@10 | Dyadelta bits/dim | Baseline bits/dim* | Dyadelta p50 µs | Fastest baseline p50 µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| yahoo | 2 | 80.80% | 80.85% | 2.02102 | 2.16690 | 126.44 | 219.63 |
| yahoo | 4 | 94.07% | 94.30% | 4.02103 | 4.16690 | 116.14 | 236.49 |
| imagenet | 2 | 76.93% | 67.66% | 2.01573 | 2.12513 | 251.88 | 307.77 |
| imagenet | 4 | 89.13% | 89.35% | 4.01573 | 4.12513 | 165.88 | 328.52 |
| arxiv | 2 | 86.99% | 76.93% | 2.01051 | 2.08345 | 242.69 | 462.34 |
| arxiv | 4 | 95.70% | 92.80% | 4.01051 | 4.08345 | 241.90 | 517.96 |

\* Minimum actual serialized bits/dimension among those baselines. All model bytes are included by the harness. Latency is candidate scoring for 100 preselected candidates, not end-to-end ANN retrieval.

- 3 datasets, 3,303,115 base vectors, 1,000 evaluation queries per dataset/configuration.
- Higher observed Recall@10 than the best variant of each baseline family in 15/18 family comparisons; all six settings use fewer serialized bits and have lower median scoring latency than the fastest tested baseline.
- Best observed two-bit gain over the nearest baseline: +10.06 percentage points on ArXiv.
- These are single-seed measurements, not statistically established superiority, not an official leaderboard result. ImageNet reconstruction error and several tail-latency comparisons are unfavorable.

## Reproduce

Requirements: Linux, Git, Python 3, Rust/Cargo, a C/C++ toolchain, pkg-config, HDF5 development libraries and internet access. On Ubuntu: `sudo apt-get install build-essential git curl pkg-config libhdf5-dev cmake clang`.

```sh
python3 scripts/verify_results.py
python3 scripts/prepare_vqb.py --checkout .work/vq-bench
cd .work/vq-bench
cargo test --release --locked riq_tangent
cargo build --release --locked
./target/release/vqb show quantizers
cd ../..
python3 scripts/run_benchmark.py yahoo --data-file /path/to/formatted.hdf5 \
  --formatted-sha256 YOUR_FORMATTED_SHA256 --source-sha256 YOUR_SOURCE_SHA256
```

The runner requires an already formatted HDF5 and independently obtained hashes (replace the placeholders). Install h5py and NumPy for dataset validation; install Rust 1.100.1 via rustup for the default runner. It validates all normalized rows and candidate IDs, uses full datasets, one thread, streamed storage, and fresh encoding. Run ImageNet and ArXiv separately. For Kaggle use the [original notebook](benchmarks/notebooks/RIQ-VQBench-Frontier-v5-TOP3.ipynb). The notebook's final archive stage can require substantial disk space. Save JSON and raw captures separately before archiving.

## Standalone API (experimental, not benchmarked)

```sh
cargo test --locked
cargo run --locked --example quickstart
```

See [the standalone API and format](docs/STANDALONE.md) and [release gates](docs/RELEASE_GATES.md). The root crate does not compile the historical adapters; the separate pinned VQ-Bench integration does. Native validation and fresh benchmark runs are pending.

## Documentation

- [Mathematical formulation and code format](docs/METHOD.md)
- [Experimental protocol and limitations](docs/EVALUATION.md)
- [Reproduction and evidence status](docs/REPRODUCIBILITY.md)
- [All 54 measurements](benchmarks/summary.csv)
- [Upstream integration](docs/INTEGRATION.md)
- [Performance evaluation](docs/PERFORMANCE.md)
- [Statistical protocol](docs/STATISTICS.md)
- [Executed audit and open release gates](docs/AUDIT_2026-12-08.md)
- [Third-party rights and release restrictions](docs/THIRD_PARTY.md)

## Citation and license

See [CITATION.cff](CITATION.cff) for software citation; cite the exact commit used. No DOI or peer-reviewed paper is claimed at this stage. Apache-2.0; see [LICENSE](LICENSE), [NOTICE](NOTICE), and the upstream MIT license in [LICENSES](LICENSES/VQ-Bench-MIT.txt).
