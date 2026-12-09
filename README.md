<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/dyadelta-hero.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/dyadelta-hero-light.svg">
    <img src="docs/assets/dyadelta-hero-light.svg" alt="Dyadelta — relational tangent-space vector quantization, bronze and graphite material study" width="1080">
  </picture>
</p>

<p align="center"><strong>Low-bit vector compression with learned anchors and direct packed similarity scoring.</strong></p>
<p align="center">
  <a href="docs/RELEASE_DRAFT.md">Research candidate</a> ·
  <a href="Cargo.toml">Rust</a> ·
  <a href="LICENSE">Apache-2.0</a> ·
  <a href="benchmarks/candidate-2026-12-08/">16 archived runs</a>
</p>
<p align="center">
  <a href="#benchmark-results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="#how-it-works">Method</a> · <a href="#reproduce-the-benchmark">Reproduce</a> · <a href="#citation">Cite</a> · <a href="https://alfarero-point-atlas.karinafet1995.chatgpt.site/projects/dyadelta/">Research exhibit</a>
</p>

Dyadelta is an anchor-based lossy vector quantizer for embedding storage and similarity estimation. It encodes vectors in a learned tangent space and scores packed codes directly, without reconstructing the full vector. It is a quantizer, not a complete ANN index.

| Nominal precision | Evaluated base vectors | Evidence |
|:---:|:---:|:---:|
| **2 / 4 bits** | **6,098,929** | **8 datasets · 16 runs** |
| 8–16× nominal FP32 reduction, before overhead | Full VIBE bases | Archived configs, aggregates and hashes |

> **Research candidate · December 2026.** The pinned VQ-Bench adapter passed 287 tests (one ignored) in supplied Kaggle logs. GitHub's latest Research integrity and Standalone contracts runs failed; see [Actions](https://github.com/alfareroelfarero/dyadelta/actions). The standalone Rust crate is experimental. No upstream acceptance, peer-reviewed paper, DOI or stable package release is claimed.

## Benchmark results

### Candidate evaluation · eight datasets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/recall-candidate.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/recall-candidate-light.svg">
    <img src="docs/assets/recall-candidate-light.svg" alt="Recall at 10 across eight VIBE datasets, 2-bit and 4-bit." width="1080">
  </picture>
</p>

| Dataset | Base vectors | Dim | Recall@10 · 2b | Recall@10 · 4b | Actual bits/dim · 2b / 4b |
|---|---:|---:|---:|---:|---:|
| ArXiv | 1,344,643 | 768 | 86.99% | 95.70% | 2.01051 / 4.01051 |
| CCNews | 495,328 | 768 | 87.64% | 96.06% | 2.01068 / 4.01068 |
| Landmark | 760,757 | 768 | 87.26% | 96.03% | 2.01059 / 4.01059 |
| ImageNet | 1,281,167 | 512 | 76.93% | 89.13% | 2.01573 / 4.01573 |
| Yahoo | 677,305 | 384 | 80.80% | 94.07% | 2.02102 / 4.02103 |
| COCO | 282,360 | 768 | 39.03% | 76.06% | 2.01087 / 4.01087 |
| LAION | 1,000,448 | 512 | 52.46% | 80.85% | 2.01575 / 4.01575 |
| Llama | 256,921 | 128 | 22.04% | 59.56% | 2.31301 / 4.31302 |
| **Macro-average** | **6,098,929** | — | **66.64%** | **85.93%** | — |

**Protocol:** full VIBE bases, 1,000 evaluation queries per dataset, 100 candidates per query, 25,000 fit rows, 10,000 reconstruction rows, one CPU thread, seed 1. No refinement or debias; Llama uses non-unit mode. The reported rate includes shared model bytes amortized over the base. Recall measures reranking of the supplied candidate set, not global ANN retrieval.

HotpotQA and MS MARCO were skipped by the disk guard; no results are claimed for them.

[Full report](benchmarks/candidate-2026-12-08/README.md) · [Measurements CSV](benchmarks/candidate-2026-12-08/summary.csv) · [Aggregate JSONs](benchmarks/candidate-2026-12-08/results/) · [Configurations](benchmarks/candidate-2026-12-08/configs/) · [Provenance](benchmarks/candidate-2026-12-08/provenance.json)

### Historical comparison · same protocol

A separate run compares the fixed historical Next adapter with EDEN, E-RaBitQ and TurboQuant at the same nominal rate, on the same three datasets and evaluation protocol. The highest baseline recall and fastest baseline median latency are separate extrema; the minimum baseline rate may belong to another method.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/comparison-matched.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/comparison-matched-light.svg">
    <img src="docs/assets/comparison-matched-light.svg" alt="Recall of Dyadelta and three baseline families on six matched settings." width="1080">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tradeoffs-matched.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/tradeoffs-matched-light.svg">
    <img src="docs/assets/tradeoffs-matched-light.svg" alt="Matched storage reduction and median scoring factor versus strongest baseline extrema." width="1080">
  </picture>
</p>

| Dataset | b | Dyadelta R@10 | Best baseline R@10 | Dyadelta bits/dim | Min baseline bits/dim | Dyadelta p50 µs | Fastest baseline p50 µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Yahoo | 2 | 80.80% | 80.85% | 2.02102 | 2.16690 | 126.44 | 219.63 |
| Yahoo | 4 | 94.07% | 94.30% | 4.02103 | 4.16690 | 116.14 | 236.49 |
| ImageNet | 2 | **76.93%** | 67.66% | 2.01573 | 2.12513 | 251.88 | 307.77 |
| ImageNet | 4 | 89.13% | 89.35% | 4.01573 | 4.12513 | 165.88 | 328.52 |
| ArXiv | 2 | **86.99%** | 76.93% | 2.01051 | 2.08345 | 242.69 | 462.34 |
| ArXiv | 4 | **95.70%** | 92.80% | 4.01051 | 4.08345 | 241.90 | 517.96 |

In this single-seed historical experiment:

- **15/18** higher observed Recall@10 values against the best variant of each of the three tested baseline families.
- **6/6** lower actual serialized bits/dim and lower median candidate-scoring latency than the corresponding best baseline extrema.
- **+10.06 percentage points** over the best tested baseline on two-bit ArXiv.

Latency covers scoring 100 candidates, not an end-to-end search. ImageNet reconstruction error and some tail latencies are unfavorable. These are descriptive results, not statistically established superiority.

[All 54 historical records](benchmarks/summary.csv) · [Evaluation protocol](docs/EVALUATION.md) · [Performance details](docs/PERFORMANCE.md)

### Published baseline context · different protocol

The exploratory comparison against Pinecone's August 2026 aggregate places Dyadelta third by mean Recall@10 among 13 nominal 2/4-bit methods over the eight completed datasets (76.29% versus 80.36% for OPQ and 80.32% for OPQ-par). Dyadelta's reported serialized rate is 1.79–7.50% lower than E-RaBitQ at the corresponding nominal rates.

**Not a leaderboard result.** The published baselines used 1,000 candidates per query; Dyadelta used 100. Reconstruction sample count, hardware and potentially dataset revisions also differ. Accuracy rankings are exploratory; latency is not compared across these environments.

[Comparison table](benchmarks/candidate-2026-12-08/comparison-summary.csv) · [All comparisons](benchmarks/candidate-2026-12-08/comparison.csv) · [Storage accounting](benchmarks/candidate-2026-12-08/storage-comparison.csv)

## Quick start

### Experiment with the standalone Rust API

Clone the repository. The root crate declares no external dependencies and requires Rust 1.85+.

```bash
git clone https://github.com/alfareroelfarero/dyadelta.git
cd dyadelta
cargo test --locked
cargo run --locked --example quickstart
```

The example fits a model on eight unit basis vectors, encodes one vector and scores its code:

```rust
use dyadelta::{Config, Model};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rows: Vec<Vec<f32>> = (0..8)
        .map(|i| (0..8).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    let refs: Vec<_> = rows.iter().map(Vec::as_slice).collect();

    let model = Model::fit(Config::new(8, 2)?, &refs, 1)?;
    let model = Model::from_bytes(&model.to_bytes())?;
    let code = model.encode(&rows[0])?;
    let score = model.prepare_query(&rows[0])?.score(&code)?;

    println!("{} bytes, score {}", code.len(), score);
    Ok(())
}
```

See the checked-in [example](examples/quickstart.rs) and [API and format notes](docs/STANDALONE.md). This standalone interface is unit-mode only and has not inherited the adapter's measurements. Native standalone validation and CI remain open; the package is not published to crates.io.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/codec-overview.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/codec-overview-light.svg">
    <img src="docs/assets/codec-overview-light.svg" alt="Conceptual codec stages and exact per-vector storage." width="1080">
  </picture>
</p>

For a chosen unit anchor $c$, a Householder transform $H$ maps $c$ to the first coordinate direction. Let $w$ be the quantized tangent direction, $\theta$ the stored angle, and $n$ the stored norm (1 for unit mode). The decoded vector is

$$
\widehat{x}=n\left[\cos(\theta)c+\sin(\theta)H(0,w/\|w\|)\right].
$$

For a query $q$, the corresponding score can be computed without materializing $\widehat{x}$:

$$
s(q)=n\left[\cos(\theta)\langle q,c\rangle+
\sin(\theta)\frac{\langle\operatorname{tail}(Hq),w\rangle}{\|w\|}\right].
$$

The formula is an algebraic identity for the reconstruction in exact arithmetic, not a proof of global rate-distortion optimality or unbiasedness of the estimator.

### Code size

| Unit-vector dimension | FP32 | 2-bit code | 4-bit code |
|---:|---:|---:|---:|
| 384 | 1,536 B | 97 B | 193 B |
| 512 | 2,048 B | 129 B | 257 B |
| 768 | 3,072 B | 193 B | 385 B |
| 1,024 | 4,096 B | 257 B | 513 B |

Per-vector bytes only; add the shared model, runtime structures and any index metadata separately. Non-unit codes add 4 B. See [derivation, format and complexity](docs/METHOD.md).

## Reproduce the benchmark

### Verify archived results

```bash
python3 scripts/verify_results.py
python3 scripts/verify_candidate_results.py
```

### Run the measured candidate adapter

On Linux, install Git, Python 3, Rust/Cargo, C/C++ toolchain, pkg-config and HDF5 development libraries. Example for Ubuntu:

```bash
sudo apt-get install build-essential git curl pkg-config libhdf5-dev cmake clang
rustup toolchain install 1.100.1 --profile minimal
```

From the Dyadelta repository root:

```bash
ROOT="$PWD"
git clone https://github.com/alfareroelfarero/vq-bench.git .work/candidate-vqb
cd .work/candidate-vqb
git checkout --detach 85f61364a831bece471d109212aa1114ac298007
cargo +1.100.1 test --release --locked dyadelta
cargo +1.100.1 build --release --locked
./target/release/vqb show quantizers
./target/release/vqb data get yahoo
CONFIG="$ROOT/benchmarks/candidate-2026-12-08/configs/yahoo-dyadelta-b2-seed1.json"
./target/release/vqb run "$CONFIG" --dry-run
./target/release/vqb run "$CONFIG" --fresh --stream
```

Use the [recorded dataset hashes](benchmarks/candidate-2026-12-08/provenance.json) to check source and formatted data before measuring; the dataset URL is mutable. For other configurations substitute the corresponding archived JSON. Allow at least 100 GiB free disk for the largest datasets. Preserve the aggregate JSON, raw capture, log, config and environment for every run. The commands document the reproduction path; they have not been re-executed as part of this README revision.

For the original same-protocol comparison, use [historical reproduction instructions](docs/REPRODUCIBILITY.md) and the [original notebook](benchmarks/notebooks/RIQ-VQBench-Frontier-v5-TOP3.ipynb).

## Repository guide

| Path | Purpose |
|---|---|
| [`src/lib.rs`](src/lib.rs) | Experimental standalone unit-vector codec |
| [`examples/`](examples/) | API examples and synthetic measurement |
| [`src/quantizers/`](src/quantizers/) | Historical exact benchmark adapters |
| [`benchmarks/candidate-2026-12-08/`](benchmarks/candidate-2026-12-08/) | Candidate measurements, source, configs and provenance |
| [`benchmarks/results/`](benchmarks/results/) | Original matched-protocol experiment |
| [`scripts/`](scripts/) | Integrity, preparation and analysis tools |
| [`docs/`](docs/) | Method, evaluation, integration and release gates |

## Research status and limitations

- [x] Exact benchmark adapter and 16 candidate aggregate reports archived.
- [x] 287 full-suite tests passed (one ignored) and six filtered Dyadelta tests passed in supplied Kaggle logs.
- [x] Three historical datasets reproduced to the reported Recall@10 precision.
- [ ] Complete HotpotQA and MS MARCO.
- [ ] Recover current per-query raw captures and reconcile candidate counts with published baselines.
- [ ] Run multi-seed paired comparisons, complete native tests and standalone CI.
- [ ] Clear copyright, dependency and private-history publication gates; prepare the preprint and upstream contribution.

The current candidate bundle does not contain the original raw captures. COCO, Llama and LAION reveal important limitations relative to product-quantization methods; the Llama low-temperature exp-SOS metric is null in the original reports. The full pinned adapter suite passed in supplied Kaggle logs; the latest GitHub CI runs failed and standalone validation remains open. There is no claim of production readiness, hardware-wide speedup, or universal algorithmic leadership.

[Release gates](docs/RELEASE_GATES.md) · [Statistics](docs/STATISTICS.md) · [Security](SECURITY.md) · [Rights and third-party code](docs/THIRD_PARTY.md) · [Changelog](CHANGELOG.md)

## Citation

If you use Dyadelta, cite the software and the exact Git revision. A preprint and DOI are planned, not yet assigned.

```bibtex
@misc{labadin2026dyadelta,
  author       = {Labadin, Igor},
  title        = {Dyadelta: Relational Tangent-Space Vector Quantization},
  year         = {2026},
  howpublished = {Research software},
  url          = {https://github.com/alfareroelfarero/dyadelta},
  note         = {Research candidate, version 0.1.0-rc.3}
}
```

[CITATION.cff](CITATION.cff) · [Contributing](CONTRIBUTING.md) · [License](LICENSE) · [NOTICE](NOTICE)

Dyadelta carries the Apache-2.0 license text and original attribution; public redistribution clearance is a release gate. The VQ-Bench MIT license is preserved in [LICENSES](LICENSES/VQ-Bench-MIT.txt). Thanks to the VQ-Bench and VIBE maintainers for the evaluation infrastructure; their inclusion here does not imply endorsement.

