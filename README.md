<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/dyadelta-banner-dark.webp">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/dyadelta-banner-light.webp">
    <img src="docs/assets/dyadelta-banner-light.webp" alt="Dyadelta — relational tangent-space vector quantization. Learned anchors, direct packed similarity scoring." width="880">
  </picture>
</p>

<h1 align="center">Dyadelta</h1>

<p align="center">
  <a href="https://github.com/alfareroelfarero/dyadelta/actions/workflows/ci.yml"><img src="https://github.com/alfareroelfarero/dyadelta/actions/workflows/ci.yml/badge.svg?branch=main" alt="Research integrity"></a>
  <a href="https://github.com/alfareroelfarero/dyadelta/actions/workflows/standalone.yml"><img src="https://github.com/alfareroelfarero/dyadelta/actions/workflows/standalone.yml/badge.svg?branch=main" alt="Standalone contracts"></a>
  <a href="LICENSE">PolyForm Noncommercial 1.0.0</a> · <a href="Cargo.toml">Rust 1.85+</a> · <a href="#research-status">Research candidate</a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="#benchmark-results">Benchmarks</a> · <a href="#how-it-works">Method</a> · <a href="#reproduce">Reproduce</a> · <a href="#citation">Citation</a> · <a href="https://alfarero-point-atlas.karinafet1995.chatgpt.site/projects/dyadelta/">Research exhibit</a>
</p>

Dyadelta is an experimental **low-bit vector quantizer** for embedding storage and similarity estimation. It learns spherical anchors, represents directions in tangent space, and scores packed codes directly — without reconstructing the full vector. It is a quantizer, not a complete ANN index.

**2 / 4 nominal bits** · **6,098,929 base vectors** · **8 datasets** · **16 archived runs**

## Why Dyadelta?

- **Compact representation.** A 768-dimensional unit vector takes 193 B at 2 bits or 385 B at 4 bits, before shared model and index overhead.
- **Direct similarity.** Prepared queries score packed indices without materializing the decoded vector.
- **Reproducible research.** Pinned adapter revisions, configurations, aggregate results and integrity checks accompany the reported measurements.

## Quick start

The experimental standalone Rust crate is dependency-free and supports unit base vectors. It is not published to crates.io. Clone and run the complete local example — no benchmark dataset is required.

```bash
git clone https://github.com/alfareroelfarero/dyadelta.git
cd dyadelta
cargo run --locked --example quickstart
```

The example fits an 8-dimensional model, serializes and reloads it, encodes a unit vector and scores its packed representation.

<details>
<summary>Complete Rust example</summary>

```rust
use dyadelta::{Config, Model};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rows: Vec<Vec<f32>> = (0..8)
        .map(|i| (0..8).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    let training: Vec<_> = rows.iter().map(Vec::as_slice).collect();

    let model = Model::fit(Config::new(8, 2)?, &training, 1)?;
    let model = Model::from_bytes(&model.to_bytes())?;
    let code = model.encode(&rows[0])?;
    let score = model.prepare_query(&rows[0])?.score(&code)?;

    println!("{} bytes, score {}", code.len(), score);
    Ok(())
}
```

</details>

[Example source](examples/quickstart.rs) · [API and input contract](docs/STANDALONE.md) · [Integration guide](docs/INTEGRATION.md)

## Benchmark results

> [!NOTE]
> The figures below describe the pinned VQ-Bench adapters, not the standalone crate. Recall measures reranking of supplied candidates; scoring latency is not end-to-end ANN search latency.

### Candidate evaluation

**66.64%** mean Recall@10 at 2 bits · **85.93%** at 4 bits.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/recall-candidate.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/recall-candidate-light.svg">
  <img src="docs/assets/recall-candidate-light.svg" alt="Figure 1. Recall at 10 across all eight candidate datasets at 2 and 4 bits, with unweighted macro means of 66.64% and 85.93%." width="880">
</picture>

Full VIBE bases; 1,000 evaluation queries per dataset; 100 candidates per query; one seed. Llama uses non-unit mode. HotpotQA and MS MARCO were skipped by the disk guard.

[Exact values and protocol](docs/BENCHMARK_DETAILS.md#candidate-evaluation) · [CSV](benchmarks/candidate-2026-12-08/summary.csv) · [Archived runs](benchmarks/candidate-2026-12-08/)

### Historical matched comparison

In a separate single-seed experiment, the fixed Dyadelta Next adapter is compared with EDEN, E-RaBitQ and TurboQuant at the same nominal precision on three datasets.

- **15/18** higher observed recall comparisons against the best variant of each baseline family.
- **6/6** lower serialized rate and median candidate-scoring latency than the respective strongest baseline extrema.
- **+10.06 pp** largest recall gain over the best tested baseline (ArXiv, 2-bit).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/comparison-matched.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/comparison-matched-light.svg">
  <img src="docs/assets/comparison-matched-light.svg" alt="Figure 2. Historical recall comparison with EDEN, E-RaBitQ and TurboQuant at six matched dataset and bit-depth settings." width="880">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tradeoffs-matched.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/tradeoffs-matched-light.svg">
  <img src="docs/assets/tradeoffs-matched-light.svg" alt="Figure 3. Serialized storage savings and median scoring factors compared with the best respective baseline extrema." width="880">
</picture>

The baseline extrema may be different variants for each metric. The 15/18 count is not 15 independent runs. Three settings show small recall losses against the strongest tested baseline; ImageNet reconstruction error and some tail latencies are also unfavorable. No statistical or universal superiority is claimed.

[Exact comparison and limitations](docs/BENCHMARK_DETAILS.md#historical-matched-comparison) · [54 historical records](benchmarks/summary.csv)

<details>
<summary>Why the published baseline comparison is not a leaderboard</summary>

Published VQ-Bench baseline results used 1,000 candidates per query; the candidate evaluation used 100. Hardware and other protocol details also differ. The broader comparison is exploratory, and direct comparison with current optimized RaBitQ-Library remains an open validation task.

[Published baseline context](docs/BENCHMARK_DETAILS.md#published-baseline-context)

</details>

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/codec-overview.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/codec-overview-light.svg">
  <img src="docs/assets/codec-overview-light.svg" alt="Figure 4. Four conceptual stages: fit anchors, transform tangent-space directions, pack codes and score with a prepared query. Exact per-vector payloads for 768-dimensional unit vectors." width="880">
</picture>

A learned unit anchor defines a tangent-space coordinate system. The encoded direction and angular indices allow a prepared query to evaluate the corresponding inner product directly.

The payload comparison in the figure excludes the shared model and index structures; the measured adapter's non-unit mode adds 4 B per vector.

[Mathematical derivation](docs/METHOD.md) · [Scoring identity and storage accounting](docs/BENCHMARK_DETAILS.md#mathematics-and-code-size)

## Reproduce

From the repository root, verify the archived evidence:

```bash
python3 scripts/verify_results.py
python3 scripts/verify_candidate_results.py
```

For fresh measurements, use the [pinned candidate reproduction procedure](docs/BENCHMARK_DETAILS.md#reproduce-the-benchmark) or [historical reproduction guide](docs/REPRODUCIBILITY.md). Both preserve the original evaluation scope.

## Research status

**Verified:** Research integrity and Standalone contracts passed on [revision `31b157a`](https://github.com/alfareroelfarero/dyadelta/commit/31b157aa01c304932427f6738e86fa6d55f55609). The standalone workflow covers Linux, Windows and macOS with Rust 1.85; the supplied Kaggle adapter logs report 287 passed tests and one ignored.

**Open:** recover raw per-query captures; finish two datasets; align candidate counts; run multi-seed paired comparisons with current optimized baselines; clear publication and redistribution gates.

Research candidate `0.1.0-rc.3` is not a stable package. No upstream acceptance, peer-reviewed paper, DOI or production-readiness claim is made.

[Full limitations](docs/BENCHMARK_DETAILS.md#research-status-and-limitations) · [Release gates](docs/RELEASE_GATES.md) · [Actions](https://github.com/alfareroelfarero/dyadelta/actions)

## Documentation

- [Method and format](docs/METHOD.md) — mathematics, code layout and scoring.
- [Benchmark reference](docs/BENCHMARK_DETAILS.md) — exact results, tables, protocols and reproducibility.
- [Standalone API](docs/STANDALONE.md) — supported inputs, model format and examples.
- [Evaluation](docs/EVALUATION.md) · [Performance](docs/PERFORMANCE.md) · [Statistics](docs/STATISTICS.md) — measurement methodology.
- [Repository guide](docs/BENCHMARK_DETAILS.md#repository-guide) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md) — project maintenance.
- [Visual system](docs/VISUAL_SYSTEM.md) · [Documentation audit](docs/README_AUDIT_2026-12-09.md) — design and competitive review.

## Citation

Igor Labadin. *Dyadelta: Relational Tangent-Space Vector Quantization* (2026). Research software, version 0.1.0-rc.3. Cite the exact Git revision used.

[CITATION.cff](CITATION.cff) · [BibTeX](docs/BENCHMARK_DETAILS.md#citation) · [PolyForm Noncommercial 1.0.0](LICENSE) · [NOTICE](NOTICE) · [Third-party rights](docs/THIRD_PARTY.md)

Public redistribution clearance remains a release gate. The VQ-Bench MIT license is preserved in [LICENSES](LICENSES/VQ-Bench-MIT.txt). Thanks to the VQ-Bench and VIBE maintainers; their inclusion does not imply endorsement.

## Licensing and commercial use

Dyadelta-owned code is source-available under [PolyForm Noncommercial 1.0.0](LICENSE). Commercial uses outside the permissions of that license require a separate agreement with the rights holder. See [commercial licensing](COMMERCIAL.md). Previously granted Apache-2.0 rights remain unaffected; third-party licenses and notices remain in force.
