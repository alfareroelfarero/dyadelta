<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/dyadelta-hero.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/dyadelta-hero-light.svg">
  <img src="docs/assets/dyadelta-hero-light.svg" alt="Dyadelta — relational tangent-space vector quantization. Rust research codec, 2 and 4 nominal bits." width="880">
</picture>

[Quick start](#quick-start) · [Results](#benchmark-results) · [Method](#how-it-works) · [Reproduce](#reproduce) · [Citation](#citation) · [Research exhibit](https://alfarero-point-atlas.karinafet1995.chatgpt.site/projects/dyadelta/)

# Dyadelta

An experimental vector quantizer for compact embedding storage and direct similarity scoring. Dyadelta learns four spherical anchors, encodes directions in tangent space, and evaluates packed codes without reconstructing the full vector. It is a quantizer, not a complete ANN index.

**2 / 4 nominal bits** · **6,098,929 base vectors** · **8 datasets** · **16 archived runs**

> [!NOTE]
> Research candidate `0.1.0-rc.3`. The pinned VQ-Bench adapter passed 287 tests (one ignored) in supplied Kaggle logs. The standalone Rust crate is experimental, not published to crates.io. See [validation status](#research-status) and [GitHub Actions](https://github.com/alfareroelfarero/dyadelta/actions).

## Quick start

Requires Rust 1.85+; the standalone crate has no external dependencies.

```bash
git clone https://github.com/alfareroelfarero/dyadelta.git
cd dyadelta
cargo run --locked --example quickstart
```

The core API is fit → encode → prepare query → score. Given compatible unit training vectors and a query:

```rust
use dyadelta::{Config, Model};

let model = Model::fit(Config::new(8, 2)?, &training, 1)?;
let code = model.encode(vector)?;
let query = model.prepare_query(vector)?;
let score = query.score(&code)?;
```

This is an API excerpt, not a complete program; `training` is a slice of unit-vector slices, and `vector` is an 8-dimensional unit-vector slice. See the [runnable example](examples/quickstart.rs), [standalone API](docs/STANDALONE.md) and [format contract](docs/METHOD.md). The benchmark adapter's measurements do not apply automatically to the standalone crate.

## Benchmark results

### Candidate evaluation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/recall-candidate.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/recall-candidate-light.svg">
  <img src="docs/assets/recall-candidate-light.svg" alt="Eight datasets, 2- and 4-bit recall; macro means 66.64% and 85.93%." width="880">
</picture>

Across eight full VIBE bases, mean Recall@10 is **66.64% at 2 bits** and **85.93% at 4 bits**. Results are for reranking 100 supplied candidates per query, not global ANN recall. HotpotQA and MS MARCO were skipped by the disk guard.

[Exact numbers and protocol](docs/BENCHMARK_DETAILS.md#candidate-evaluation) · [CSV](benchmarks/candidate-2026-12-08/summary.csv) · [Archived results](benchmarks/candidate-2026-12-08/)

### Historical matched comparison

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/comparison-matched.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/comparison-matched-light.svg">
  <img src="docs/assets/comparison-matched-light.svg" alt="Recall of Dyadelta and three baseline families on six matched settings; values and losses preserved." width="880">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tradeoffs-matched.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/tradeoffs-matched-light.svg">
  <img src="docs/assets/tradeoffs-matched-light.svg" alt="Storage savings and median scoring factor relative to the strongest tested baseline extrema." width="880">
</picture>

In this single-seed comparison with EDEN, E-RaBitQ and TurboQuant, Dyadelta has higher observed recall in **15/18** family-level comparisons and lower serialized rate and median scoring latency in **6/6** settings against the corresponding best baseline extrema. The largest recall gain over the best baseline is **+10.06 percentage points** (ArXiv, 2-bit).

There are also small recall losses, unfavorable reconstruction error on ImageNet, and unfavorable tail latencies. These are descriptive observations, not statistically established superiority. Scoring latency is for 100 candidates, not end-to-end search.

[Exact comparison and limitations](docs/BENCHMARK_DETAILS.md#historical-matched-comparison) · [54 historical records](benchmarks/summary.csv)

> [!IMPORTANT]
> Published VQ-Bench baseline results used 1,000 candidates/query, whereas the candidate evaluation used 100. That wider comparison is exploratory, not a controlled leaderboard. [Protocol differences](docs/BENCHMARK_DETAILS.md#published-baseline-context)

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/codec-overview.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/codec-overview-light.svg">
  <img src="docs/assets/codec-overview-light.svg" alt="Four-stage conceptual encoding pipeline and exact 768-dimensional unit-vector payloads." width="880">
</picture>

A learned unit anchor defines a tangent-space coordinate system. The encoder stores a compact direction index and angular index; a prepared query evaluates the corresponding inner product directly.

For a 768-dimensional unit vector, the per-vector payload is **193 B** at 2 bits or **385 B** at 4 bits, versus 3,072 B for FP32. Shared model and index overhead are additional; non-unit mode adds 4 B.

[Mathematical derivation](docs/METHOD.md) · [Exact storage and scoring identity](docs/BENCHMARK_DETAILS.md#mathematics-and-code-size) · [Integration](docs/INTEGRATION.md)

## Reproduce

Verify the archived benchmark evidence from the repository root:

```bash
python3 scripts/verify_results.py
python3 scripts/verify_candidate_results.py
```

To rerun the measured adapter, use the [pinned candidate reproduction procedure](docs/BENCHMARK_DETAILS.md#reproduce-the-benchmark) or the [historical reproduction guide](docs/REPRODUCIBILITY.md). These document dataset hashes, configuration, tooling and the original evaluation scope.

## Research status

**Archived evidence:** 16 aggregate reports; 287 adapter tests passed (one ignored) in supplied Kaggle logs; historical recall reproduced on three datasets to the reported precision.

**Open validation:** standalone native tests and CI, missing per-query raw captures, two remaining datasets, matched candidate counts, multi-seed paired comparisons, and publication clearance. No production readiness, peer review, DOI or upstream acceptance is claimed.

[Full limitations and release gates](docs/BENCHMARK_DETAILS.md#research-status-and-limitations) · [Statistics](docs/STATISTICS.md) · [Release gates](docs/RELEASE_GATES.md) · [Actions](https://github.com/alfareroelfarero/dyadelta/actions)

## Documentation

[Method](docs/METHOD.md) · [Evaluation](docs/EVALUATION.md) · [Performance](docs/PERFORMANCE.md) · [Standalone API](docs/STANDALONE.md) · [Repository guide](docs/BENCHMARK_DETAILS.md#repository-guide)

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md) · [Visual system](docs/VISUAL_SYSTEM.md)

## Citation

Igor Labadin. *Dyadelta: Relational Tangent-Space Vector Quantization* (2026). Research software, version 0.1.0-rc.3. Cite the exact Git revision used.

[CITATION.cff](CITATION.cff) · [BibTeX](docs/BENCHMARK_DETAILS.md#citation) · [Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [Third-party rights](docs/THIRD_PARTY.md)

Public redistribution clearance remains a release gate. The VQ-Bench MIT license is preserved in [LICENSES](LICENSES/VQ-Bench-MIT.txt). Thanks to the VQ-Bench and VIBE maintainers; their inclusion does not imply endorsement.
