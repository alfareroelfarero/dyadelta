# Statistical protocol (prospective)

The December TOP3 aggregate JSONs do not contain per-query observations. They cannot establish uncertainty or statistical significance. Obtain the corresponding VQBR v6 raw captures and the run provenance before inference. Do not mix the earlier Yahoo-only resident run with the three streamed TOP3 runs.

Primary configuration is fixed: RIQ Tangent Next, debias=false, sweeps=0, unit=true. Primary endpoint Recall@10, separately at nominal b=2 and b=4. Compare with each fixed baseline implementation rather than selecting on the same held-out queries. Report actual serialized rate, all recall results, score bias, reconstruction, fit, encode and p50/p90/p99. Analyze at the query level (paired overlap), not 100 individual candidates as independent trials. Use the same candidate pools for each method and seed. Report paired bootstrap percentile 95% CIs with 10,000 resamples and seed 20261208; if claiming significance across multiple comparisons prespecify familywise adjustment (e.g. Holm). Repeat on seeds 7 and 42 and independent hardware-controlled timing runs. This is a proposed protocol, not a completed preregistration.

```sh
python3 scripts/paired_stats.py capture.raw 'RIQ Tangent Next (b=2, debias=false, sweeps=0, unit=true)' 'E-RaBitQ (b=2)' --aggregate result.json
```

The standard-library VQBR reader checks lengths and score finiteness, skips reconstruction vectors and computes paired query intervals with deterministic ascending-position tie handling. Upstream uses seeded ChaCha tie breaking. Only if no top-k boundary ties exist and aggregate recall agrees is the interval directly attributable to the upstream ranking rule. Even then it is conditional on a fixed dataset and seed, not a confidence interval over unseen datasets. Where ties occur use the exact upstream RNG implementation before publication. Timing data in JSON are aggregates, so do not bootstrap per-query latency from them.

## Parser pilot (separate earlier experiment)

On the earlier Yahoo-only resident capture (190093742 bytes, 11 methods), the parser recovered 1000 queries and reproduced the reported Recall@10 values 0.808 and 0.8026 for reference RIQ Tangent b=2 vs E-RaBitQ b=2. The exploratory paired difference was +0.54 percentage points, 95% interval [-0.20, +1.27] percentage points, with 2 boundary-tie queries. The interval is not exact upstream tie handling and includes zero. This is not a result of the later TOP3 run.
