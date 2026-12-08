# Performance evaluation

The new standalone codec precomputes reflectors and trig tables, performs packed scoring and exposes a prepared-query API. Fit can stop early when assignments repeat. Those engineering choices have not yet been benchmarked, and the historical adapter results do not transfer.

```sh
cargo run --release --locked --example measure -- 384 2
cargo run --release --locked --example measure -- 768 4
```

Synthetic measurement includes query preparation and scoring of 100 resident codes, with 100 warmup iterations followed by 1000 measurements. It is not VQ-Bench, includes neither disk reads nor ANN search and is not comparable to the reported competitor table. Record compiler, target, flags, CPU governor, thread count, run order and repeated measurements. Compare immutable and candidate implementations on identical input vectors and code widths. Profile allocations, encoding, query preparation, scoring, fit and reconstruction separately. Measure p50/p90/p99; report variations between repetitions. No speed claim from synthetic timing alone.

Fit ablation: compare 24 fixed iterations vs convergence exit, verify identical assignments/objective on fixed seeds, then record iteration counts, recall and fit time. Also evaluate stable Householder behavior near poles. If any scores change, treat as a new variant and benchmark it separately.
