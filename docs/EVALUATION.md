# Evaluation

## Scope

VQ-Bench pinned at `10250332708c4b09fad60feb7301486ea4c3d786`, VIBE normalized Yahoo (MiniLM, 384D, 677305 rows), ImageNet (CLIP, 512D, 1281167 rows), ArXiv (Nomic, 768D, 1344643 rows). One seed (1), 25000 fit rows, 10000 reconstruction samples, 1000 queries, 100 candidates each, one encoding thread, stream mode specified by notebook. 18 configurations per dataset. Baselines are the implementations in the pinned harness, not a claim about the fastest standalone vendor libraries. Original 1-bit RaBitQ is an additional reference, not a matched-bit competitor.

The comparison uses nominal b=2 and b=4, and separately reports actual bits/dimension including the shared serialized model. Equal nominal bit depth is not an exact equal-byte comparison. VQ-Bench ranks preselected candidates; Recall@100 is tautological here. No full ANN index, insert/update, GPU, KV-cache or LLM task is evaluated.

## Primary method

For reporting, fix Next, debias=false, sweeps=0, unit=true for all three datasets and both bit depths. This choice is retrospective based on this study; validate on independent runs. Best-of-sweep results are exploratory and must not be mixed with fixed-configuration speed results.

| Dataset | b | Dyadelta Recall@10 | Best baseline Recall@10 | Dyadelta bits/dim | Baseline bits/dim* | Dyadelta p50 µs | Fastest baseline p50 µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| yahoo | 2 | 80.80% | 80.85% | 2.02102 | 2.16690 | 126.44 | 219.63 |
| yahoo | 4 | 94.07% | 94.30% | 4.02103 | 4.16690 | 116.14 | 236.49 |
| imagenet | 2 | 76.93% | 67.66% | 2.01573 | 2.12513 | 251.88 | 307.77 |
| imagenet | 4 | 89.13% | 89.35% | 4.01573 | 4.12513 | 165.88 | 328.52 |
| arxiv | 2 | 86.99% | 76.93% | 2.01051 | 2.08345 | 242.69 | 462.34 |
| arxiv | 4 | 95.70% | 92.80% | 4.01051 | 4.08345 | 241.90 | 517.96 |

\* Minimum baseline bits/dim, not necessarily the same method as fastest baseline.

Next preserves all six reference Recall@1 and Recall@10 values and reconstruction MSE values in the supplied summaries. 15/18 family comparisons favor the fixed primary configuration on Recall@10; best-of-RIQ sweep gives 16/18 (not a single fixed configuration). All six median scoring latencies are lower than the fastest matched-b tested baseline. Tail p99 does not win in every case. The primary method is slower to fit than the baselines and its encode time does not win universally. The encode_peak_bytes counter is a harness-specific allocation measure, not process RSS or total memory, and excludes other memory outside the measured region. Timing is single-run, not a stable latency guarantee.

ImageNet reconstruction MSE is worse than relevant baselines, even when ranking improves. ArXiv is especially promising but must be replicated. The debias experiment has mixed score error and ranking results; it remains optional.

## Evidence gaps

Only aggregate JSON files are presently included; raw per-query scores, actual run provenance logs, exact CPU and compiler details, and original dataset SHA-256s for this run are not available in this repository. No confidence intervals, independent reruns, matched-rate sweeps, global leaderboard claim, or novelty proof are asserted. See REPRODUCIBILITY.md.

Report all methods and metrics (including unfavorable ones) from the original JSON. A later paper should add paired bootstrap on queries, multiple independent seeds, hardware-controlled repeated timing, a full ANN benchmark if claiming index performance, and a literature review including spherical/product quantization, learned codebooks, tangent charts and modern low-bit estimators.
