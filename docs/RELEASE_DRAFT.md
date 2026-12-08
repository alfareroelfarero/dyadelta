# Proposed research pre-release — not published

Proposed title: Dyadelta — Relational Tangent-Space Vector Quantization (research candidate)

The candidate evaluation adds eight full VIBE datasets, 16 completed configurations and 6,098,929 base vectors. The exact benchmark adapter and aggregate JSON evidence are archived. The algorithm is evaluated at nominal two and four bits; Llama uses a stored norm. See the [candidate report](../benchmarks/candidate-2026-12-08/README.md) for all numbers and limitations.

Release checklist:

- [x] Pin tested adapter and upstream commit; preserve 16 configs and results.
- [x] Record six passing filtered candidate tests from Kaggle logs.
- [x] Document disk-limited skips and raw capture absence.
- [ ] Run complete native suite and standalone CI; review security and dependencies.
- [ ] Complete HotpotQA and MS MARCO without subsampling.
- [ ] Obtain per-query raw files; reconcile 100 vs 1000 candidate protocol and repeat against current baselines across seeds.
- [ ] Confirm author spelling and copyright/redistribution rights; review full private Git history before making it public.
- [ ] Prepare clean publication snapshot and preprint, obtain DOI, then submit upstream PR. Do not imply endorsement or acceptance.

No release or tag is created by this documentation change. Package version remains 0.1.0-rc.3. The original theoretical research is not part of this release's scientific claims.
