# Dyadelta README audit — 2026-12-09

Scope: documentation, developer experience, evidence presentation and visual consistency; not a new performance benchmark. Inspected main revision `17b0924ce98aaf81a4c3f8aac8d352ab5b900b31`.

## Competitive reference

| Project | Verified documentation strength | Dyadelta action |
| --- | --- | --- |
| [RaBitQ-Library](https://github.com/VectorDB-NTU/RaBitQ-Library) | Reference library, package install, current documentation, SIMD, ready-to-run index examples | Show honest scope and runnable Rust example; do not imply index or package parity |
| [Extended-RaBitQ](https://github.com/VectorDB-NTU/Extended-RaBitQ) | Research paper, build commands, data requirements; archived in favor of current library | Retain exact pinned benchmark source and reproduction |
| [Firmamento TurboQuant](https://github.com/Firmamento-Technologies/TurboQuant) | Hero, install, usage, demo, performance figures | Distinguish standalone and adapter; improve front-page evidence, status and usage |
| [VQ-Bench](https://github.com/pinecone-io/vq-bench) | Configurable evaluation, dataset and candidate-count documentation | Keep protocol warning, pinned configuration and archived evidence |

Inspected README blobs respectively: `5eef47fd90aa493808915f8d35cf90d8a2e820a0`, `9b882f4c08d68c003101aa3319033371c4c78cd5`, `d89533bb45ec80cca598838e81cf352922f27554`, `080626154370162a1a1fd883794d584f9d694019`. See the [earlier ten-repository review](README_COMPETITIVE_REVIEW.md). The documentation of these projects is evidence of their presented features, not independent validation of their performance claims.

## Findings and corrections

- First screen: duplicate status and navigation made the purpose less immediate. Put identity, short scope, evidence and official workflow status together.
- API: excerpt referenced undefined inputs; replace with the complete existing synthetic example and format it without behavior changes.
- Evidence: recomputed 70 archived rows (54 historical + 16 candidate). Confirmed 66.64375% and 85.9325% macro recall, 15/18 family-level historical recall comparisons, 6/6 rate and 6/6 median latency comparisons. Three small losses vs best baseline are retained.
- Status: both workflow families passed on inspected revision. Standalone contracts runs Rust 1.85 on three OS targets; Research integrity verifies archived evidence and tests/builds the pinned adapter. Correct stale text describing failed CI. Passing tests do not establish benchmark superiority.
- Typography: existing vector charts use official Primer tokens, native Markdown and consistent chart frames. Full tables are retained in the reference rather than duplicating the visual narrative.
- Banner: both approved 1600 × 600 WebP artworks are published and linked from the README. Git blob hashes match the approved local files: dark `4e4eb55196ea1a8c5cfb63d5d1dd1b07bb14b731` (71,162 B), light `467131a924a4e40bbffb335562f2a234ca88d421` (60,582 B). Old SVGs remain as design history, not active hero assets.
- Links: internal paths verified against the inspected repository tree. Live browser rendering and narrow-screen inspection remain open.

## Final editorial pass

- Verified the two workflow families passed on revision `31b157aa01c304932427f6738e86fa6d55f55609`.
- Kept a single first-screen identity, purpose, live workflow badges and compact navigation.
- Preserved the exact runnable example under an optional disclosure, with the three-command quick start visible.
- Put metric summaries before their figures, retained all four scientific illustrations and their accessible alternative text, and separated the uncontrolled published-baseline comparison.
- Kept numerical tables and extended reproduction commands in the benchmark reference; no benchmark records were changed.
- The hero is an illustrative raster material study using the Primer neutral/blue visual language; its rendered pixel shades are not an exact discrete Primer-token palette. The scientific SVGs retain the verified literal tokens.
- Actual browser and mobile visual acceptance is still open; the static source, file paths and banner hashes were verified.

## Remaining competitive gaps

1. Publish a stable package and an independently reviewable release, only after rights and release gates are cleared.
2. Run paired, multi-seed experiments against current optimized RaBitQ-Library and relevant TurboQuant implementations, with equal serialized budgets, candidate counts, hardware, and protocols.
3. Recover raw per-query evidence; complete missing datasets; report uncertainty, full latency distributions and rate–distortion tradeoffs.
4. Add integration examples and a reproducible interactive demo after stable API validation. Dyadelta is currently a quantizer, not a full ANN engine.

The README is competitive in evidence traceability and scientific scope, but ecosystem maturity and independently controlled performance parity are not established. No new experiment, license change, or release claim is made by this audit.
