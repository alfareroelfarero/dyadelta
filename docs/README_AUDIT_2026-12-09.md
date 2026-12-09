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
- Banner: approved raster artwork exists as matching light/dark images; transfer to repository is pending. The existing SVG is retained until both binary assets can be published and linked atomically.
- Links: internal paths verified against the inspected repository tree. Live browser rendering and narrow-screen inspection remain open.

## Remaining competitive gaps

1. Publish a stable package and an independently reviewable release, only after rights and release gates are cleared.
2. Run paired, multi-seed experiments against current optimized RaBitQ-Library and relevant TurboQuant implementations, with equal serialized budgets, candidate counts, hardware, and protocols.
3. Recover raw per-query evidence; complete missing datasets; report uncertainty, full latency distributions and rate–distortion tradeoffs.
4. Add integration examples and a reproducible interactive demo after stable API validation. Dyadelta is currently a quantizer, not a full ANN engine.

The README is competitive in evidence traceability and scientific scope, but ecosystem maturity and independently controlled performance parity are not established. No new experiment, license change, or release claim is made by this audit.
