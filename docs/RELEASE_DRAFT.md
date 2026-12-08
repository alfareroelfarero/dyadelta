# Research preview — draft, not published

**Proposed tag:** `v0.1.0-rc.3` (current crate version; no stable release claim)

Dyadelta: Relational Tangent-Space Vector Quantization is a research codec for compact embedding storage and direct packed similarity scoring. The preview archives two- and four-bit results on eight full VIBE bases (6,098,929 vectors, 16 runs), the original three-dataset matched-protocol experiment, the exact Rust adapter, configurations, mathematical formulation and reproducibility instructions.

The pinned VQ-Bench integration has supplied native test and build evidence: 287 passed, one ignored, zero failed, six filtered candidate tests passed, ten synthetic smoke datasets passed. The root standalone crate is experimental and its native CI is not yet verified.

### Before any public release

- [x] Preserve source and 16 original result/config pairs with hashes.
- [x] Verify supplied preflight archive and record complete test-suite/build evidence.
- [x] Clearly separate historical matched-protocol and exploratory cross-protocol results.
- [x] Document missing raw captures, single-seed evaluation and disk-limited skips.
- [ ] Obtain explicit copyright/relicensing and dataset/benchmark redistribution clearance; confirm author spelling.
- [ ] Export the reviewed quantizer-only snapshot to a fresh repository without private Git history; independently scan the export.
- [ ] Confirm the fresh candidate and standalone CI, or explicitly exclude unvalidated standalone distribution from the initial preview.

### Follow-up scientific milestones (not claims of the preview)

- Complete HotpotQA and MS MARCO without subsampling.
- Recover raw observations, harmonize candidate counts, repeat competitive tests across seeds and hardware.
- Prepare the preprint and DOI; submit an upstream contribution after rights review.

No tag, DOI, release, or change in repository visibility has been performed. See [evaluation evidence](../benchmarks/candidate-2026-12-08/README.md) and [release gates](RELEASE_GATES.md).
