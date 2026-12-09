# Dyadelta visual system

Design revision, 2026-12-09. The README is evidence-first, with original local SVG figures, a common dark graphite canvas, teal for positive results and the 4-bit series, periwinkle for the 2-bit series, and amber for negative recall deltas or conceptual anchor labels. Figures use a 960-unit grid, a consistent type scale, direct data labels, and accessible text alternatives. The dark canvas is intentional in both GitHub themes.

## Sources and interpretation

- `dyadelta-hero.svg`: conceptual geometry; no measured values.
- `recall-candidate.svg`: `benchmarks/candidate-2026-12-08/summary.csv`; all eight datasets, one seed, 100 candidates/query, unweighted macro averages.
- `comparison-matched.svg`: `benchmarks/summary.csv`; fixed RIQ Tangent Next (debias=false, sweeps=0), same nominal rates and dataset; baseline families EDEN, E-RaBitQ and TurboQuant. Recall delta = Dyadelta minus maximum baseline recall in percentage points; storage saving = 100 × (1 − Dyadelta rate / minimum baseline rate); median speed factor = minimum baseline p50 / Dyadelta p50. Each metric selects its own baseline extremum. Negative recall differences remain visible.
- `codec-overview.svg`: method and per-vector unit-code bytes for d=768; excludes shared model and index overhead. Non-unit mode adds 4 bytes.

All figures have accompanying textual numbers or explanations in README. The source CSVs and experiment protocols are unchanged. The SVGs are static and locally hosted; they have no scripts or external font dependencies. Recompute chart values from the archived CSVs when updating experiments; do not silently mix candidate-only and historical latency or publish mismatched-protocol rankings as controlled comparisons.

References for documentation structure: [RaBitQ-Library](https://github.com/VectorDB-NTU/RaBitQ-Library), [Extended-RaBitQ](https://github.com/VectorDB-NTU/Extended-RaBitQ), [Firmamento TurboQuant](https://github.com/Firmamento-Technologies/TurboQuant), and the [previous competitive review](README_COMPETITIVE_REVIEW.md). No competitor artwork is reused. GitHub rendering and mobile readability require a browser check; this revision does not alter source, benchmarks, license or CI configuration.
