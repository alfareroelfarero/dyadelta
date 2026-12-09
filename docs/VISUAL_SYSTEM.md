# Dyadelta / GitHub-native research design

The scientific SVG figures use GitHub Primer's official default light and dark base-color primitives exclusively. The approved hero artwork uses the same neutral-and-blue visual language, with continuous raster shading rather than literal token-only pixels. The previous Æ material palette is intentionally retired for GitHub documentation; the author’s research exhibit retains its own independent design.

## Source and verification

- [Official dark primitives](https://github.com/primer/primitives/blob/main/src/tokens/base/color/dark/dark.json5), blob `dd303b747fabebe07cf95700b8c6dbc2332ea793`.
- [Official light primitives](https://github.com/primer/primitives/blob/main/src/tokens/base/color/light/light.json5), blob `068de90c6a65e1173c1244d4b81533445fbc2b39`.

Every six-digit color literal in the scientific SVGs was checked against the corresponding upstream theme source. Blue is the single identity accent. Neutral colors and shape distinctions encode secondary series. No external fonts or remote image dependencies are used for the figures. GitHub-compatible `picture` tags use preferred color scheme; manual theme overrides and high-contrast variants are not independently detected.

| Role | Dark | Light |
| --- | --- | --- |
| bg | `#0d1117` | `#ffffff` |
| surface | `#151b23` | `#f6f8fa` |
| border | `#3d444d` | `#d1d9e0` |
| grid | `#212830` | `#e6eaef` |
| text | `#f0f6fc` | `#1f2328` |
| muted | `#9198a1` | `#59636e` |
| blue | `#58a6ff` | `#0969da` |
| blue2 | `#388bfd` | `#218bff` |
| blue3 | `#0d419d` | `#80ccff` |
| blue4 | `#051d4d` | `#ddf4ff` |
| blue5 | `#a5d6ff` | `#0550ae` |
| gray | `#b7bdc8` | `#454c54` |
| green | `#3fb950` | `#1a7f37` |
| red | `#f85149` | `#cf222e` |

## Approved hero

- [Dark artwork](assets/dyadelta-banner-dark.webp): 1600 × 600, 71,162 B, Git blob `4e4eb55196ea1a8c5cfb63d5d1dd1b07bb14b731`.
- [Light artwork](assets/dyadelta-banner-light.webp): 1600 × 600, 60,582 B, Git blob `467131a924a4e40bbffb335562f2a234ca88d421`.

The raster images are conceptual, generated artistic illustrations and not scientific measurements. Their hashes were matched to the approved local WebP files. The original hero SVGs are retained for design history; README uses the WebP pair.

## Editorial system

An 880-unit scientific figure canvas, 28-unit horizontal margins, 12-unit outer radius, native system font stack, consistent figure numbers, restrained chart axes and direct annotations. The wordmark and faceted object are original conceptual artwork, not experimental data. README contains no wide Markdown tables; full values and commands are in [benchmark details](BENCHMARK_DETAILS.md). Native fenced code remains selectable and copyable.

## Figure provenance

- Figure 1: candidate summary CSV, all 16 rows, 0–100% recall axis and macro averages.
- Figure 2: historical summary CSV, fixed Next adapter (debias=false, sweeps=0), best recall variant of each baseline family; explicitly disclosed 50–100% axis.
- Figure 3: historical summary CSV, storage saved = 100 × (1 − Dyadelta rate / baseline minimum); scoring factor = fastest baseline p50 / Dyadelta p50. Distinct extrema and protocol scope are disclosed.
- Figure 4: conceptual method stages and exact payloads for d=768; shared model and index excluded. Non-unit adds four bytes.

No experimental data, algorithm, license or workflow changes are included. Programmatic palette, source-value and link checks were performed; live browser rendering and mobile visual acceptance remain open.
