# Æ / Dyadelta — visual identity

The canonical visual reference is the author's [Dyadelta research exhibit](https://alfarero-point-atlas.karinafet1995.chatgpt.site/projects/dyadelta/). This revision uses the author's site archives v222.4 and v222.5.2 as source references: style.css, dyadelta.css, Geist typography, and the qcm artwork. The live URL could not be inspected directly.

## Design tokens

| Token | Graphite | Ivory |
|---|---|---|
| Background | #0b0c0b | #f2ede3 |
| Surface | #1a1a18 | #fbf8f1 |
| Text | #f7f1e6 | #2f261d |
| Muted | #cfc2b3 | #695747 |
| Accent | #d8ac7a | #7d4b2d |
| Line | #5a5046 | #cabaa7 |

The secondary series derive from the site's Dyadelta chart tokens: warm gray, desaturated blue, muted rose. The headline is a fixed vector outline of the site's Geist 600 wordmark, with system-ui fallbacks for other SVG labels; no font binary or external font request is included. The hero is an original computed material-inspired faceted illustration, not the site's original raster art or a representation of measured data. Scientific plots are intentionally less decorative: continuous scales, restrained weights, readable labels and paired light/dark versions.

## Figure provenance

- Figure 1: candidate summary CSV, all 16 rows, common 0–100% recall axis and macro averages.
- Figure 2: historical summary CSV, fixed Next adapter (debias=false, sweeps=0), best recall variant of each baseline family, common 50–100% axis; explicitly disclosed lower bound.
- Figure 3: historical summary CSV, independently selected minimum rate and minimum median scoring latency across the three baseline families. Storage reduction = 100 × (1 − Dyadelta rate / baseline minimum). Scoring factor = baseline minimum p50 / Dyadelta p50.
- Figure 4: conceptual method stages and exact payloads for d=768; shared model and index excluded. Non-unit adds four bytes.

The numerical series, chart axes, experiment protocols and source code remain unchanged. Live GitHub rendering and mobile visual acceptance are still open.
