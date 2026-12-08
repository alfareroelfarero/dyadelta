# README competitive review — 2026-12-08

## Scope and method

Ten relevant code repositories were selected for their relationship to vector compression, product quantization, or nearby low-bit similarity scoring. This is a qualitative documentation sample, not a claim that these are the ten most accurate or most popular algorithms. The RaBitQ and TurboQuant lineages appear more than once because historical papers, modern libraries and third-party implementations have different documentation goals. VQ-Bench is an additional protocol reference, not a competitor. The readmes were fetched from their default branches on the review date; the Git blob IDs identify the inspected versions.

| Repository | Inspected README blob | Strong documentation pattern | Applied in Dyadelta |
|---|---|---|---|
| [RaBitQ-Library](https://github.com/VectorDB-NTU/RaBitQ-Library) | `5eef47fd90aa493808915f8d35cf90d8a2e820a0` | Visual identity, concise value proposition, component-level API and resource links | Hero, focused features, distinction between codec and index |
| [Extended-RaBitQ](https://github.com/VectorDB-NTU/Extended-RaBitQ) | `9b882f4c08d68c003101aa3319033371c4c78cd5` | Research lineage, build prerequisites, commands and archived-project notice | Version-pinned adapter and explicit research status |
| [EDEN](https://github.com/amitport/EDEN-Distributed-Mean-Estimation) | `f236b8f4dd87fb73ec33d25f26b70c788151ecb8` | Clear research scope, mathematical caveats and citation | Conditional scoring identity and explicit no-unbiasedness claim |
| [Faiss](https://github.com/facebookresearch/faiss) | `2660b55e931cbf269634def9fac63362a5bae0db` | Short scope definition, library boundary, documentation and references | Quantizer vs ANN boundary, repository guide and citation |
| [nanopq](https://github.com/matsui528/nanopq) | `ec11e70cdce4c561d29b122c380c5907b6967738` | Small fit/encode/score example | Exact existing Rust example with tested-vs-experimental distinction |
| [TurboQuant Search](https://github.com/tarun-ks/turboquant_search) | `73e38011dfc89566e1cdaa598c6abda8a29b8a2f` | Benchmark-first narrative, documented reproduction and controlled experiment caveats | Separate matched and unmatched protocols; explicit next research gates |
| [Firmamento TurboQuant](https://github.com/Firmamento-Technologies/TurboQuant) | `d89533bb45ec80cca598838e81cf352922f27554` | Hero, scannable badges, usage examples and performance tables | Original visual identity and evidence badges, avoiding exclusivity claims |
| [SAQ](https://github.com/rohilrs/SAQ) | `f4039640dcb7f83dfa1613c50aacf11ffb527f3a` | Compression budget, dataset specification, build and algorithm sections | Actual bytes table, full dataset dimensions, reproducible CLI sequence |
| [qjl-sketch](https://github.com/geronimo-iia/qjl-sketch) | `c2eb8e641e878a08741673208a9c328e07195290` | Rust usage, direct compressed scoring, quality and feature documentation | Packed score explanation and compact Rust quick start |
| [QJL](https://github.com/amirzandieh/QJL) | `e03eae8569c98ec599583f4c2da05df6f2095bbd` | Research pipeline illustrations, experiment commands and citation | Mathematical pipeline schematic, reproducibility and citation |

Additional reference: [VQ-Bench](https://github.com/pinecone-io/vq-bench), README blob `080626154370162a1a1fd883794d584f9d694019`: use explicit config, dry-run, candidate count and streaming commands.

## Findings and design decisions

The previous Dyadelta README already preserved numerical evidence and a precise protocol warning. Its main shortcomings were a long introductory paragraph, no visual signature or pipeline, no code-level quick start, limited first-screen differentiation, and no convenient route from headlines to archived evidence. It also still foregrounded the older 54 records rather than the new 16-run bundle.

The revision adopts an original restrained navy/teal/amber visual system. Static local SVGs render without JavaScript; the recall chart is generated from the existing candidate summary CSV, and the same values appear in an accessible Markdown table. The hero diagram is conceptual, not experimental evidence. English is retained as the primary language for international research and engineering audiences.

The new order is identity and scope → useful properties → quick start → evidence → method → reproduction → repository guide → research gates → citation. Three result scopes are deliberately separate: candidate-only measurements; historical same-protocol comparison; exploratory published-baseline comparison. All numerical claims are taken from the repository evidence. No external README prose or imagery was copied.

## What was deliberately not adopted

No fake CI badge, package-install claim, unsupported SOTA/only/fastest claim, unrelated KV-cache application, or broad production guarantee. No external repository's reported benchmark numbers are treated as measurements of Dyadelta. No release, visibility, source-code, license, or experiment changes are part of this documentation revision. Build and CI status remain unresolved. Badge images use Shields.io; core visual assets are local. GitHub's final rendered page has not been visually inspected in a browser in this revision.
