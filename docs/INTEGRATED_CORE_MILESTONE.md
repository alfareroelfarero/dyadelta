# Dyadelta integrated-core specification

Status: initial independent research release candidate, pending acceptance.
This is not a validated stable release or a universal superiority claim.

## Operator and boundaries

HybridMemory composes the progressive geometric record store and the
maintained retained-delta update. Both consume the same caller-supplied
numeric address and value. The matrix uses FP32 and no additional learned
projections. A caller may train an external encoder, but this milestone
does not train one or establish a language-model gain.

For a total payload B and dimensions d, v, reserve 4dv bytes for the matrix,
then use the remaining B-4dv for the geometric arena. The geometry includes
IDs, exact FP32 values, chart centers, quantized coordinate prefixes and
refinement ownership. Python objects, scratch, model assets and allocator
overhead are excluded. State does not grow with stream length.

For unit address k and retained matrix R=rho*S, the delta operator is

    S_new = R + (v - R k) k^T / max(||k||^2, eps).

The exact-ID resident store and strict score-interval winner have priority.
An ambiguous geometric query abstains by default. Explicit approximate
fallback returns an uncertified resident ID; explicit delta fallback returns
a prediction without a record ID or freshness guarantee. Evicted records
can leave traces in the matrix; it is not a deletion or privacy boundary.
Overwrites must provide a key compatible with the retained cell, and the
caller is responsible for preserving the original ID/key association.

Online precision transfer decreases the sum of residual range/2^bits and
also requires the donor's widened score interval to lie strictly below the
incoming receiver's refined lower bound for the incoming query. This is a
local guard, not a proof of global ranking preservation. The cell/ball
reader uses ordinary FP64 with conservative slack rather than formal directed
rounding. Certification is about the original resident numeric key model.

## Reproduce

```bash
python -m pip install -e ".[dev]"
ruff check src tests benchmarks scripts
python -m pytest -q
python benchmarks/hybrid_core_smoke.py
python -m build
```

```python
from dyadelta import HybridMemory, HybridMemoryConfig

m = HybridMemory(HybridMemoryConfig(dimension=8, value_dim=2,
                                   capacity=16, budget=2048))
m.write(17, [1,0,0,0,0,0,0,0], [3,4])
assert m.read_id(17).tolist() == [3,4]
r = m.read([1,0,0,0,0,0,0,0])
assert r.certified and r.record_id == 17
```

## Acceptance and non-goals

- CI must pass on Linux/Windows, Python 3.11–3.12, HF integration and wheel.
- Regression tests cover the original delta operator, bounded payload,
  certified precedence, ambiguous fallback, FIFO, overwrite, and local transfer.
- The synthetic smoke reports actual counts, not a claim about real embeddings.
- Earlier GloVe/MiniLM experiments are not part of this snapshot. No result from another codec is attributed to this release.
- A matched holdout for this exact hybrid against Extended-RaBitQ and other
  controls, external learned routing, crash-safe serialization, formal interval
  rounding and GPU execution remain open. No result from another codec is
  attributed to this hybrid. Historical Penrose/Fibonacci/parallax results
  remain research artifacts, not active default code.

This is a defensible engineering checkpoint once CI is green; research can
continue later without changing the historical evidence or claiming completion
of the open scientific goals.
