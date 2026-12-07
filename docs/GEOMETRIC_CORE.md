# Integrated geometric core (experimental)

The package now exposes `GeometricMemory` alongside the existing tensor
`DirectAssociativeMemory`. This is a new compositional CPU reference, not a
claim that the previous experimental scores transfer to it.

## Unified mathematical contract

An original unit key x is represented by an immutable shared chart center c
(or zero), a power-of-two residual range a and nested coordinate prefixes.
A b-bit code k encloses its original coordinate in

    c - a + 2a k / 2^b <= x <= c - a + 2a (k+1) / 2^b.

The two base planes stay in the fixed record. Extra planes occupy a fixed arena,
with row/level metadata. Removing the donor's last plane maps k to floor(k/2):
its new cell contains its previous cell, without storing or recovering the raw key.
At most one donor transfers a plane on full-store insertion. For the incoming
query, separable score interval width is proportional to a / 2^b; a transfer
is chosen only when receiver reduction exceeds donor increase. This is a
heuristic for overall uncertainty, not a guarantee of higher retrieval accuracy.
A transfer additionally requires the donor's widened upper score to be below
the receiver's refined lower score on the incoming query.
Centers cannot be overwritten while another live record references them.

Certified read uses the retained coordinate boxes intersected with the unit
ball, via the existing research dual-support algorithm. It returns a certified
resident winner only on strict interval separation, and optionally abstains.
The numerical implementation uses FP64 slack, not formal interval arithmetic.
An exact ID lookup is separate from semantic retrieval. IDs are caller-owned
uint64; writes with the same ID update only the FP32 value (the address stays
unchanged even if a different key is supplied). FIFO evicts older record IDs.

The payload byte cap includes IDs, values, center data, base planes, ranges,
cursor, refinement planes and tags. It excludes Python object overhead,
configuration, transient decoding/optimization arrays, allocator overhead and
external embedding models. No crash-safe persistence, concurrent writes,
GPU support, or serialization contract is asserted.

## Use

```python
from dyadelta import GeometricMemory, GeometricMemoryConfig

m = GeometricMemory(GeometricMemoryConfig(dimension=8, value_dim=2,
                                         capacity=16, budget=2048))
m.write(17, [1,0,0,0,0,0,0,0], [3,4])
answer = m.read([1,0,0,0,0,0,0,0], require_certified=True)
assert m.read_id(17).tolist() == [3,4]
```

## Explicit exclusions

Native sparse sign and mixed-rate tangent experiments are not part of this
snapshot; their debiased scores do not automatically provide cell bounds. Penrose, Fibonacci, parallax and trace pilots are not promoted to
the default core without matched holdout gains. The maintained delta matrix and its fused unit-retention path remain unchanged.
The [hybrid interface](INTEGRATED_CORE_MILESTONE.md) combines both numeric
operators with explicit routing; trained routing needs a separate experiment. No universal
superiority or release-level validation is asserted.

Run `pytest -q tests/test_geometric_memory.py tests/test_certified_read.py`.
