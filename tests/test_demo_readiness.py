import numpy as np
import pytest

from dyadelta import GeometricMemory, GeometricMemoryConfig, HybridMemory
from dyadelta.certified_geometry import pruned_intervals, score_intervals, strict_winner


def test_impossible_budget_rejected_before_array_allocation(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("allocation attempted")
    monkeypatch.setattr(np, "zeros", fail)
    with pytest.raises(ValueError, match="budget"):
        GeometricMemory(GeometricMemoryConfig(capacity=100_000_000, budget=8))


def test_pruned_bounds_and_winner_match_full_solver():
    rng = np.random.default_rng(42)
    for _ in range(15):
        keys = rng.normal(size=(12, 16))
        keys /= np.linalg.norm(keys, axis=1, keepdims=True)
        lo, hi = keys - 0.02, keys + 0.02
        q = rng.normal(size=16)
        a, b, count = pruned_intervals(lo, hi, q, 0.0)
        x, y = score_intervals(lo, hi, q, 0.0)
        scores = keys @ q
        assert np.all(a <= scores) and np.all(scores <= b)
        assert strict_winner(a, b) == strict_winner(x, y)
        assert 0 <= count <= len(keys)


def test_approximate_fallback_does_not_repeat_geometry(monkeypatch):
    m = HybridMemory()
    x = np.eye(m.config.dimension)[0]
    v = np.ones(m.config.value_dim)
    m.write(1, x, v)
    m.write(2, x, v)
    calls = []
    original = m.geometry.read

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(m.geometry, "read", counted)
    result = m.read(x, fallback="approximate")
    assert result is not None and not result.certified
    assert len(calls) == 1
