import numpy as np
import pytest
import torch

from dyadelta import (
    DirectAssociativeConfig,
    DirectAssociativeMemory,
    HybridMemory,
    HybridMemoryConfig,
)


def test_delta_matches_maintained_operator_and_budget():
    cfg = HybridMemoryConfig(8, 2, 6, 1024, 2, True, 0.9)
    hybrid = HybridMemory(cfg)
    direct = DirectAssociativeMemory(8, config=DirectAssociativeConfig(8, 2, 0.9))
    state = direct.initial_state(1)
    rng = np.random.default_rng(42)
    for i in range(10):
        key = rng.normal(size=8)
        key /= np.linalg.norm(key)
        value = rng.normal(size=2).astype(np.float32)
        hybrid.write(i, key, value)
        state = direct.write_encoded(torch.tensor(key[None], dtype=torch.float32),
                                     torch.tensor(value[None]), state)
        torch.testing.assert_close(hybrid.delta.weights, state.weights, atol=1e-6, rtol=1e-5)
        assert hybrid.state_bytes == hybrid.geometry.state_bytes + cfg.delta_bytes
        assert hybrid.state_bytes <= cfg.budget


def test_certified_precedence_and_latest_value():
    m = HybridMemory(HybridMemoryConfig(8, 2, 4, 768, 2))
    x, y = np.eye(8)[:2]
    m.write(10, x, [2, 3])
    m.write(11, y, [4, 5])
    m.write(10, x, [7, 8])
    result = m.read(x, fallback="delta")
    assert result.certified and result.record_id == 10 and result.source == "geometry"
    np.testing.assert_array_equal(result.value, [7, 8])
    with pytest.raises(ValueError):
        m.write(10, -x, [99, 99])
    np.testing.assert_array_equal(m.read_id(10), [7, 8])


def test_ambiguous_fallback_has_no_record_claim():
    m = HybridMemory(HybridMemoryConfig(8, 1, 2, 512, 1))
    x = np.eye(8)[0]
    assert m.read(x, fallback="delta") is None
    m.write(1, x, [1])
    m.write(2, x, [2])
    assert m.read(x) is None
    delta = m.read(x, fallback="delta")
    assert delta.source == "delta" and not delta.certified and delta.record_id is None
    np.testing.assert_allclose(delta.value, [2])
    approx = m.read(x, fallback="approximate")
    assert approx.record_id in (1, 2) and not approx.certified


def test_eviction_does_not_claim_delta_freshness():
    m = HybridMemory(HybridMemoryConfig(8, 1, 2, 512, 2))
    x, y, z = np.eye(8)[:3]
    m.write(1, x, [1])
    m.write(2, y, [2])
    assert m.write(3, z, [3]).evicted_id == 1
    assert m.read_id(1) is None
    # Predictor retains old traces; never interpret them as resident records.
    np.testing.assert_allclose(m.predict(x), [1])
    with pytest.raises(ValueError):
        HybridMemory(HybridMemoryConfig(budget=8))


def test_conflict_guard_preserves_donor_separation():
    m = HybridMemory(HybridMemoryConfig(16, 1, 4, 304, 1))
    x, y = np.eye(16)[:2]
    for i in range(4):
        m.write(i, x, [i])
    result = m.write(4, y, [4])
    assert result.donor is not None
    lo, hi = m.geometry.cells()
    lower = np.sum(np.minimum(lo[result.row] * y, hi[result.row] * y))
    upper = np.sum(np.maximum(lo[result.donor] * y, hi[result.donor] * y))
    assert lower > upper
    assert m.geometry.precision_bits[result.row] > 2
