import numpy as np
import pytest

from dyadelta import GeometricMemory, GeometricMemoryConfig


def test_cells_and_certificates_after_stream():
    rng = np.random.default_rng(42)
    m = GeometricMemory(GeometricMemoryConfig(24, 3, 12, 1200, 3))
    truth = {}
    for i in range(72):
        x = rng.normal(size=24)
        x /= np.linalg.norm(x)
        result = m.write(i, x, [i, 1, -2])
        if result.evicted_id is not None:
            del truth[result.evicted_id]
        truth[i] = x
        lo, hi = m.cells()
        keys = np.array([truth[int(j)] for j in m.ids[:m.size]])
        assert np.all(keys >= lo) and np.all(keys <= hi)
        assert m.state_bytes <= m.config.budget
        q = rng.normal(size=24)
        answer = m.read(q)
        if answer.certified:
            assert answer.record_id == int(m.ids[np.argmax(keys @ q)])
            assert answer.lower > answer.rival_upper
        strict = m.read(q, require_certified=True)
        if strict is not None:
            assert strict.certified


def test_value_only_and_fifo():
    m = GeometricMemory(GeometricMemoryConfig(8, 2, 3, 150, 0))
    assert m.read(np.ones(8)) is None
    for i in range(3):
        m.write(i, np.eye(8)[i], [i, 2])
    before = {k: a.copy() for k, a in vars(m).items()
              if isinstance(a, np.ndarray) and k != "values"}
    change = m.write(1, np.eye(8)[7], [8, 9])
    assert not change.address_changed
    for k, a in before.items():
        np.testing.assert_array_equal(getattr(m, k), a)
    np.testing.assert_array_equal(m.read_id(1), [8, 9])
    assert m.write(3, np.eye(8)[3], [3, 4]).evicted_id == 0
    assert m.read_id(0) is None


def test_chart_reuse_and_ambiguity():
    m = GeometricMemory(GeometricMemoryConfig(8, 1, 4, 200, 1))
    x = np.eye(8)[0]
    m.write(1, x, [1])
    center = m.centers.copy()
    m.write(2, x, [2])
    np.testing.assert_array_equal(m.centers, center)
    assert m.read(x, require_certified=True) is None
    assert not m.read(x).certified
    with pytest.raises(ValueError):
        m.write(3, np.zeros(8), [1])
    with pytest.raises(ValueError):
        GeometricMemory(GeometricMemoryConfig(budget=1))


def test_transfer_changes_only_donor_and_receiver():
    # One shared chart produces tiny ranges for clustered records. The
    # incoming orthogonal key has a larger range and can benefit from a plane.
    m = GeometricMemory(GeometricMemoryConfig(16, 1, 4, 240, 1))
    x = np.eye(16)[0]
    for i in range(4):
        m.write(i, x, [i])
    before = [m._prefix(j) for j in range(4)]
    result = m.write(4, np.eye(16)[1], [4])
    assert result.donor is not None
    for j in range(4):
        if j not in (result.row, result.donor):
            code, width = m._prefix(j)
            np.testing.assert_array_equal(code, before[j][0])
            assert width == before[j][1]
    code, width = m._prefix(result.donor)
    np.testing.assert_array_equal(code, before[result.donor][0] >> 1)
    assert width == before[result.donor][1] - 1
