import numpy as np
import pytest


@pytest.fixture
def module():
    from dyadelta import certified_geometry

    return certified_geometry


def test_tighter_cell_resolves_ambiguous_screen(module):
    p = np.ones(2) / np.sqrt(2)
    a = 0.99 / np.sqrt(2)
    lo = [[a, a], [.85, .3]]
    hi = [[a, a], [1, .65]]
    assert module.strict_winner(*module.score_intervals(lo, hi, p, 0, tight=False)) is None
    assert module.strict_winner(*module.score_intervals(lo, hi, p, 0)) == 0
    assert module.read_after_pruning(lo, hi, p, 0) == (0, 2)


def test_partial_cell_support_against_independent_dense_scalar_oracle(module):
    p, beta = 0.71, 0.64
    lo, hi = [[.2]], [[.52]]
    a, b = module.score_intervals(lo, hi, [p], beta)
    grid = np.linspace(.2, .52, 200_001)
    values = np.sqrt(1-grid**2) * beta
    assert a[0] == pytest.approx(np.min(p*grid - values), abs=1e-10)
    assert b[0] == pytest.approx(np.max(p*grid + values), abs=1e-10)


def test_unobserved_dimensions_and_exact_saturated_fiber(module):
    a, b = module.score_intervals(np.empty((1, 0)), np.empty((1, 0)), [], 0.5)
    assert a[0] == pytest.approx(-0.5)
    assert b[0] == pytest.approx(0.5)
    a, b = module.score_intervals([[1]], [[1]], [.3], 0.8)
    assert a[0] == pytest.approx(.3)
    assert b[0] == pytest.approx(.3)


def test_random_exact_scores_covered_and_pruned_winner_matches_full(module):
    rng = np.random.default_rng(815)
    for _ in range(25):
        x = rng.normal(size=(8, 6))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        q = rng.normal(size=6)
        lo = np.floor(x[:, :4] / .2) * .2
        hi = lo + .2
        p, beta = q[:4], np.linalg.norm(q[4:])
        a, b = module.score_intervals(lo, hi, p, beta)
        actual = x @ q
        assert np.all(a <= actual)
        assert np.all(b >= actual)
        best = module.strict_winner(a, b)
        assert best == module.read_after_pruning(lo, hi, p, beta)[0]
        if best is not None:
            assert best == np.argmax(actual)


def test_ties_abstain_and_infeasible_cells_fail_closed(module):
    assert module.strict_winner([.5, .2], [.7, .5]) is None
    with pytest.raises(ValueError, match="infeasible"):
        module.score_intervals([[.8, .8]], [[1, 1]], [1, 1], 0)
    with pytest.raises(ValueError, match="nonnegative"):
        module.score_intervals([[0]], [[1]], [1], -.1)
