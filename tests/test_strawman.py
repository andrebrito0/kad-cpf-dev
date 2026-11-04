"""Gate 1: the strawman baselines StrawMed / StrawMean (SAP amendment 01, section 3)."""
import numpy as np
import pytest

from aeon.distances import euclidean_pairwise_distance
from measures.measures import MEASURES, l_grid, smooth

rng = np.random.default_rng(1)


@pytest.mark.parametrize("name", ["StrawMed", "StrawMean"])
def test_L0_equals_ED(name):
    X, Y = rng.normal(size=(9, 40)), rng.normal(size=(7, 40))
    D = MEASURES[name]["pairwise"](X, Y, {"L": 0}, 40)
    ref = euclidean_pairwise_distance(X[:, None, :], Y[:, None, :])
    assert np.array_equal(D, ref)


@pytest.mark.parametrize("name", ["StrawMed", "StrawMean"])
def test_symmetric_nonnegative(name):
    X = rng.normal(size=(10, 50))
    D = MEASURES[name]["pairwise"](X, None, {"L": 3}, 50)
    assert np.allclose(D, D.T) and (D >= 0).all() and np.allclose(np.diag(D), 0)
    F = MEASURES[name]["pairwise"](X, X, {"L": 3}, 50)
    assert np.allclose(F, D)


@pytest.mark.parametrize("L", [1, 3, 7])
def test_median_removes_isolated_spike(L):
    x = np.full((1, 60), 2.0)
    y = x.copy()
    y[0, 30] += 50.0
    assert MEASURES["StrawMed"]["pairwise"](x, y, {"L": L}, 60)[0, 0] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("L", [1, 3, 7])
def test_mean_attenuates_spike(L):
    """A spike h on a flat series is spread over 2L + 1 points: ED = h / sqrt(2L + 1)."""
    x = np.zeros((1, 60))
    y = x.copy()
    y[0, 30] = 10.0
    d = MEASURES["StrawMean"]["pairwise"](x, y, {"L": L}, 60)[0, 0]
    assert d == pytest.approx(10.0 / np.sqrt(2 * L + 1), rel=1e-12)


def test_smoother_does_not_mix_rows():
    X = np.vstack([np.zeros(20), np.full(20, 5.0)])
    for how in ("median", "mean"):
        S = smooth(X, 3, how)
        assert np.allclose(S[0], 0) and np.allclose(S[1], 5)


@pytest.mark.parametrize("name", ["StrawMed", "StrawMean"])
def test_tuned_like_KAD(name):
    spec = MEASURES[name]
    for m in (24, 96, 500):
        assert [g["L"] for g in spec["grid"](m)] == l_grid(m)
    assert spec["tiebreak"] is MEASURES["KAD1"]["tiebreak"]
    # ties go to the largest L
    assert max([{"L": 1}, {"L": 5}, {"L": 3}], key=spec["tiebreak"]) == {"L": 5}
