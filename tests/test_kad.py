"""Gate 1: basic properties of KAD (fast)."""
import numpy as np
import pytest

from kad import kad_distance, kad_pairwise

rng = np.random.default_rng(0)


@pytest.mark.parametrize("p", [1, 2])
def test_L0_is_lockstep(p):
    x, y = rng.normal(size=60), rng.normal(size=60)
    ref = np.sum(np.abs(x - y)) if p == 1 else np.sqrt(np.sum((x - y) ** 2))
    assert abs(kad_distance(x, y, L=0, p=p) - ref) < 1e-10


@pytest.mark.parametrize("L", [1, 3, 7])
def test_symmetry_identity_nonnegative(L):
    X = rng.normal(size=(12, 50))
    D = kad_pairwise(X, None, L=L)
    assert np.allclose(D, D.T)
    assert np.allclose(np.diag(D), 0)
    assert (D >= 0).all()
    F = kad_pairwise(X, X, L=L)
    assert np.allclose(F, D)


@pytest.mark.parametrize("L", [2, 7])
def test_proposition2_limit(L):
    """Isolated spike on a flat background: KAD1 / Manhattan -> c_L = (2L + 1) / (L + 1)^2."""
    x = np.zeros(80)
    y = x.copy()
    y[40] = 1e6
    ratio = kad_distance(x, y, L=L, p=1) / np.sum(np.abs(x - y))
    assert abs(ratio - (2 * L + 1) / (L + 1) ** 2) < 1e-3
