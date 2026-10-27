"""
kad.py -- Kernel Attraction Distance (KAD) and Local Attractor Distance (LAD)

Numba implementation of KAD and LAD as defined in the paper (kernel, support,
admissibility rule, harmonic-mean dampening).

Conventions
-----------
Series x, y: 1-D float64 numpy arrays of equal length n. NaN marks a
missing observation.

Base pointwise distance: d_pq(a, b) = |a - b|^p, p = 1 (KAD1/LAD1) or
p = 2 (KAD2/LAD2). The outer aggregation is D = (sum_t S(t))^(1/p).

Kernel support D_L over signed integer offsets (i, j) in {-L..L}^2:
  - "diamond": |i| + |j| <= L                 (symmetric misalignment mapping)
  - "cross":   i == 0 or j == 0, |i|,|j| <= L (only one series lagged at a time,
               |D_L| = 4L + 1)
Both use the lag ell = |i| + |j| for the kernel weight. LAD only reads the
centre row/column, so the support does not apply to it.

Lag ell = |i| + |j|. Weight kernels (unnormalised; normalisation is
per-t, over admissible cells only):
  - "equal":    w = 1
  - "linear":   w = 1 - ell / (L + 1)
  - "gaussian": w = exp(-0.5 * (ell / sigma)^2), sigma default L / 2
    (undefined at L = 0; use "equal" there).
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit, prange


# ============================================================
# Kernel weight helpers (plain Python; used to precompute offset arrays)
# ============================================================

def _kernel_weight(ell: int, L: int, kernel: str, sigma: float | None) -> float:
    if kernel == "equal":
        return 1.0
    elif kernel == "linear":
        return max(0.0, 1.0 - ell / (L + 1))
    elif kernel == "gaussian":
        s = sigma if sigma is not None else L / 2.0
        if s <= 0:
            raise ValueError("gaussian kernel requires sigma > 0 (L=0 is invalid; use 'equal').")
        return math.exp(-0.5 * (ell / s) ** 2)
    else:
        raise ValueError(f"unknown kernel: {kernel!r}")


def build_offsets(L: int, kernel: str = "equal", sigma: float | None = None,
                  support: str = "diamond"):
    """Return (i_off, j_off, w_off) int64/int64/float64 arrays for the
    active cells of the (2L+1)x(2L+1) kernel support."""
    if support not in ("diamond", "cross"):
        raise ValueError(f"unknown support: {support!r}")
    if L < 0 or int(L) != L:
        raise ValueError("L must be a non-negative integer")
    L = int(L)
    i_list, j_list, w_list = [], [], []
    for i in range(-L, L + 1):
        for j in range(-L, L + 1):
            ell = abs(i) + abs(j)
            if support == "diamond":
                active = ell <= L
            else:
                active = (i == 0) or (j == 0)
            if active:
                i_list.append(i)
                j_list.append(j)
                w_list.append(_kernel_weight(ell, L, kernel, sigma))
    return (np.asarray(i_list, dtype=np.int64),
            np.asarray(j_list, dtype=np.int64),
            np.asarray(w_list, dtype=np.float64))


def build_lad_weights(L: int, kernel: str = "equal", sigma: float | None = None):
    """Return w_vec, shape (2L+1,), the centre-row weight w(s) for s in
    -L..L (the centre row of the kernel matrix)."""
    L = int(L)
    w = np.empty(2 * L + 1, dtype=np.float64)
    for si, s in enumerate(range(-L, L + 1)):
        w[si] = _kernel_weight(abs(s), L, kernel, sigma)
    return w


# ============================================================
# Numba core: pointwise distance
# ============================================================

@njit(cache=True, inline="always")
def _pointwise_d(a: float, b: float, p: int) -> float:
    diff = a - b
    if diff < 0:
        diff = -diff
    if p == 1:
        return diff
    else:
        return diff * diff


# ============================================================
# Numba core: KAD / kad_cross (shared, since both are a weighted average
# over an arbitrary set of (i,j) offsets)
# ============================================================

@njit(cache=True)
def _kad_local_core(x, y, i_off, j_off, w_off, p):
    n = x.shape[0]
    K = i_off.shape[0]
    scores = np.full(n, np.nan)
    rhos = np.full(n, np.nan)
    r_vals = np.full(n, np.nan)
    for t in range(n):
        xt = x[t]
        yt = y[t]
        if np.isnan(xt) or np.isnan(yt):
            continue
        d_tt = _pointwise_d(xt, yt, p)
        num = 0.0
        den = 0.0
        for k in range(K):
            pi = t + i_off[k]
            qi = t + j_off[k]
            if pi < 0 or pi >= n or qi < 0 or qi >= n:
                continue
            xv = x[pi]
            yv = y[qi]
            if np.isnan(xv) or np.isnan(yv):
                continue
            dv = _pointwise_d(xv, yv, p)
            num += w_off[k] * dv
            den += w_off[k]
        if den == 0.0:
            continue
        r = num / den
        r_vals[t] = r
        if r == 0.0 and d_tt == 0.0:
            rho = 0.0
            score = 0.0
        else:
            rho = 2.0 * r / (d_tt + r)
            score = d_tt * rho
        scores[t] = score
        rhos[t] = rho
    return scores, rhos, r_vals


@njit(cache=True)
def _kad_distance_core(x, y, i_off, j_off, w_off, p) -> float:
    n = x.shape[0]
    K = i_off.shape[0]
    total = 0.0
    for t in range(n):
        xt = x[t]
        yt = y[t]
        if np.isnan(xt) or np.isnan(yt):
            continue
        d_tt = _pointwise_d(xt, yt, p)
        num = 0.0
        den = 0.0
        for k in range(K):
            pi = t + i_off[k]
            qi = t + j_off[k]
            if pi < 0 or pi >= n or qi < 0 or qi >= n:
                continue
            xv = x[pi]
            yv = y[qi]
            if np.isnan(xv) or np.isnan(yv):
                continue
            dv = _pointwise_d(xv, yv, p)
            num += w_off[k] * dv
            den += w_off[k]
        if den == 0.0:
            continue
        r = num / den
        if r == 0.0 and d_tt == 0.0:
            score = 0.0
        else:
            rho = 2.0 * r / (d_tt + r)
            score = d_tt * rho
        total += score
    if p == 1:
        return total
    else:
        return math.sqrt(total)


@njit(parallel=True, cache=True)
def _kad_pairwise_symmetric(X, i_off, j_off, w_off, p):
    n = X.shape[0]
    D = np.zeros((n, n))
    for a in prange(n):
        for b in range(a + 1, n):
            d = _kad_distance_core(X[a], X[b], i_off, j_off, w_off, p)
            D[a, b] = d
            D[b, a] = d
    return D


@njit(parallel=True, cache=True)
def _kad_pairwise_full(X, Y, i_off, j_off, w_off, p):
    nx = X.shape[0]
    ny = Y.shape[0]
    D = np.zeros((nx, ny))
    for a in prange(nx):
        for b in range(ny):
            D[a, b] = _kad_distance_core(X[a], Y[b], i_off, j_off, w_off, p)
    return D


# ============================================================
# Numba core: LAD
# ============================================================

@njit(cache=True)
def _lad_local_core(x, y, w_vec, L, p):
    n = x.shape[0]
    scores = np.full(n, np.nan)
    rhos = np.full(n, np.nan)
    r_vals = np.full(n, np.nan)
    eps = 2.220446049250313e-16
    for t in range(n):
        xt = x[t]
        yt = y[t]
        if np.isnan(xt) or np.isnan(yt):
            continue
        d_tt = _pointwise_d(xt, yt, p)
        best_row = np.inf
        best_col = np.inf
        for si in range(2 * L + 1):
            s = si - L
            idx = t + s
            if idx < 0 or idx >= n:
                continue
            w = w_vec[si]
            yv = y[idx]
            if not np.isnan(yv):
                dv = _pointwise_d(xt, yv, p) / w
                if dv < best_row:
                    best_row = dv
            xv = x[idx]
            if not np.isnan(xv):
                dv2 = _pointwise_d(yt, xv, p) / w
                if dv2 < best_col:
                    best_col = dv2
        if not np.isfinite(best_row) or not np.isfinite(best_col):
            continue
        r = (best_row + best_col) / 2.0
        r_vals[t] = r
        denom = d_tt + r
        if denom < eps:
            denom = eps
        rho = 2.0 * r / denom
        score = d_tt * rho
        scores[t] = score
        rhos[t] = rho
    return scores, rhos, r_vals


@njit(cache=True)
def _lad_distance_core(x, y, w_vec, L, p) -> float:
    scores, _, _ = _lad_local_core(x, y, w_vec, L, p)
    total = 0.0
    for t in range(scores.shape[0]):
        v = scores[t]
        if not np.isnan(v):
            total += v
    if p == 1:
        return total
    else:
        return math.sqrt(total)


@njit(parallel=True, cache=True)
def _lad_pairwise_symmetric(X, w_vec, L, p):
    n = X.shape[0]
    D = np.zeros((n, n))
    for a in prange(n):
        for b in range(a + 1, n):
            d = _lad_distance_core(X[a], X[b], w_vec, L, p)
            D[a, b] = d
            D[b, a] = d
    return D


@njit(parallel=True, cache=True)
def _lad_pairwise_full(X, Y, w_vec, L, p):
    nx = X.shape[0]
    ny = Y.shape[0]
    D = np.zeros((nx, ny))
    for a in prange(nx):
        for b in range(ny):
            D[a, b] = _lad_distance_core(X[a], Y[b], w_vec, L, p)
    return D


# ============================================================
# Public Python API
# ============================================================

def _prep(x):
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64))


def kad_local_scores(x, y, L: int, kernel: str = "equal", p: int = 1,
                      sigma: float | None = None, support: str = "diamond"):
    """Return (S, rho): per-t local KAD score and dampening ratio, NaN
    where t was skipped (x_t or y_t missing)."""
    x = _prep(x)
    y = _prep(y)
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same length")
    i_off, j_off, w_off = build_offsets(L, kernel, sigma, support)
    scores, rhos, r_vals = _kad_local_core(x, y, i_off, j_off, w_off, p)
    return scores, rhos


def kad_distance(x, y, L: int, kernel: str = "equal", p: int = 1,
                  sigma: float | None = None, support: str = "diamond") -> float:
    x = _prep(x)
    y = _prep(y)
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same length")
    i_off, j_off, w_off = build_offsets(L, kernel, sigma, support)
    return float(_kad_distance_core(x, y, i_off, j_off, w_off, p))


def kad_pairwise(X, Y=None, L: int = 7, kernel: str = "equal", p: int = 1,
                  sigma: float | None = None, support: str = "diamond"):
    """X: (n_x, m) array. Y: optional (n_y, m) array. Returns (n_x, n_y)
    (or (n_x, n_x) with zero diagonal when Y is None)."""
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    i_off, j_off, w_off = build_offsets(L, kernel, sigma, support)
    if Y is None:
        return _kad_pairwise_symmetric(X, i_off, j_off, w_off, p)
    Y = np.ascontiguousarray(np.asarray(Y, dtype=np.float64))
    return _kad_pairwise_full(X, Y, i_off, j_off, w_off, p)


def lad_distance(x, y, L: int, kernel: str = "equal", p: int = 1,
                  sigma: float | None = None) -> float:
    x = _prep(x)
    y = _prep(y)
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same length")
    w_vec = build_lad_weights(L, kernel, sigma)
    return float(_lad_distance_core(x, y, w_vec, int(L), p))


def lad_local_scores(x, y, L: int, kernel: str = "equal", p: int = 1,
                      sigma: float | None = None):
    x = _prep(x)
    y = _prep(y)
    w_vec = build_lad_weights(L, kernel, sigma)
    scores, rhos, r_vals = _lad_local_core(x, y, w_vec, int(L), p)
    return scores, rhos


def lad_pairwise(X, Y=None, L: int = 7, kernel: str = "equal", p: int = 1,
                  sigma: float | None = None):
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    w_vec = build_lad_weights(L, kernel, sigma)
    if Y is None:
        return _lad_pairwise_symmetric(X, w_vec, int(L), p)
    Y = np.ascontiguousarray(np.asarray(Y, dtype=np.float64))
    return _lad_pairwise_full(X, Y, w_vec, int(L), p)


# ============================================================
# Self-tests
# ============================================================

def _check(name, cond):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}")
    return cond


def _run_self_tests():
    rng = np.random.default_rng(0)
    n = 40
    all_ok = True

    # --- 1. L = 0 reproduces Manhattan / ED -------------------------
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    manhattan = np.sum(np.abs(x - y))
    euclid = np.sqrt(np.sum((x - y) ** 2))

    d_kad1_l0 = kad_distance(x, y, L=0, kernel="equal", p=1)
    d_kad2_l0 = kad_distance(x, y, L=0, kernel="equal", p=2)
    d_lad1_l0 = lad_distance(x, y, L=0, kernel="equal", p=1)
    d_lad2_l0 = lad_distance(x, y, L=0, kernel="equal", p=2)

    all_ok &= _check("KAD1(L=0) == Manhattan", np.isclose(d_kad1_l0, manhattan))
    all_ok &= _check("KAD2(L=0) == ED", np.isclose(d_kad2_l0, euclid))
    all_ok &= _check("LAD1(L=0) == Manhattan", np.isclose(d_lad1_l0, manhattan))
    all_ok &= _check("LAD2(L=0) == ED", np.isclose(d_lad2_l0, euclid))

    # --- 2. D(x,x) = 0 and symmetry, for all kernels ------------------
    for kernel in ("equal", "linear", "gaussian"):
        for p in (1, 2):
            dxx = kad_distance(x, x, L=5, kernel=kernel, p=p)
            all_ok &= _check(f"KAD D(x,x)=0 [{kernel},p={p}]",
                              np.isclose(dxx, 0.0, atol=1e-8))
            dxy = kad_distance(x, y, L=5, kernel=kernel, p=p)
            dyx = kad_distance(y, x, L=5, kernel=kernel, p=p)
            all_ok &= _check(f"KAD symmetry [{kernel},p={p}]",
                              np.isclose(dxy, dyx))
        dxx_lad = lad_distance(x, x, L=5, kernel=kernel, p=1)
        all_ok &= _check(f"LAD D(x,x)=0 [{kernel}]", np.isclose(dxx_lad, 0.0, atol=1e-8))
        dxy_lad = lad_distance(x, y, L=5, kernel=kernel, p=1)
        dyx_lad = lad_distance(y, x, L=5, kernel=kernel, p=1)
        all_ok &= _check(f"LAD symmetry [{kernel}]", np.isclose(dxy_lad, dyx_lad))

    # --- 3. Pairwise matrices symmetric with zero diagonal ------------
    X = rng.normal(size=(6, n))
    D = kad_pairwise(X, L=3, kernel="linear", p=1)
    all_ok &= _check("KAD pairwise symmetric", np.allclose(D, D.T))
    all_ok &= _check("KAD pairwise zero diag", np.allclose(np.diag(D), 0.0, atol=1e-8))
    D_lad = lad_pairwise(X, L=3, kernel="gaussian", p=1)
    all_ok &= _check("LAD pairwise symmetric", np.allclose(D_lad, D_lad.T))
    all_ok &= _check("LAD pairwise zero diag", np.allclose(np.diag(D_lad), 0.0, atol=1e-8))

    # --- 4. Proposition 2 (resistance to an isolated outlier) ----------
    n2 = 41
    t0 = 20
    M = 1e8
    x0 = rng.normal(size=n2) * 0.01
    for L, p in [(3, 1), (3, 2), (7, 1), (7, 2)]:
        y0 = x0.copy()
        y0[t0] += M
        S, rho = kad_local_scores(x0, y0, L=L, kernel="equal", p=p)
        expected_ratio = (2 * L + 1) / (L + 1) ** 2
        actual_ratio = S[t0] / (M ** p)
        all_ok &= _check(f"Prop2 S(t0)/M^p -> (2L+1)/(L+1)^2 [L={L},p={p}]",
                          abs(actual_ratio - expected_ratio) / expected_ratio < 1e-4)
        d_tt_neighbors = np.abs(x0 - y0) ** p
        ok_neighbors = True
        for t in range(n2):
            if 0 < abs(t - t0) <= L:
                ok_neighbors &= abs(S[t] - 2 * d_tt_neighbors[t]) < 1e-6
        all_ok &= _check(f"Prop2 S(t) -> 2*d_tt for 0<|t-t0|<=L [L={L},p={p}]", ok_neighbors)

    # --- 4b. Cross support: size 4L+1, symmetric, D(x,x)=0, L=0 = Manhattan
    i_c, j_c, _ = build_offsets(5, "equal", None, "cross")
    all_ok &= _check("cross support size 4L+1", i_c.shape[0] == 4 * 5 + 1)
    for p in (1, 2):
        all_ok &= _check(f"KAD cross D(x,x)=0 [p={p}]",
                          np.isclose(kad_distance(x, x, L=5, p=p, support="cross"), 0.0, atol=1e-8))
        all_ok &= _check(f"KAD cross symmetry [p={p}]",
                          np.isclose(kad_distance(x, y, L=5, p=p, support="cross"),
                                     kad_distance(y, x, L=5, p=p, support="cross")))
    all_ok &= _check("KAD cross L=0 == Manhattan",
                      np.isclose(kad_distance(x, y, L=0, p=1, support="cross"), manhattan))

    # --- 5. NaNs produce a finite distance -----------------------------
    x_nan = x.copy()
    y_nan = y.copy()
    x_nan[3] = np.nan
    y_nan[10] = np.nan
    x_nan[20] = np.nan
    for kernel in ("equal", "linear", "gaussian"):
        d = kad_distance(x_nan, y_nan, L=4, kernel=kernel, p=1)
        all_ok &= _check(f"KAD NaN -> finite distance [{kernel}]", np.isfinite(d))
    d_lad_nan = lad_distance(x_nan, y_nan, L=4, kernel="equal", p=1)
    all_ok &= _check("LAD NaN -> finite distance", np.isfinite(d_lad_nan))

    print()
    print("ALL TESTS PASSED" if all_ok else "SOME TESTS FAILED")
    return all_ok


if __name__ == "__main__":
    ok = _run_self_tests()
    import sys
    sys.exit(0 if ok else 1)
