"""
measures.py -- registry of the distance measures of the paper with their tuning grids.

Policy: every baseline comes from an established Python library (aeon; scipy for the
smoothers of the strawman baselines). Only the proposed measure (KAD, kad.py) is
implemented from scratch.

Each entry in MEASURES maps a measure name to a dict:
  {
    "grid": [param_dict, ...]  OR  callable(length) -> [param_dict, ...]
    "tiebreak": Optional[callable(params) -> key]; among LOOCV ties the largest
                key wins (default: first grid entry)
                                    # a single-entry list means "no tuning";
                                    # a callable builds a length-dependent grid
    "pairwise": callable(X, Y, params, length) -> (n_x, n_y) ndarray
    "family": str                  # for tables / plots only
  }

X, Y are (n, m) float64 arrays of z-normalised series (m = series length).
`pairwise` receives Y=None for the LOOCV (train-vs-train) case and a
non-None Y for train-vs-test.

Window conventions (aeon): `window` is a fraction of the series length,
and window = (L + 0.5) / m gives a Sakoe-Chiba band of exactly +/- L points
(verified: create_bounding_matrix(m, m, window=L/m) has 2L+1 cells per row).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from aeon.distances import (
    euclidean_pairwise_distance,
    manhattan_pairwise_distance,
    dtw_pairwise_distance,
    msm_pairwise_distance,
    twe_pairwise_distance,
    erp_pairwise_distance,
    lcss_pairwise_distance,
    edr_pairwise_distance,
)

from kad import kad_pairwise


# ============================================================
# Helpers
# ============================================================

def _aeon3d(X):
    X = np.asarray(X, dtype=np.float64)
    return X.reshape(X.shape[0], 1, X.shape[1])


def _make_aeon_pairwise(fn, param_map=None, fixed=None, window_from_L=False,
                        sqrt=False):
    """Wrap an aeon *_pairwise_distance function.

    param_map:     {grid key -> aeon kwarg}
    fixed:         extra fixed kwargs
    window_from_L: if True, the grid key "L" (points) is converted to
                   aeon's fractional window = L / length (Sakoe-Chiba +/- L).
    sqrt:          take the square root of the result. aeon's DTW returns the
                   accumulated SQUARED cost; its root puts DTW on the scale of
                   ED (cDTW with L = 0 equals ED). Monotone, so 1-NN results
                   are unchanged, but distance magnitudes (synthetic study)
                   become comparable.
    """
    param_map = param_map or {}
    fixed = fixed or {}

    def _pw(X, Y, params, length):
        kwargs = dict(fixed)
        for our_key, aeon_key in param_map.items():
            if our_key in params:
                kwargs[aeon_key] = params[our_key]
        if window_from_L:
            L = params["L"] if "L" in params else kwargs.get("L", 0)
            kwargs.pop("L", None)
            # aeon truncates window * m to an int; L / m alone loses one cell of
            # band when the float product lands just below L (e.g. m = 570, L = 21)
            kwargs["window"] = (min(L, length - 1) + 0.5) / length
        D = fn(_aeon3d(X), _aeon3d(Y) if Y is not None else None, **kwargs)
        return np.sqrt(np.maximum(D, 0.0)) if sqrt else D
    return _pw


def _grid(**kwargs):
    """Cartesian product of kwargs (each a list) -> list of dicts."""
    keys = list(kwargs.keys())
    combos = list(itertools.product(*[kwargs[k] for k in keys]))
    return [dict(zip(keys, c)) for c in combos]


# ============================================================
# Window / L grids
# ============================================================

# Absolute L values always tried, plus length-relative ones (fraction of m),
# mirroring the fractional window grid of DTW. L is capped at KAD_MAX_L
# (cost O(n L^2)) and at length // 4. The same grid is shared by KAD and the
# L-matched constrained DTW (cDTW-L), so the two see identical neighbourhoods.
KAD_ABS_L = [0, 1, 2, 3, 5, 7]
KAD_REL_L = [0.02, 0.05, 0.10]
KAD_MAX_L = 15

def l_grid(length: int, max_L: int = None):
    max_L = KAD_MAX_L if max_L is None else max_L
    cap = min(max_L, max(0, length // 4))
    Ls = set(KAD_ABS_L) | {int(round(f * length)) for f in KAD_REL_L}
    if any(L > cap for L in Ls):
        Ls.add(cap)          # relative L beyond the cap -> use the cap itself
    return sorted(L for L in Ls if L <= cap)


def _kad_grid_L(length):
    """L only, equal kernel, diamond support: the grid of the tuned KAD1 and KAD2 of the paper."""
    return [{"L": L, "kernel": "equal", "support": "diamond"} for L in l_grid(length)]


def _cdtw_grid(length):
    return [{"L": L} for L in l_grid(length)]


def _tiebreak_window(params):
    """Among LOOCV ties prefer the largest L, then the equal kernel, then the
    diamond support (the configuration covered by Proposition 2)."""
    return (params.get("L", 0),
            params.get("kernel", "equal") == "equal",
            params.get("support", "diamond") == "diamond")


def _kad_pw_factory(p, fixed_L=None):
    """KAD with the equal kernel and the diamond support (the setting of the paper); L is fixed or read from the grid."""
    def _pw(X, Y, params, length):
        L = fixed_L if fixed_L is not None else params["L"]
        L = min(L, length // 4) if L > 0 else 0
        return kad_pairwise(X, Y, L=L, kernel="equal", p=p, support="diamond")
    return _pw


# ============================================================
# Strawman baselines: ED after a moving-window smoother
# ============================================================

def smooth(X, L, how):
    """Centred moving median / mean over 2L + 1 points along each row of X (n, m); at the ends the window
    shrinks to the points that exist, as MATLAB's movmedian / movmean do by default (the editor's
    strawman, SAP amendment 01, section 3). L = 0 returns X unchanged, so the strawman equals ED."""
    X = np.asarray(X, dtype=np.float64)
    if L <= 0:
        return X
    r = pd.DataFrame(X.T).rolling(window=2 * L + 1, center=True, min_periods=1)
    if how == "median":
        return np.ascontiguousarray(r.median().to_numpy().T)
    if how == "mean":
        return np.ascontiguousarray(r.mean().to_numpy().T)
    raise ValueError(f"unknown smoother: {how!r}")


def _straw_pw_factory(how):
    """ED(smooth(A), smooth(B)); L tuned on KAD's grid, capped at length // 4 like KAD."""
    ed = _make_aeon_pairwise(euclidean_pairwise_distance)

    def _pw(X, Y, params, length):
        L = min(int(params["L"]), length // 4) if params["L"] > 0 else 0
        Xs = smooth(X, L, how)
        Ys = None if Y is None else smooth(Y, L, how)
        return ed(Xs, Ys, {}, length)
    return _pw


# ============================================================
# Measure registry
# ============================================================

DTW_WINDOWS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20]

MEASURES = {
    # ---- lock-step -------------------------------------------------------
    "ED": {
        "family": "lock-step",
        "grid": [{}],
        "pairwise": _make_aeon_pairwise(euclidean_pairwise_distance),
    },
    "Manhattan": {
        "family": "lock-step",
        "grid": [{}],
        "pairwise": _make_aeon_pairwise(manhattan_pairwise_distance),
    },
    # ---- elastic ---------------------------------------------------------
    "DTW": {   # cDTW with the window tuned over 0-20 % of the length
        "family": "elastic",
        "grid": _grid(window=DTW_WINDOWS),
        "pairwise": _make_aeon_pairwise(dtw_pairwise_distance, {"window": "window"},
                                        sqrt=True),
    },
    "cDTW-L": {   # Sakoe-Chiba band of +/- L points, L tuned on KAD's own grid
        "family": "elastic",
        "grid": _cdtw_grid,
        "tiebreak": _tiebreak_window,
        "pairwise": _make_aeon_pairwise(dtw_pairwise_distance, window_from_L=True,
                                        sqrt=True),
    },
    "cDTW-L7": {   # +/- 7 points; the cDTW of the scenarios (Sections 6.1-6.3), not tuned
        "family": "elastic",
        "in_default": False,
        "grid": [{}],
        "pairwise": _make_aeon_pairwise(dtw_pairwise_distance, fixed={"L": 7},
                                        window_from_L=True, sqrt=True),
    },
    "MSM": {
        "family": "elastic",
        "grid": _grid(c=[0.01, 0.1, 1, 10, 100]),
        "pairwise": _make_aeon_pairwise(msm_pairwise_distance, {"c": "c"}),
    },
    "TWE": {
        "family": "elastic",
        "grid": _grid(nu=[1e-4, 1e-3, 1e-2, 1e-1, 1], lmbda=[0, 0.25, 0.5, 1]),
        "pairwise": _make_aeon_pairwise(twe_pairwise_distance,
                                        {"nu": "nu", "lmbda": "lmbda"}),
    },
    "ERP": {
        "family": "elastic",
        "grid": _grid(g=[0.0, 0.1, 0.25, 0.5, 1.0], window=[0.05, 0.1, 0.2]),
        "pairwise": _make_aeon_pairwise(erp_pairwise_distance,
                                        {"g": "g", "window": "window"}),
    },
    # ---- threshold / edit-based ---------------------------------------
    "LCSS": {
        "family": "edit",
        "grid": _grid(epsilon=[0.1, 0.25, 0.5, 1.0], window=[0.05, 0.1, 0.2]),
        "pairwise": _make_aeon_pairwise(lcss_pairwise_distance,
                                        {"epsilon": "epsilon", "window": "window"}),
    },
    "EDR": {
        "family": "edit",
        "grid": _grid(epsilon=[0.1, 0.25, 0.5, 1.0], window=[0.05, 0.1, 0.2]),
        "pairwise": _make_aeon_pairwise(edr_pairwise_distance,
                                        {"epsilon": "epsilon", "window": "window"}),
    },
    # ---- proposed (implemented in kad.py) ------------------------------
    "KAD1": {   # tuned: L only, equal kernel, diamond support
        "family": "proposed",
        "grid": _kad_grid_L,
        "tiebreak": _tiebreak_window,
        "pairwise": _kad_pw_factory(p=1),
    },
    "KAD2": {   # tuned: L only, equal kernel, diamond support
        "family": "proposed",
        "grid": _kad_grid_L,
        "tiebreak": _tiebreak_window,
        "pairwise": _kad_pw_factory(p=2),
    },
    # ---- strawman baselines (SAP amendment 01): ED on smoothed series, L tuned as for KAD
    "StrawMed": {
        "family": "strawman",
        "grid": _cdtw_grid,
        "tiebreak": _tiebreak_window,
        "pairwise": _straw_pw_factory("median"),
    },
    "StrawMean": {
        "family": "strawman",
        "grid": _cdtw_grid,
        "tiebreak": _tiebreak_window,
        "pairwise": _straw_pw_factory("mean"),
    },
    # ---- fixed window L = 7 (the setting of Proposition 1): nothing to tune; run separately, not in the default queue
    "KAD1-L7": {
        "family": "proposed", "in_default": False, "grid": [{}],
        "pairwise": _kad_pw_factory(p=1, fixed_L=7),
    },
    "KAD2-L7": {
        "family": "proposed", "in_default": False, "grid": [{}],
        "pairwise": _kad_pw_factory(p=2, fixed_L=7),
    },
}


def resolve_grid(spec, X_train, length):
    """Return the concrete list of parameter dicts for this dataset."""
    g = spec["grid"]
    if isinstance(g, str) and g == "from_train":
        return spec["grid_fn"](X_train)
    if callable(g):
        return g(length)
    return g


def get_measure_names():
    """Measures run by default (entries with in_default=False, i.e. the fixed-window versions
    KAD1-L7, KAD2-L7 and cDTW-L7, are requested with --measures)."""
    return [m for m, spec in MEASURES.items() if spec.get("in_default", True)]
