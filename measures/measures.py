"""
measures.py -- registry of all distance measures with their tuning grids.

Policy: every baseline comes from an established Python library (aeon,
scipy). Only the proposed measures (KAD / LAD, kad.py) are
implemented from scratch.

Each entry in MEASURES maps a measure name to a dict:
  {
    "grid": [param_dict, ...]  OR  callable(length) -> [param_dict, ...]
    "tiebreak": Optional[callable(params) -> key]; among LOOCV ties the largest
                key wins (default: first grid entry)
                                    # a single-entry list means "no tuning";
                                    # a callable builds a length-dependent grid
    "pairwise": callable(X, Y, params, length) -> (n_x, n_y) ndarray
    "preprocess": Optional[callable(train, test) -> (train, test)]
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
import math

import numpy as np
from scipy.ndimage import median_filter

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

from kad import kad_pairwise, lad_pairwise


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
        if "frac" in kwargs:                       # fixed length-relative band
            kwargs["L"] = frac_L(length, kwargs.pop("frac"))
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
# Hampel pre-filter (rolling median / MAD via scipy.ndimage)
# ============================================================

def hampel_filter_rows(X, half_width: int = 5, n_sigmas: float = 3.0):
    """Row-wise Hampel filter: points more than n_sigmas * 1.4826 * MAD from
    the rolling median (window 2*half_width+1, edges reflected) are replaced
    by that median. Rolling statistics from scipy.ndimage.median_filter."""
    X = np.asarray(X, dtype=np.float64)
    size = (1, 2 * half_width + 1)
    med = median_filter(X, size=size, mode="reflect")
    mad = median_filter(np.abs(X - med), size=size, mode="reflect")
    thr = n_sigmas * 1.4826 * mad
    out = np.where(np.abs(X - med) > thr, med, X)
    return out


def hampel_preprocess(train, test):
    return hampel_filter_rows(train), hampel_filter_rows(test)


# ============================================================
# Window / L grids
# ============================================================

# Absolute L values always tried, plus length-relative ones (fraction of m),
# mirroring the fractional window grid of DTW. L is capped at KAD_MAX_L
# (cost O(n L^2)) and at length // 4. The same grid is shared by KAD, LAD and
# the L-matched constrained DTW, so the three see identical neighbourhoods.
KAD_ABS_L = [0, 1, 2, 3, 5, 7]
KAD_REL_L = [0.02, 0.05, 0.10]
KAD_MAX_L = 15
KAD_KERNELS = ["equal", "linear", "gaussian"]
KAD_SUPPORTS = ["diamond", "cross"]


def l_grid(length: int, max_L: int = None):
    max_L = KAD_MAX_L if max_L is None else max_L
    cap = min(max_L, max(0, length // 4))
    Ls = set(KAD_ABS_L) | {int(round(f * length)) for f in KAD_REL_L}
    if any(L > cap for L in Ls):
        Ls.add(cap)          # relative L beyond the cap -> use the cap itself
    return sorted(L for L in Ls if L <= cap)


def _kad_grid(length):
    """L x kernel x support (KAD). At L = 0 kernel and support are irrelevant."""
    out = []
    for L in l_grid(length):
        if L == 0:
            out.append({"L": 0, "kernel": "equal", "support": "diamond"})
        else:
            out.extend({"L": L, "kernel": k, "support": sup}
                       for sup in KAD_SUPPORTS for k in KAD_KERNELS)
    return out


def _kad_grid_L(length):
    """L only, equal kernel, diamond support: the grid of the tuned KAD1 and KAD2 of the paper."""
    return [{"L": L, "kernel": "equal", "support": "diamond"} for L in l_grid(length)]


def _kad_grid_support(support):
    """L x kernel with the support fixed (diamond-only or cross-only tuning)."""
    def _g(length):
        out = []
        for L in l_grid(length):
            if L == 0:
                out.append({"L": 0, "kernel": "equal", "support": support})
            else:
                out.extend({"L": L, "kernel": k, "support": support} for k in KAD_KERNELS)
        return out
    return _g


def _lad_grid(length):
    """L x kernel (LAD reads only the centre row/column; no support choice)."""
    out = []
    for L in l_grid(length):
        if L == 0:
            out.append({"L": 0, "kernel": "equal"})
        else:
            out.extend({"L": L, "kernel": k} for k in KAD_KERNELS)
    return out


def _cdtw_grid(length):
    return [{"L": L} for L in l_grid(length)]


# Fixed, length-relative windows (no tuning): L = round(frac * m), at least
# FIXED_MIN_L (default 7),
# capped at FIXED_MAX_L to bound the O(m L^2) cost of the diamond support.
# Override with the environment variable KAD_FIXED_MAX_L (benchmark.py sets it
# from --fixed-max-L before starting the workers).
import os as _os
FIXED_FRACS = [0.025, 0.05]
FIXED_MAX_L = int(_os.environ.get("KAD_FIXED_MAX_L", "50"))
FIXED_MIN_L = int(_os.environ.get("KAD_FIXED_MIN_L", "7"))   # the setting of Proposition 2


def frac_L(length, frac):
    """L = round(frac * m), at least FIXED_MIN_L, at most FIXED_MAX_L and m // 4."""
    L = max(FIXED_MIN_L, round(frac * length))
    return int(max(1, min(L, FIXED_MAX_L, length // 4)))


def _tiebreak_window(params):
    """Among LOOCV ties prefer the largest L, then the equal kernel, then the
    diamond support (the configuration covered by Proposition 2)."""
    return (params.get("L", 0),
            params.get("kernel", "equal") == "equal",
            params.get("support", "diamond") == "diamond")


def _kad_pw_factory(p, fixed_L=None, fixed_kernel=None, fixed_support=None,
                    fixed_frac=None):
    def _pw(X, Y, params, length):
        if fixed_frac is not None:
            L = frac_L(length, fixed_frac)
        else:
            L = fixed_L if fixed_L is not None else params["L"]
        kernel = fixed_kernel if fixed_kernel is not None else params["kernel"]
        support = (fixed_support if fixed_support is not None
                   else params.get("support", "diamond"))
        L = min(L, length // 4) if L > 0 else 0
        if L == 0:
            kernel = "equal"
        return kad_pairwise(X, Y, L=L, kernel=kernel, p=p, support=support)
    return _pw


def _lad_pw_factory(p, fixed_L=None, fixed_kernel=None, fixed_frac=None):
    def _pw(X, Y, params, length):
        if fixed_frac is not None:
            L = frac_L(length, fixed_frac)
        else:
            L = fixed_L if fixed_L is not None else params["L"]
        kernel = fixed_kernel if fixed_kernel is not None else params["kernel"]
        L = min(L, length // 4) if L > 0 else 0
        if L == 0:
            kernel = "equal"
        return lad_pairwise(X, Y, L=L, kernel=kernel, p=p)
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
    "Hampel+ED": {
        "family": "pre-filter",
        "grid": [{}],
        "pairwise": _make_aeon_pairwise(euclidean_pairwise_distance),
        "preprocess": hampel_preprocess,
    },
    "Hampel+Manhattan": {
        "family": "pre-filter",
        "grid": [{}],
        "pairwise": _make_aeon_pairwise(manhattan_pairwise_distance),
        "preprocess": hampel_preprocess,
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
    "cDTW-2.5%": {   # Sakoe-Chiba band of +/- L points, L = 2.5 % of m (as KAD1-2.5%)
        "family": "elastic",
        "grid": [{}],
        "pairwise": _make_aeon_pairwise(dtw_pairwise_distance, fixed={"frac": 0.025},
                                        window_from_L=True, sqrt=True),
    },
    "cDTW-5%": {
        "family": "elastic",
        "grid": [{}],
        "pairwise": _make_aeon_pairwise(dtw_pairwise_distance, fixed={"frac": 0.05},
                                        window_from_L=True, sqrt=True),
    },
    "cDTW-L7": {   # +/- 7 points; used by the synthetic study (n = 300), not in the UCR run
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
    "KAD1-2.5%": {   # L = 2.5 % of the series length, equal kernel, diamond
        "family": "proposed",
        "grid": [{}],
        "pairwise": _kad_pw_factory(p=1, fixed_kernel="equal", fixed_support="diamond",
                                    fixed_frac=0.025),
    },
    "KAD1-5%": {   # L = 5 % of the series length, equal kernel, diamond
        "family": "proposed",
        "grid": [{}],
        "pairwise": _kad_pw_factory(p=1, fixed_kernel="equal", fixed_support="diamond",
                                    fixed_frac=0.05),
    },
    "KAD2-2.5%": {   # L = 2.5 % of the series length, equal kernel, diamond
        "family": "proposed",
        "grid": [{}],
        "pairwise": _kad_pw_factory(p=2, fixed_kernel="equal", fixed_support="diamond",
                                    fixed_frac=0.025),
    },
    "KAD2-5%": {   # L = 5 % of the series length, equal kernel, diamond
        "family": "proposed",
        "grid": [{}],
        "pairwise": _kad_pw_factory(p=2, fixed_kernel="equal", fixed_support="diamond",
                                    fixed_frac=0.05),
    },
    # ---- clean 1-NN / timing study (clean_timing_s26): diamond vs cross ------
    # all in_default=False: they do not change the default queue; request them
    # with --measures (or timing_clean.py)
    "KAD1-L7": {   # Proposition 2 setting: L = 7, equal kernel, diamond
        "family": "proposed", "in_default": False, "grid": [{}],
        "pairwise": _kad_pw_factory(p=1, fixed_L=7, fixed_kernel="equal", fixed_support="diamond"),
    },
    "KAD1-L7-cross": {
        "family": "proposed", "in_default": False, "grid": [{}],
        "pairwise": _kad_pw_factory(p=1, fixed_L=7, fixed_kernel="equal", fixed_support="cross"),
    },
    "KAD1-5%-cross": {   # L = 5 % of the series length, equal kernel, cross
        "family": "proposed", "in_default": False, "grid": [{}],
        "pairwise": _kad_pw_factory(p=1, fixed_kernel="equal", fixed_support="cross",
                                    fixed_frac=0.05),
    },
    "KAD1-tuned-diamond": {   # L x kernel tuned, support fixed to diamond
        "family": "proposed", "in_default": False,
        "grid": _kad_grid_support("diamond"), "tiebreak": _tiebreak_window,
        "pairwise": _kad_pw_factory(p=1),
    },
    "KAD1-tuned-cross": {     # L x kernel tuned, support fixed to cross
        "family": "proposed", "in_default": False,
        "grid": _kad_grid_support("cross"), "tiebreak": _tiebreak_window,
        "pairwise": _kad_pw_factory(p=1),
    },
    "KAD2-L7": {
        "family": "proposed", "in_default": False, "grid": [{}],
        "pairwise": _kad_pw_factory(p=2, fixed_L=7, fixed_kernel="equal", fixed_support="diamond"),
    },
    "KAD1-L0": {   # sanity check: must equal Manhattan
        "family": "sanity",
        "grid": [{}],
        "pairwise": _kad_pw_factory(p=1, fixed_L=0, fixed_kernel="equal"),
    },
    "KAD2-L0": {   # sanity check: must equal ED
        "family": "sanity",
        "grid": [{}],
        "pairwise": _kad_pw_factory(p=2, fixed_L=0, fixed_kernel="equal"),
    },
    "LAD1": {
        "family": "proposed",
        "grid": _lad_grid,
        "tiebreak": _tiebreak_window,
        "pairwise": _lad_pw_factory(p=1),
    },
    "LAD1-2.5%": {
        "family": "proposed",
        "grid": [{}],
        "pairwise": _lad_pw_factory(p=1, fixed_kernel="equal", fixed_frac=0.025),
    },
    "LAD1-5%": {
        "family": "proposed",
        "grid": [{}],
        "pairwise": _lad_pw_factory(p=1, fixed_kernel="equal", fixed_frac=0.05),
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
    """Measures run by default (entries with in_default=False, e.g. cDTW-L7 for
    the synthetic study, can still be requested with --measures)."""
    return [m for m, spec in MEASURES.items() if spec.get("in_default", True)]
