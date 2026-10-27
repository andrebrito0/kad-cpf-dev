"""Kernel Attraction Distance (KAD) and Local Attractor Distance (LAD).

The public entry point is :func:`kad_distance`. The numba implementation lives in ``kad/kad.py``.
"""
from .kad import (  # noqa: F401
    build_lad_weights,
    build_offsets,
    kad_local_scores,
    kad_pairwise,
    lad_distance,
    lad_local_scores,
    lad_pairwise,
)
from . import kad as _impl


def kad_distance(x, y, L=7, p=1, kernel="equal", support="diamond", sigma=None):
    """KAD between two equal-length series (NaN marks a missing observation).

    L        window half-width (L = 0 gives Manhattan for p = 1 and the Euclidean distance for p = 2)
    p        1 (absolute base, KAD1) or 2 (squared base, KAD2); the distance is (sum_t S(t)) ** (1 / p)
    kernel   "equal", "linear" or "gaussian" (sigma defaults to L / 2)
    support  "diamond" (the setting of the resistance proposition) or "cross"
    """
    return _impl.kad_distance(x, y, L=L, kernel=kernel, p=p, sigma=sigma, support=support)


__all__ = ["kad_distance", "kad_pairwise", "lad_distance", "lad_pairwise", "kad_local_scores", "lad_local_scores"]
