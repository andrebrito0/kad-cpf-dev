"""
s63_nn_preservation.py -- nearest-neighbour ordering preservation (scenario U3).

Section 6.3 (table tab:scenario-nn) of the paper. Class labels play the role of the generating process: two series of the same class are "the same process",
a series of another class is a "different process". The function works on arrays (X, y) of one dataset, a measure battery
(common_ucr.build_battery), the boundary margin B and an rng, and returns a long data frame; it does not know about files or datasets.
Triplets (anchor, positive, negative); the positive is contaminated at each eps and the output records whether D(a, p) < D(a, q) still holds,
under two filters on the clean ordering (joint over all measures, and per measure).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.scenarios.common_ucr import (N_PAIRS, MAG, EPS_GRID, MAX_TRIPLET_DRAWS, _classes, sample_triplet, add_spikes, n_spikes, dist_row)


def run_u3(X, y, battery, B, rng, n_keep=N_PAIRS, max_draws=MAX_TRIPLET_DRAWS,
           eps_grid=EPS_GRID, distinct=False):
    """Triplets (anchor a, positive p, negative q). The positive p is
    contaminated at each eps and we record whether D(a, p) < D(a, q) holds.

    Two filters on the clean ordering D(a, p) < D(a, q):
      joint        the ordering holds for every measure (first n_keep such triplets)
      per-measure  the ordering holds for that measure (first n_keep such
                   triplets for each measure, from the same pool of draws)
    Draws stop at max_draws, or earlier once the joint filter and every
    per-measure filter have n_keep triplets.
    Returns (rows, info); rows has one line per (triplet, eps, measure) for the
    triplets that enter at least one filter."""
    length = X.shape[1]
    classes = _classes(y)
    names = [m.name for m in battery]
    pool = []                                   # (a, p, q, ok-per-measure dict)
    n_ok = {n: 0 for n in names}
    n_joint = 0
    draws = 0
    seen = set() if distinct else None
    while draws < max_draws:
        draws += 1
        a, p, q = sample_triplet(y, rng, classes, seen)
        d = dist_row(X[a], np.vstack([X[p], X[q]]), battery, length)
        ok = {n: bool(d[n][0] < d[n][1]) for n in names}
        pool.append((a, p, q, ok))
        for n in names:
            n_ok[n] += ok[n]
        n_joint += all(ok.values())
        if n_joint >= n_keep and min(n_ok.values()) >= n_keep:
            break

    # first n_keep triplets of each filter
    joint_ids = [t for t, (_, _, _, ok) in enumerate(pool) if all(ok.values())][:n_keep]
    perm_ids = {n: [t for t, (_, _, _, ok) in enumerate(pool) if ok[n]][:n_keep]
                for n in names}
    use = sorted(set(joint_ids) | {t for v in perm_ids.values() for t in v})
    joint_set = set(joint_ids)
    perm_set = {n: set(v) for n, v in perm_ids.items()}

    rows = []
    for t in use:
        a, p, q, ok = pool[t]
        Ps = np.vstack([add_spikes(X[p], rng, n_spikes(e, length), B, MAG)[0]
                        for e in eps_grid])
        d_apc = dist_row(X[a], Ps, battery, length)
        d_aq = dist_row(X[a], X[q][None, :], battery, length)
        for n in names:
            for e, dm in zip(eps_grid, d_apc[n]):
                rows.append((t, a, p, q, e, n, float(dm), float(d_aq[n][0]),
                             float(dm < d_aq[n][0]), t in joint_set,
                             t in perm_set[n]))
    df = pd.DataFrame(rows, columns=["triplet", "a", "p", "q", "eps", "measure", "d_ap",
                                     "d_aq", "preserved", "in_joint", "in_permeasure"])
    info = {"draws": draws, "n_joint": len(joint_ids),
            **{f"n_perm_{n}": len(perm_ids[n]) for n in names}}
    return df, info


# ------------------------------------------------------------------ fits
