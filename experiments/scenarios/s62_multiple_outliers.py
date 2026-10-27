"""
s62_multiple_outliers.py -- a fraction eps of 6-sd spikes (scenario U2).

Section 6.2 (table tab:scenario-multipoint) of the paper. Class labels play the role of the generating process: two series of the same class are "the same process",
a series of another class is a "different process". The function works on arrays (X, y) of one dataset, a measure battery
(common_ucr.build_battery), the boundary margin B and an rng, and returns a long data frame; it does not know about files or datasets.
Per pair, a fraction eps of the points of y receives +/- 6 sd(y) spikes at interior indices; the result is the relative inflation (D_eps - D_0) / D_0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.scenarios.common_ucr import (N_PAIRS, MAG, EPS_GRID, _classes, sample_same_pair, add_spikes, n_spikes, dist_row, safe_rel)


def run_u2(X, y, battery, B, rng, n_pairs=N_PAIRS, eps_grid=EPS_GRID, distinct=False):
    """Per pair: a fraction eps of y's points gets +/- 6 sd(y) spikes at
    interior indices. Returns relative inflation (D_eps - D_0) / D_0."""
    length = X.shape[1]
    classes = _classes(y)
    seen = set() if distinct else None
    rows = []
    for pair in range(n_pairs):
        i, j = sample_same_pair(y, rng, classes, seen)
        x, y0 = X[i], X[j]
        Ys, ks = [], []
        for eps in eps_grid:
            yc, idx = add_spikes(y0, rng, n_spikes(eps, length), B, MAG)
            Ys.append(yc)
            ks.append(len(idx))
        d0 = dist_row(x, y0, battery, length)
        d = dist_row(x, np.vstack(Ys), battery, length)
        for m in battery:
            base = float(d0[m.name][0])
            for eps, k, dm in zip(eps_grid, ks, d[m.name]):
                rows.append((pair, i, j, eps, k, m.name, float(dm), base,
                             float(dm) - base))
    df = pd.DataFrame(rows, columns=["pair", "i", "j", "eps", "k_spikes", "measure",
                                     "d", "d_clean", "delta"])
    df["rel_infl"] = safe_rel(df.delta, df.d_clean)
    return df
