"""
s61_single_outlier.py -- single-outlier growth (scenario U1).

Section 6.1 (table tab:scenario-single-ratio) of the paper. Class labels play the role of the generating process: two series of the same class are "the same process",
a series of another class is a "different process". The function works on arrays (X, y) of one dataset, a measure battery
(common_ucr.build_battery), the boundary margin B and an rng, and returns a long data frame; it does not know about files or datasets.
Per pair one interior index and sign are fixed; a spike of a * sd(y) is injected for 20 random magnitudes a ~ U(0, 16) (for the slope)
and for a in {0, 4, 8, 16} (for the table). ``fit_slopes`` is the least-squares slope of the distance increase on the spike size over a >= 8.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.scenarios.common_ucr import (N_PAIRS, _classes, sample_same_pair, sd_of, dist_row, safe_rel)

A_GRID = [0.0, 4.0, 8.0, 16.0]
A_MAX = 16.0
N_DRAWS = 20
A_MIN_FIT = 8.0


def run_u1(X, y, battery, B, rng, n_pairs=N_PAIRS, distinct=False):
    """Per pair: one interior index and sign; spike a * sd(y) for 20 random
    magnitudes a ~ U(0, 16) ("draw", for the slope) and for a in {0, 4, 8, 16}
    ("grid", for the table). Returns one row per (pair, kind, a, measure)."""
    length = X.shape[1]
    classes = _classes(y)
    seen = set() if distinct else None
    rows = []
    for pair in range(n_pairs):
        i, j = sample_same_pair(y, rng, classes, seen)
        x, y0 = X[i], X[j]
        sd0 = sd_of(y0)
        pos = int(rng.integers(B, length - B))
        sgn = float(rng.choice([-1.0, 1.0]))
        d0 = dist_row(x, y0, battery, length)
        for kind, a_vals in (("draw", rng.uniform(0.0, A_MAX, N_DRAWS)), ("grid", A_GRID)):
            a_vals = np.asarray(a_vals, dtype=float)
            Ys = np.repeat(y0[None, :], len(a_vals), axis=0)
            Ys[:, pos] += sgn * a_vals * sd0
            d = dist_row(x, Ys, battery, length)
            for m in battery:
                base = float(d0[m.name][0])
                for a, dm in zip(a_vals, d[m.name]):
                    rows.append((pair, i, j, pos, kind, a, a * sd0, m.name,
                                 float(dm), base, float(dm) - base))
    df = pd.DataFrame(rows, columns=["pair", "i", "j", "pos", "kind", "a", "M_abs",
                                     "measure", "d", "d_clean", "delta"])
    df["rel_d"] = safe_rel(df.delta, df.d_clean)
    return df


def fit_slopes(u1, m_min=A_MIN_FIT):
    """OLS slope of Delta-D on M = a * sd(y) over a >= m_min, per (pair, measure),
    on the random-magnitude draws."""
    sub = u1[(u1.kind == "draw") & (u1.a >= m_min)]
    out = []
    for (pair, m), g in sub.groupby(["pair", "measure"]):
        if len(g) >= 3:
            out.append((pair, m, float(np.polyfit(g.M_abs, g.delta, 1)[0])))
    return pd.DataFrame(out, columns=["pair", "measure", "slope"])
