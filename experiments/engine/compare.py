"""Row-by-row comparison of two result folders (one CSV per dataset, benchmark.py columns).

Compared per (measure, eps, seed_rep): tuned parameters, LOOCV accuracy, number of tied grid entries and test accuracy.
Timing columns and the engine's extra columns are ignored.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

KEY = ["measure", "eps", "seed_rep"]


def _same(a, b, tol=1e-12):
    if (a is None or (isinstance(a, float) and math.isnan(a))) and (b is None or (isinstance(b, float) and math.isnan(b))):
        return True
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return a == b


def compare_dirs(ref_dir, new_dir, datasets, measures=None):
    """Returns (n_rows_compared, list of difference strings). Missing files or rows count as differences."""
    diffs, n = [], 0
    for ds in datasets:
        fr, fn = Path(ref_dir) / f"{ds}.csv", Path(new_dir) / f"{ds}.csv"
        if not fr.exists() or not fn.exists():
            diffs.append(f"{ds}: missing {'reference' if not fr.exists() else 'new'} file")
            continue
        r, w = pd.read_csv(fr), pd.read_csv(fn)
        if measures is not None:
            r, w = r[r.measure.isin(measures)], w[w.measure.isin(measures)]
        m = r.merge(w, on=KEY, how="outer", suffixes=("_ref", "_new"), indicator=True)
        for row in m[m._merge != "both"].itertuples():
            diffs.append(f"{ds} {row.measure} eps={row.eps} rep={row.seed_rep}: only in {row._merge}")
        for row in m[m._merge == "both"].itertuples():
            n += 1
            tag = f"{ds} {row.measure} eps={row.eps} rep={row.seed_rep}"
            if json.loads(row.params_ref) != json.loads(row.params_new):
                diffs.append(f"{tag}: params {row.params_ref} vs {row.params_new}")
                continue
            for col in ("test_acc", "loocv_acc", "n_tied"):
                a, b = getattr(row, f"{col}_ref"), getattr(row, f"{col}_new")
                if not _same(a, b):
                    diffs.append(f"{tag}: {col} {a} vs {b}")
    return n, diffs
