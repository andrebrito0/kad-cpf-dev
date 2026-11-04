"""Check the official UCR 2018 archive and write the dataset lists used by the runs.

    unzip UCRArchive_2018.zip -d data/          # asks for the password published on the archive page
    python -m data.prepare_ucr                  # or: python -m data.prepare_ucr --root /path/to/UCRArchive_2018

Writes (all under data/):
    datasets_ucr128.txt              every dataset name, one per line (the scope128 list)
    shapes_ucr128.json               n_train, n_test, length, adjusted, n_dropped per dataset
    normalisation_ucr128.csv         share of series already z-normalised (|mean| < 0.01 and |sd - 1| < 0.01, sample sd,
                                     the criterion of the paper's v1 normalisation table)
    datasets_ucr128_raw.txt          datasets NOT normalised in every series: the scope of the raw sensitivity tier (C)

Reports problems instead of fixing them: a count different from 128, adjusted datasets that are not equal-length or still
contain NaN, and differences from aeon's list of the univariate archive.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from config import DATA_DIR, ROOT
from data.ucr import list_datasets, load_official


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DATA_DIR))
    a = ap.parse_args()

    names = list_datasets(a.root)
    print(f"{len(names)} datasets found under {a.root}")
    problems = []
    if len(names) != 128:
        problems.append(f"expected 128 datasets, found {len(names)}")
    try:
        from aeon.datasets.tsc_datasets import univariate
        ref = set(univariate)
        if ref - set(names):
            problems.append(f"in aeon's univariate list but not found: {sorted(ref - set(names))}")
        if set(names) - ref:
            problems.append(f"found but not in aeon's univariate list: {sorted(set(names) - ref)}")
    except Exception as e:                                      # aeon list not available: skip the cross-check
        print(f"  (aeon cross-check skipped: {e})")

    shapes, norm_rows = {}, []
    for n in names:
        Xtr, ytr, Xte, yte, info = load_official(n, a.root)
        n_nan = int(np.isnan(Xtr).any(axis=1).sum() + np.isnan(Xte).any(axis=1).sum())
        if n_nan:
            problems.append(f"{n}: {n_nan} series with NaN ({'adjusted' if info['adjusted'] else 'standard'} version)")
        shapes[n] = {"n_train": int(Xtr.shape[0]), "n_test": int(Xte.shape[0]), "length": int(Xtr.shape[1]),
                     "n_classes": int(len(np.unique(np.concatenate([ytr, yte])))),
                     "adjusted": bool(info["adjusted"]), "n_series_with_nan": n_nan}
        X = np.vstack([Xtr, Xte])
        X = X[~np.isnan(X).any(axis=1)]
        mu, sd = X.mean(1), X.std(1, ddof=1)
        ok = (np.abs(mu) < 0.01) & (np.abs(sd - 1) < 0.01)
        norm_rows.append(dict(dataset=n, n_series=len(X), length=X.shape[1], adjusted=info["adjusted"],
                              share_normalised=float(ok.mean()), already_normalised=bool(ok.all())))
        print(f"  {n:34s} {shapes[n]['n_train']:6d} {shapes[n]['n_test']:6d} {shapes[n]['length']:6d}"
              f"{'  adjusted' if info['adjusted'] else ''}", flush=True)

    d = ROOT / "data"
    (d / "datasets_ucr128.txt").write_text("\n".join(names) + "\n")
    (d / "shapes_ucr128.json").write_text(json.dumps(shapes, indent=2))
    norm = pd.DataFrame(norm_rows)
    norm.to_csv(d / "normalisation_ucr128.csv", index=False)
    raw = norm.loc[~norm.already_normalised, "dataset"].tolist()
    (d / "datasets_ucr128_raw.txt").write_text("\n".join(raw) + "\n")

    print(f"\nadjusted versions used: {sum(s['adjusted'] for s in shapes.values())}")
    print(f"already z-normalised in every series: {int(norm.already_normalised.sum())} of {len(norm)}; "
          f"raw tier scope: {len(raw)} datasets")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)
    print("\nOK")


if __name__ == "__main__":
    main()
