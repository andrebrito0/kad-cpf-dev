#!/usr/bin/env python3
"""
benchmark.py -- 1-NN classification benchmark of time series distance
measures on the UCR archive, supporting the KAD paper.

Usage:
    python benchmark.py --datasets ItalyPowerDemand ECG200 --eps 0 0.1
    python benchmark.py --list
    python benchmark.py                      # full univariate_equal_length queue

Contamination protocol (one configuration per run; results go to
results/benchmark/<regime>_<contam>_mag<mag>/ unless --out is given):
    --regime test   only test series are contaminated (clean reference set)
    --regime both   train and test series are contaminated
    --contam spike  round(eps*m) isolated additive spikes per series
    --contam burst  the same number of points, grouped in bursts of
                    --burst-len consecutive indices (one shared sign per burst)
Missing values: only complete series are used. A UCR series with any NaN is
dropped (the rest of its dataset is kept); nothing is interpolated.
    --mag           spike size in units of the series' own sd
    --n-seeds       independent contamination draws per (dataset, eps);
                    results are averaged over them in analyse.py
Hyperparameters are always tuned by LOOCV 1-NN on the CLEAN training split,
once per dataset, and reused for every eps / seed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from config import DATA_DIR as DATA_DIR_DEFAULT, RESULTS_DIR    # noqa: E402

RESULTS_DIR_DEFAULT = RESULTS_DIR / "benchmark"


# ============================================================
# Dataset loading / shape scanning
# ============================================================

def _load_split(name, split, data_dir):
    from aeon.datasets import load_classification
    X, y = load_classification(name, split=split, extract_path=str(data_dir))
    return X, y


def load_dataset(name, data_dir):
    """Return (X_train, y_train, X_test, y_test) as 2D float arrays (n, m),
    or None if the dataset has unequal-length series.
    Series containing any missing value are dropped individually (no
    interpolation); the dataset is skipped only if a split ends up empty.

    Data source: if data_dir holds the official UCR 2018 archive (.tsv files,
    data/ucr.py), that is used, with the archive's adjusted version for the
    variable-length / missing-value datasets (SAP amendment 01). Otherwise the
    aeon .ts files (timeseriesclassification.com), as for the paper's results."""
    from data.ucr import is_official_layout, load_official
    if is_official_layout(name, data_dir):
        Xtr2, ytr, Xte2, yte, _ = load_official(name, data_dir)
        return _drop_incomplete(name, Xtr2, np.asarray(ytr), Xte2, np.asarray(yte))
    try:
        Xtr, ytr = _load_split(name, "train", data_dir)
        Xte, yte = _load_split(name, "test", data_dir)
    except Exception as e:
        print(f"  [skip] {name}: failed to load ({e})", file=sys.stderr)
        return None

    def _to2d(X):
        if isinstance(X, list):
            return None  # unequal length
        X = np.asarray(X)
        if X.ndim == 3:
            if X.shape[1] != 1:
                return None
            X = X[:, 0, :]
        return X.astype(np.float64)

    Xtr2 = _to2d(Xtr)
    Xte2 = _to2d(Xte)
    if Xtr2 is None or Xte2 is None:
        return None
    if Xtr2.shape[1] != Xte2.shape[1]:
        return None
    return _drop_incomplete(name, Xtr2, np.asarray(ytr), Xte2, np.asarray(yte))


def _drop_incomplete(name, Xtr2, ytr, Xte2, yte):
    """Drop series with any missing value (none with the adjusted UCR data)."""
    keep_tr = ~np.isnan(Xtr2).any(axis=1)
    keep_te = ~np.isnan(Xte2).any(axis=1)
    n_drop = int((~keep_tr).sum() + (~keep_te).sum())
    if n_drop:
        print(f"  [{name}] dropped {int((~keep_tr).sum())} train / "
              f"{int((~keep_te).sum())} test series with missing values", file=sys.stderr)
    Xtr2, ytr = Xtr2[keep_tr], ytr[keep_tr]
    Xte2, yte = Xte2[keep_te], yte[keep_te]
    if Xtr2.shape[0] < 2 or Xte2.shape[0] < 1:
        return None
    return Xtr2, ytr, Xte2, yte


def scan_shapes(dataset_names, data_dir, shapes_path):
    shapes = {}
    if shapes_path.exists():
        shapes = json.loads(shapes_path.read_text())

    changed = False
    for name in dataset_names:
        # re-scan entries cached as "skip" by the old rule (datasets with any
        # NaN were skipped whole; now only their incomplete series are dropped)
        if name in shapes and not (shapes[name].get("skip") and
                                   not shapes[name].get("rule_v2")):
            continue
        print(f"Scanning shape of {name} ...")
        result = load_dataset(name, data_dir)
        if result is None:
            shapes[name] = {"skip": True, "rule_v2": True}
        else:
            Xtr, ytr, Xte, yte = result
            shapes[name] = {
                "skip": False,
                "n_train": int(Xtr.shape[0]),
                "n_test": int(Xte.shape[0]),
                "length": int(Xtr.shape[1]),
            }
        changed = True
        if changed:
            shapes_path.parent.mkdir(parents=True, exist_ok=True)
            shapes_path.write_text(json.dumps(shapes, indent=2))
    return shapes


def dataset_cost(shape):
    n_train = shape["n_train"]
    n_test = shape["n_test"]
    length = shape["length"]
    return (n_train ** 2 / 2 + n_test * n_train) * length ** 2

# ============================================================
# Z-normalisation, contamination
# ============================================================

def znorm(X):
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd_safe = np.where(sd == 0, 1.0, sd)
    return (X - mu) / sd_safe


def contaminate(X, eps, rng, mag=6.0, kind="spike", burst_len=5):
    """Additive contamination of round(eps*m) points per series by
    +/- mag * sd(series).
    kind="spike": isolated points at random indices, independent signs.
    kind="burst": the same number of points grouped in non-overlapping
                  bursts of `burst_len` consecutive indices, one sign per burst
                  (the last burst is shortened if k is not a multiple)."""
    if eps <= 0:
        return X.copy()
    n, m = X.shape
    k = int(round(eps * m))
    if k <= 0:
        return X.copy()
    Xc = X.copy()
    for i in range(n):
        sd = X[i].std()
        if kind == "spike":
            idx = rng.choice(m, size=k, replace=False)
            signs = rng.choice(np.array([-1.0, 1.0]), size=k)
        elif kind == "burst":
            n_bursts = int(np.ceil(k / burst_len))
            n_slots = m // burst_len
            slots = rng.choice(n_slots, size=min(n_bursts, n_slots), replace=False)
            idx_list, sign_list, left = [], [], k
            for s in slots:
                ln = min(burst_len, left)
                idx_list.append(np.arange(s * burst_len, s * burst_len + ln))
                sign_list.append(np.full(ln, rng.choice([-1.0, 1.0])))
                left -= ln
            idx = np.concatenate(idx_list)
            signs = np.concatenate(sign_list)
        else:
            raise ValueError(f"unknown contamination kind: {kind!r}")
        Xc[i, idx] = Xc[i, idx] + signs * mag * sd
    return Xc


def seeded_rng(seed, dataset, eps, rep=0, split="test"):
    """Deterministic rng per (seed, dataset, eps, replicate, split), shared by
    all measures so every measure sees the same contaminated data."""
    crc = zlib.crc32(dataset.encode("utf-8"))
    eps_int = int(round(eps * 1e6))
    split_int = 0 if split == "test" else 1
    ss = np.random.SeedSequence([seed & 0xFFFFFFFF, crc, eps_int & 0xFFFFFFFF,
                                 rep, split_int])
    return np.random.default_rng(ss)


# ============================================================
# 1-NN evaluation
# ============================================================

def loocv_accuracy(D, y):
    Dm = D.copy()
    np.fill_diagonal(Dm, np.inf)
    pred_idx = np.argmin(Dm, axis=1)
    pred = y[pred_idx]
    return float(np.mean(pred == y))


def test_accuracy(D_train_test, y_train, y_test):
    # D_train_test: (n_test, n_train)
    pred_idx = np.argmin(D_train_test, axis=1)
    pred = y_train[pred_idx]
    return float(np.mean(pred == y_test))


# Parameters that are absolute quantities in the units of the series. In the raw regime
# their grids are multiplied by the training set's median per-series sd; in the
# znorm regime that sd is 1 by construction and nothing is scaled.
ABS_SCALE_PARAMS = {"MSM": ("c",), "TWE": ("nu", "lmbda"), "ERP": ("g",),
                    "LCSS": ("epsilon",), "EDR": ("epsilon",)}


def tune_measure(measure_name, spec, X_train, y_train, length, scale=1.0):
    """LOOCV 1-NN accuracy on the (clean) training split over the grid.

    Ties: if the spec defines "tiebreak" (params -> sortable key), the tied
    entry with the LARGEST key wins (KAD / cDTW-L: largest L, then equal
    kernel, then diamond support -- the most resistant setting, consistent
    with Proposition 2). Otherwise the first grid entry wins (e.g. DTW keeps
    the smallest window, the usual convention). Also returns the number of
    tied entries, so how often tie-breaking decided the choice is recorded."""
    from measures.measures import resolve_grid
    grid = resolve_grid(spec, X_train, length)
    if scale != 1.0 and measure_name in ABS_SCALE_PARAMS:
        keys = ABS_SCALE_PARAMS[measure_name]
        grid = [{**g, **{k: g[k] * scale for k in keys}} for g in grid]
    if len(grid) == 1:
        return grid[0], None, 0.0, 1
    t0 = time.time()
    accs = []
    for params in grid:
        D = spec["pairwise"](X_train, None, params, length)
        accs.append(loocv_accuracy(D, y_train))
    tune_s = time.time() - t0
    accs = np.asarray(accs)
    best_acc = float(accs.max())
    tied = [g for g, a in zip(grid, accs) if np.isclose(a, best_acc, atol=1e-12)]
    tiebreak = spec.get("tiebreak")
    best_params = max(tied, key=tiebreak) if tiebreak else tied[0]
    return best_params, best_acc, tune_s, len(tied)


# ============================================================
# Per-dataset run
# ============================================================

def run_dataset(name, shape, measures_to_run, eps_list, seed, mag, results_dir,
                data_dir, overwrite, threads, regime="test", contam="spike",
                burst_len=5, n_seeds=1, norm="znorm"):
    """Run every measure on one dataset. Never raises: any failure is written
    to results_dir/errors/<name>.log so one dataset cannot stop the queue
    (an OS-level kill for memory can still end a worker; lower --n-jobs then)."""
    import traceback
    try:
        return _run_dataset(name, shape, measures_to_run, eps_list, seed, mag,
                            results_dir, data_dir, overwrite, threads, regime,
                            contam, burst_len, n_seeds, norm)
    except Exception:
        err_dir = results_dir / "errors"
        err_dir.mkdir(parents=True, exist_ok=True)
        (err_dir / f"{name}.log").write_text(traceback.format_exc())
        return f"[error] {name}: see {err_dir / (name + '.log')}"


def _run_dataset(name, shape, measures_to_run, eps_list, seed, mag, results_dir,
                 data_dir, overwrite, threads, regime, contam, burst_len, n_seeds,
                 norm="znorm"):
    import numba
    numba.set_num_threads(threads)

    out_path = results_dir / f"{name}.csv"
    if out_path.exists() and not overwrite:
        return f"[skip existing] {name}"

    result = load_dataset(name, data_dir)
    if result is None:
        return f"[skip] {name}: unequal length or no complete series"
    Xtr, ytr, Xte, yte = result
    length = Xtr.shape[1]

    if norm == "znorm":
        Xtr = znorm(Xtr)
        Xte = znorm(Xte)
        scale = 1.0
    else:   # raw: the series exactly as distributed; absolute-scale grids follow the data scale
        scale = float(np.median(Xtr.std(axis=1)))

    # Contaminated sets built once per (eps, replicate), reused across measures.
    # eps = 0 is deterministic, so it gets a single replicate.
    contam_sets = {}
    for eps in eps_list:
        reps = 1 if eps <= 0 else n_seeds
        for r in range(reps):
            te = contaminate(Xte, eps, seeded_rng(seed, name, eps, r, "test"),
                             mag=mag, kind=contam, burst_len=burst_len)
            if regime == "both":
                tr = contaminate(Xtr, eps, seeded_rng(seed, name, eps, r, "train"),
                                 mag=mag, kind=contam, burst_len=burst_len)
            else:
                tr = Xtr
            contam_sets[(eps, r)] = (tr, te)

    from measures.measures import MEASURES

    rows = []
    for mname in measures_to_run:
        spec = MEASURES[mname]
        label = mname

        # tune on the clean training split
        try:
            best_params, loocv_acc, tune_s, n_tied = tune_measure(
                mname, spec, Xtr, ytr, length, scale)
        except Exception as e:
            print(f"  [error tuning] {name}/{mname}: {e}", file=sys.stderr)
            continue

        for (eps, r), (tr, te) in contam_sets.items():
            train_p, test_p = tr, te
            t0 = time.time()
            try:
                D = spec["pairwise"](test_p, train_p, best_params, length)
                acc = test_accuracy(D, ytr, yte)
            except Exception as e:
                print(f"  [error testing] {name}/{label}/eps={eps}/rep={r}: {e}",
                      file=sys.stderr)
                continue
            test_s = time.time() - t0
            rows.append({
                "dataset": name,
                "measure": label,
                "family": spec.get("family", ""),
                "regime": regime,
                "contam": contam,
                "mag": mag,
                "eps": eps,
                "seed_rep": r,
                "params": json.dumps(best_params),
                "loocv_acc": loocv_acc,
                "n_tied": n_tied,
                "test_acc": acc,
                "tune_s": tune_s,
                "test_s": test_s,
                "n_train": Xtr.shape[0],
                "n_test": Xte.shape[0],
                "length": length,
                **({"norm": norm, "scale": scale} if norm != "znorm" else {}),
            })

    if not rows:
        return f"[no results] {name}"

    import pandas as pd
    df = pd.DataFrame(rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_path)
    return f"[done] {name}: {len(rows)} rows"


# ============================================================
# CLI
# ============================================================

def main():
    from aeon.datasets.tsc_datasets import univariate_equal_length

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--measures", nargs="*", default=None)
    p.add_argument("--eps", nargs="*", type=float, default=[0.0, 0.05, 0.1, 0.2])
    p.add_argument("--mag", type=float, default=6.0)
    p.add_argument("--regime", choices=["test", "both"], default="test")
    p.add_argument("--contam", choices=["spike", "burst"], default="spike")
    p.add_argument("--burst-len", type=int, default=5)
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--norm", choices=["znorm", "raw"], default="znorm",
                   help="znorm: z-normalise every series (default). raw: series as distributed; "
                        "MSM/TWE/ERP/LCSS/EDR absolute grids are scaled by the training set's "
                        "median per-series sd. Outliers are mag * the series' own sd in both.")
    p.add_argument("--max-length", type=int, default=1000)
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--data-dir", type=str, default=str(DATA_DIR_DEFAULT))
    p.add_argument("--out", type=str, default=None,
                   help="default: results/benchmark/<regime>_<contam>_mag<mag>")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-jobs", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--time-limit", type=float, default=None, help="hours")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    from measures.measures import get_measure_names

    data_dir = Path(args.data_dir)
    tag = f"{args.regime}_{args.contam}_mag{args.mag:g}" + ("_raw" if args.norm == "raw" else "")
    results_dir = Path(args.out) if args.out else RESULTS_DIR_DEFAULT / tag
    data_dir.mkdir(parents=True, exist_ok=True)

    dataset_names = args.datasets if args.datasets else list(univariate_equal_length)
    measures_to_run = args.measures if args.measures else get_measure_names()
    from measures.measures import MEASURES as _M
    unknown = [m for m in measures_to_run if m not in _M]
    if unknown:
        raise SystemExit(f"unknown measure(s): {unknown}; valid: {list(_M)}")

    shapes_path = data_dir / "shapes.json"
    shapes = scan_shapes(dataset_names, data_dir, shapes_path)

    queue = []
    for name in dataset_names:
        sh = shapes.get(name)
        if sh is None or sh.get("skip"):
            continue
        if args.max_length and sh["length"] > args.max_length:
            continue
        if args.max_train and sh["n_train"] > args.max_train:
            continue
        queue.append((name, sh))

    queue.sort(key=lambda ns: dataset_cost(ns[1]))

    if args.list:
        total_cost = sum(dataset_cost(sh) for _, sh in queue) or 1.0
        cum = 0.0
        print(f"{'dataset':30s} {'n_train':>8s} {'n_test':>8s} {'length':>8s} {'cum_share':>10s}")
        for name, sh in queue:
            cum += dataset_cost(sh)
            print(f"{name:30s} {sh['n_train']:8d} {sh['n_test']:8d} {sh['length']:8d} "
                  f"{cum / total_cost:10.4f}")
        return

    deadline = None
    if args.time_limit is not None:
        deadline = time.time() + args.time_limit * 3600.0

    jobs = []
    for name, sh in queue:
        if deadline is not None and time.time() > deadline:
            print(f"Time limit reached; not starting {name}")
            break
        jobs.append((name, sh))

    results_dir.mkdir(parents=True, exist_ok=True)

    # results are printed as each dataset finishes, so a crash later in the
    # queue does not hide what already completed (CSV files are written per dataset)
    outcomes = Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
        delayed(run_dataset)(
            name, sh, measures_to_run, args.eps, args.seed, args.mag,
            results_dir, data_dir, args.overwrite, args.threads,
            args.regime, args.contam, args.burst_len, args.n_seeds, args.norm
        )
        for name, sh in jobs
    )
    for o in outcomes:
        print(o, flush=True)


if __name__ == "__main__":
    main()
