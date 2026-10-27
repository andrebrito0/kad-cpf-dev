"""
run_all.py -- run the three scenarios (U1-U3) on UCR series and the aggregation.

    python -m experiments.scenarios.run_all --datasets Chinatown ECG200 --sample test --n-jobs 2 --out results/scenarios_tmp
    python -m experiments.scenarios.run_all --scope results/benchmark/scope50_test_spike_mag6 --sample test --out results/scenarios_tmp

--datasets   names of the UCR datasets
--scope      a benchmark results folder; its datasets (CSV file names) are used
--n-jobs     parallel over datasets (one thread each)
--tag        name of the aggregated output folder results/scenarios/agg_<tag>/ (when --out is not given)
--overwrite  recompute datasets that are already done
--sample     pooled (default: train + test) or test (series drawn from the test split only,
             distinct pairs and triplets)
--norm       znorm (default) or raw (series as distributed). Tuned parameters are read from
             the --scope folder, so give it the benchmark run of the same regime
--out        output folder (default results/scenarios/): per-dataset files in <out>/per_dataset,
             aggregates in <out>/agg

Per-dataset results go to <out>/per_dataset/ (u1_*.csv, u2_*.csv, u3_*.csv,
battery_*.csv, meta_*.json). A dataset is done when its meta file exists, so an
interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path



def _atomic_csv(df, path):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def process_dataset(name, overwrite=False, n_pairs=None, cfg=None):
    import numba
    numba.set_num_threads(1)
    import numpy as np
    from experiments.scenarios import common_ucr as cu
    from experiments.scenarios.s61_single_outlier import run_u1
    from experiments.scenarios.s62_multiple_outliers import run_u2
    from experiments.scenarios.s63_nn_preservation import run_u3
    cfg = cfg or {}
    cu.configure(**cfg)          # workers are separate processes: apply the run configuration
    test_split = cu.SAMPLE == "test"
    extra_meta = cu.SAMPLE != "pooled" or cu.NORM != "znorm"

    out = cu.PER_DATASET_DIR
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / f"meta_{name}.json"
    if meta_path.exists() and not overwrite:
        return f"[skip existing] {name}"

    X, y = cu.load_series(name)
    length = X.shape[1]
    tuned, src = cu.load_params(name)
    battery = cu.build_battery(name, length, tuned, src)
    B, L_max = cu.boundary_margin(battery, length)
    kw = {} if n_pairs is None else {"n_pairs": n_pairs}

    t0 = time.time()
    u1 = run_u1(X, y, battery, B, cu.rng_for(name, 1), distinct=test_split, **kw)
    t1 = time.time()
    u2 = run_u2(X, y, battery, B, cu.rng_for(name, 2), distinct=test_split, **kw)
    t2 = time.time()
    u3, info = run_u3(X, y, battery, B, cu.rng_for(name, 3), distinct=test_split,
                      **({} if n_pairs is None else {"n_keep": n_pairs}))
    t3 = time.time()

    # sanity: a = 0 / eps = 0 change nothing, and the clean ordering is kept
    assert np.allclose(u1[u1.a == 0].delta, 0, atol=1e-9), f"{name}: a = 0"
    assert np.allclose(u2[u2.eps == 0].delta, 0, atol=1e-9), f"{name}: eps = 0"
    for flag in ("in_joint", "in_permeasure"):
        e0 = u3[(u3.eps == 0) & u3[flag]]
        assert (e0.preserved == 1).all(), f"{name}: eps = 0 ordering ({flag})"

    for tag, df in (("u1", u1), ("u2", u2), ("u3", u3)):
        _atomic_csv(df, out / f"{tag}_{name}.csv")
    _atomic_csv(cu.battery_table(battery), out / f"battery_{name}.csv")
    meta = {"dataset": name, "n_series": int(X.shape[0]), "length": int(length),
            "n_classes": int(len(np.unique(y))), "B": B, "L_max": L_max,
            "B_lt_7": bool(B < 7), "param_source": src,
            "u1_s": t1 - t0, "u2_s": t2 - t1, "u3_s": t3 - t2,
            "k_spikes": {str(e): cu.n_spikes(e, length) for e in cu.EPS_GRID}, **info}
    if extra_meta:
        # how many series the scenarios could draw from, and whether 40 distinct pairs /
        # 40 joint triplets were reached (draw cap = cu.MAX_TRIPLET_DRAWS)
        _, cls = cu._classes(y)
        avail = int(sum(len(c) * (len(c) - 1) // 2 for c in cls))
        dpairs = lambda u: int(len({(min(a, b), max(a, b)) for a, b in zip(u.i, u.j)}))
        n_target = cu.N_PAIRS if n_pairs is None else n_pairs
        meta.update({"sample": cu.SAMPLE, "norm": cu.NORM, "n_sampled_series": int(len(y)),
                     "pairs_available": avail,
                     "n_distinct_pairs_u1": dpairs(u1), "n_distinct_pairs_u2": dpairs(u2),
                     "pairs_lt_target": bool(min(dpairs(u1), dpairs(u2)) < n_target),
                     "joint_lt_target": bool(info["n_joint"] < n_target)})
    tmp = meta_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, meta_path)      # written last: marks the dataset as done
    flag = "  [B < 7]" if B < 7 else ""
    if extra_meta and (meta["pairs_lt_target"] or meta["joint_lt_target"]):
        flag += "  [fewer than the target pairs/triplets]"
    return (f"[done] {name}: m={length}, B={B}, params from {src}, "
            f"U1 {t1 - t0:.0f}s U2 {t2 - t1:.0f}s U3 {t3 - t2:.0f}s "
            f"(joint {info['n_joint']}/{info['draws']} draws){flag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--scope", default=None)
    ap.add_argument("--n-jobs", type=int, default=3)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-aggregate", action="store_true")
    ap.add_argument("--sample", choices=["pooled", "test"], default="pooled")
    ap.add_argument("--norm", choices=["znorm", "raw"], default="znorm")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-pairs", type=int, default=None, help="testing only")
    args = ap.parse_args()

    if args.datasets:
        names = list(args.datasets)
        tag = args.tag or ("custom" if len(names) > 8 else "smoke")
    elif args.scope:
        scope = Path(args.scope).resolve()
        names = sorted(p.stem for p in scope.glob("*.csv"))
        if not names:
            raise SystemExit(f"no CSV files in {scope}")
        tag = args.tag or scope.name
    else:
        raise SystemExit("give --datasets or --scope")

    from experiments.scenarios import common_ucr as cu
    cfg = {"out_dir": args.out, "sample": args.sample, "norm": args.norm}
    if args.scope:
        # parameters come from the benchmark run given as --scope; the default sources are only
        # a fallback in the znorm regime (never reuse z-normalised parameters for raw series)
        cfg["param_sources"] = [scope] + (list(cu.PARAM_SOURCES) if args.norm == "znorm" else [])
    cu.configure(**cfg)
    tag = args.tag or tag

    from joblib import Parallel, delayed
    t0 = time.time()
    print(f"{len(names)} dataset(s), {args.n_jobs} job(s)", flush=True)
    gen = Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
        delayed(process_dataset)(n, args.overwrite, args.n_pairs, cfg) for n in names)
    for m in gen:
        print(m, flush=True)
    print(f"per-dataset stage: {time.time() - t0:.0f}s wall", flush=True)

    if not args.no_aggregate:
        from experiments.scenarios import aggregate
        aggregate.main(names, tag)


if __name__ == "__main__":
    main()
