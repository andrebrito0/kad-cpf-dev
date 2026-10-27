"""Seed-to-seed variation of the 1-NN accuracy drop of KAD1 (L = 7) (analysis of shipped results only, no new runs).

    python -m paper.seed_variation [--out results/paper/kad1_seed_variation.csv]

For each contamination level eps in {5, 10, 20}% and each of the 5 contamination replicates ("seeds"):
the relative accuracy drop (acc_0 - acc_eps) / acc_0 of every dataset, its median and mean over the 50 datasets, and the
min / max of these over the 5 seeds; per dataset the SD of the drop across the 5 seeds, summarised as median [IQR].
The values of the paper (Table tab:ucr-1nn) use the accuracy averaged over the 5 seeds, then the mean over datasets.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from config import RESULTS_DIR

MEASURE = "KAD1-L7"
EPS = (0.05, 0.10, 0.20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(RESULTS_DIR / "benchmark_L7"))
    ap.add_argument("--out", default=str(RESULTS_DIR / "paper" / "kad1_seed_variation.csv"))
    a = ap.parse_args()
    d = pd.concat([pd.read_csv(f, usecols=["dataset", "measure", "eps", "seed_rep", "test_acc"], float_precision="round_trip")
                   for f in sorted(glob.glob(str(Path(a.src) / "*.csv")))])
    d = d[d.measure == MEASURE]
    acc0 = d[np.isclose(d.eps, 0)].groupby("dataset").test_acc.first()
    ok = acc0 > 0
    rows = []
    for e in EPS:
        x = d[np.isclose(d.eps, e)].pivot(index="dataset", columns="seed_rep", values="test_acc").loc[ok[ok].index]
        drop = (100 * (1 - x.div(acc0[x.index], axis=0)))                  # per dataset and seed, in %
        avg = 100 * (1 - x.mean(axis=1) / acc0[x.index])                   # accuracy averaged over seeds first (as in the paper)
        med, mean = drop.median(), drop.mean()
        sd = drop.std(axis=1, ddof=1)
        r = {"eps": e, "n_datasets": len(drop), "n_seeds": drop.shape[1],
             "paper_mean_drop_pct": avg.mean(), "paper_median_drop_pct": avg.median()}
        r.update({f"seed{s}_median_pct": v for s, v in med.items()})
        r.update({"median_min_pct": med.min(), "median_max_pct": med.max()})
        r.update({f"seed{s}_mean_pct": v for s, v in mean.items()})
        r.update({"mean_min_pct": mean.min(), "mean_max_pct": mean.max(),
                  "mean_within_seed_range": bool(mean.min() <= avg.mean() <= mean.max()),
                  "median_within_seed_range": bool(med.min() <= avg.median() <= med.max()),
                  "range_of_seed_means_includes_zero": bool(mean.min() <= 0 <= mean.max()),
                  "range_of_seed_medians_includes_zero": bool(med.min() <= 0 <= med.max()),
                  "sd_across_seeds_median_pct": sd.median(), "sd_across_seeds_q1_pct": sd.quantile(.25),
                  "sd_across_seeds_q3_pct": sd.quantile(.75)})
        rows.append(r)
    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(out.round(3).T.to_string(header=False))


if __name__ == "__main__":
    main()
