"""
analyse.py -- helpers over benchmark.py's per-dataset result CSVs, used by the paper scripts:
load_results (average over the contamination replicates), mean_ranks, cd_diagram and
win_tie_loss (win/tie/loss against a reference measure with Wilcoxon signed-rank tests and Holm correction).
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests


def load_results(results_dir):
    """Load per-dataset CSVs and average test accuracy over contamination
    replicates (seed_rep), so every downstream table has one value per
    (dataset, measure, eps). Older CSVs without seed_rep are accepted as-is."""
    files = sorted(glob.glob(str(Path(results_dir) / "*.csv")))
    if not files:
        raise SystemExit(f"No result CSVs found in {results_dir}")
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "seed_rep" not in raw.columns:
        return raw, raw
    keys = ["dataset", "measure", "eps"]
    agg = (raw.groupby(keys, as_index=False)
              .agg(test_acc=("test_acc", "mean"),
                   test_acc_sd=("test_acc", "std"),
                   n_reps=("test_acc", "size"),
                   tune_s=("tune_s", "first"),
                   test_s=("test_s", "mean"),
                   params=("params", "first"),
                   n_train=("n_train", "first"),
                   n_test=("n_test", "first"),
                   length=("length", "first")))
    return agg, raw


def mean_ranks(table):
    # lower rank = better accuracy -> rank descending accuracy
    ranks = table.rank(axis=1, ascending=False)
    return ranks.mean(axis=0).sort_values()


def cd_diagram(table, out_path, alpha=0.05):
    try:
        from aeon.visualisation import plot_critical_difference
    except Exception as e:
        print(f"  [skip CD diagram] aeon.visualisation not available: {e}")
        return
    if table.shape[0] < 3 or table.shape[1] < 2:
        print(f"  [skip CD diagram] not enough datasets/measures for {out_path.name}")
        return
    scores = table.values
    labels = list(table.columns)
    try:
        fig, _ = plot_critical_difference(scores, labels, test="wilcoxon",
                                           correction="holm", alpha=alpha)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"  [skip CD diagram] {out_path.name}: {e}")


def win_tie_loss(table, reference, out_path):
    if reference not in table.columns:
        print(f"  [skip win/tie/loss] reference {reference!r} not in table")
        return
    ref_vals = table[reference].values
    rows = []
    others = [c for c in table.columns if c != reference]
    pvals = []
    for m in others:
        vals = table[m].values
        wins = int(np.sum(ref_vals > vals))
        ties = int(np.sum(np.isclose(ref_vals, vals)))
        losses = int(np.sum(ref_vals < vals))
        diffs = ref_vals - vals
        if np.allclose(diffs, 0):
            p = 1.0
        else:
            try:
                _, p = wilcoxon(ref_vals, vals, zero_method="zsplit")
            except Exception:
                p = np.nan
        rows.append({"measure": m, "wins": wins, "ties": ties, "losses": losses, "p_raw": p})
        pvals.append(p)

    pvals_arr = np.array([p if not np.isnan(p) else 1.0 for p in pvals])
    _, p_holm, _, _ = multipletests(pvals_arr, alpha=0.05, method="holm")
    for row, ph in zip(rows, p_holm):
        row["p_holm"] = ph

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
