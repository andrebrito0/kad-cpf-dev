#!/usr/bin/env python3
"""
analyse.py -- tables, figures and statistical tests over benchmark.py's
per-dataset result CSVs.

Steps (per spec):
  1. L0 sanity check: KAD1-L0 == Manhattan, KAD2-L0 == ED. Mismatches
     saved to CSV; both L0 variants then excluded from everything else.
  2. Per eps: accuracy table, mean ranks, critical-difference diagram,
     win/tie/loss vs a reference measure (default KAD1), scatter grid.
  3. Degradation: accuracy and relative accuracy drop vs eps.
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from config import RESULTS_DIR                              # noqa: E402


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


def l0_check(df, out_dir):
    mismatches = []
    for dataset, sub in df.groupby("dataset"):
        for eps, sub_e in sub.groupby("eps"):
            def acc_of(measure):
                r = sub_e[sub_e.measure == measure]
                return r["test_acc"].iloc[0] if len(r) else None

            manhattan = acc_of("Manhattan")
            kad1_l0 = acc_of("KAD1-L0")
            ed = acc_of("ED")
            kad2_l0 = acc_of("KAD2-L0")

            n_checks = 0
            n_ok = 0
            if manhattan is not None and kad1_l0 is not None:
                n_checks += 1
                ok = np.isclose(manhattan, kad1_l0, atol=1e-9)
                n_ok += ok
                if not ok:
                    mismatches.append({"dataset": dataset, "eps": eps, "pair": "KAD1-L0 vs Manhattan",
                                        "a": kad1_l0, "b": manhattan})
            if ed is not None and kad2_l0 is not None:
                n_checks += 1
                ok = np.isclose(ed, kad2_l0, atol=1e-9)
                n_ok += ok
                if not ok:
                    mismatches.append({"dataset": dataset, "eps": eps, "pair": "KAD2-L0 vs ED",
                                        "a": kad2_l0, "b": ed})

    mism_df = pd.DataFrame(mismatches)
    out_dir.mkdir(parents=True, exist_ok=True)
    mism_df.to_csv(out_dir / "l0_mismatches.csv", index=False)

    n_cells = df.groupby(["dataset", "eps"]).ngroups
    print(f"L0 check: {len(mismatches)} mismatching cell(s) out of up to {2 * n_cells} comparisons "
          f"(KAD1-L0 vs Manhattan, KAD2-L0 vs ED).")
    if len(mismatches) == 0:
        print("L0 check: FULL AGREEMENT.")
    else:
        print(f"L0 check: mismatches saved to {out_dir / 'l0_mismatches.csv'}")
    return mism_df


def pivot_accuracy(df, eps, exclude):
    sub = df[(df.eps == eps) & (~df.measure.isin(exclude))]
    table = sub.pivot_table(index="dataset", columns="measure", values="test_acc")
    complete = table.dropna(axis=0, how="any")
    if len(complete) < len(table):
        print(f"  eps={eps}: {len(table) - len(complete)} dataset(s) dropped for missing measures: "
              f"{sorted(set(table.index) - set(complete.index))}")
    return complete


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


def scatter_grid(table, reference, out_path):
    if reference not in table.columns:
        return
    others = [c for c in table.columns if c != reference]
    if not others:
        return
    ncol = min(4, len(others))
    nrow = int(np.ceil(len(others) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.2 * nrow), squeeze=False)
    for idx, m in enumerate(others):
        ax = axes[idx // ncol][idx % ncol]
        ax.scatter(table[m], table[reference], s=12, alpha=0.6)
        lo = min(table[m].min(), table[reference].min())
        hi = max(table[m].max(), table[reference].max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.8)
        ax.set_xlabel(m)
        ax.set_ylabel(reference)
        ax.set_title(m, fontsize=9)
    for idx in range(len(others), nrow * ncol):
        axes[idx // ncol][idx % ncol].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def degradation_analysis(df, exclude, out_csv, out_pdf):
    sub = df[~df.measure.isin(exclude)]
    eps_list = sorted(sub.eps.unique())
    # datasets complete for every measure and every eps
    pivots = {eps: sub[sub.eps == eps].pivot_table(index="dataset", columns="measure",
                                                     values="test_acc") for eps in eps_list}
    common_datasets = None
    common_measures = None
    for eps, tab in pivots.items():
        complete = tab.dropna(axis=0, how="any")
        ds = set(complete.index)
        ms = set(complete.columns)
        common_datasets = ds if common_datasets is None else (common_datasets & ds)
        common_measures = ms if common_measures is None else (common_measures & ms)
    if not common_datasets or not common_measures:
        print("  [skip degradation] no datasets complete across all eps/measures")
        return None
    common_datasets = sorted(common_datasets)
    common_measures = sorted(common_measures)

    rows = []
    base_acc = {}
    eps0 = min(eps_list)
    for m in common_measures:
        base_acc[m] = pivots[eps0].loc[common_datasets, m].mean()

    for eps in eps_list:
        for m in common_measures:
            vals = pivots[eps].loc[common_datasets, m]
            mean_acc = vals.mean()
            rel_drop = (base_acc[m] - mean_acc) / base_acc[m] if base_acc[m] != 0 else np.nan
            rows.append({"eps": eps, "measure": m, "mean_test_acc": mean_acc,
                         "mean_relative_drop": rel_drop})
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    for m in common_measures:
        sub_m = out_df[out_df.measure == m]
        ax.plot(sub_m.eps, sub_m.mean_test_acc, marker="o", label=m)
    ax.set_xlabel("eps (contamination fraction)")
    ax.set_ylabel("mean test accuracy")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_df


def drop_analysis(df, exclude, reference, out_dir, alpha=0.05):
    """Per-dataset relative accuracy drop (acc_0 - acc_eps) / acc_0, which is
    the quantity the resistance claim is about. Lower is better, so ranks,
    the CD diagram and win/tie/loss are computed on -drop."""
    sub = df[~df.measure.isin(exclude)]
    base = sub[sub.eps == sub.eps.min()].pivot_table(index="dataset", columns="measure",
                                                      values="test_acc")
    for eps in sorted(sub.eps.unique()):
        if eps == sub.eps.min():
            continue
        acc = sub[sub.eps == eps].pivot_table(index="dataset", columns="measure",
                                               values="test_acc")
        common_ds = acc.index.intersection(base.index)
        common_ms = acc.columns.intersection(base.columns)
        b = base.loc[common_ds, common_ms]
        drop = (b - acc.loc[common_ds, common_ms]) / b.where(b > 0)
        drop = drop.dropna(axis=0, how="any")
        if drop.empty:
            continue
        tag = f"eps{eps}".replace(".", "p")
        drop.to_csv(out_dir / f"rel_drop_table_{tag}.csv")
        neg = -drop                                    # higher = more resistant
        mean_ranks(neg).to_csv(out_dir / f"rel_drop_mean_ranks_{tag}.csv",
                               header=["mean_rank"])
        cd_diagram(neg, out_dir / f"rel_drop_cd_diagram_{tag}.pdf", alpha=alpha)
        win_tie_loss(neg, reference, out_dir / f"rel_drop_win_tie_loss_{tag}.csv")


def runtime_table(df, exclude, out_dir):
    """Median test-time per test-train pair (s), and tuning time per dataset,
    to put accuracy against computational cost."""
    sub = df[~df.measure.isin(exclude)].copy()
    sub["test_s_per_pair"] = sub["test_s"] / (sub["n_test"] * sub["n_train"])
    clean = sub[sub.eps == sub.eps.min()]
    out = (clean.groupby("measure")
                .agg(median_test_s_per_pair=("test_s_per_pair", "median"),
                     median_tune_s=("tune_s", "median"),
                     mean_test_acc_clean=("test_acc", "mean"))
                .sort_values("median_test_s_per_pair"))
    out.to_csv(out_dir / "runtime.csv")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(out.median_test_s_per_pair, out.mean_test_acc_clean, s=20)
    for m, r in out.iterrows():
        ax.annotate(m, (r.median_test_s_per_pair, r.mean_test_acc_clean),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("median test time per pair (s, log scale)")
    ax.set_ylabel("mean test accuracy (clean)")
    fig.tight_layout()
    fig.savefig(out_dir / "runtime_vs_accuracy.pdf", bbox_inches="tight")
    plt.close(fig)


def tie_table(raw, exclude, out_dir):
    """How often LOOCV tuning ended in a tie (n_tied > 1), per measure, i.e.
    how often the tie-break rule (not the data) chose the parameters."""
    if "n_tied" not in raw.columns:
        return
    one = raw[(~raw.measure.isin(exclude)) & (raw.eps == raw.eps.min())
              & (raw.get("seed_rep", 0) == 0)]
    tuned = one[one.n_tied > 0]
    tuned = tuned[tuned.loocv_acc.notna()]          # drops the untuned single-entry measures
    out = (tuned.groupby("measure")
                .agg(n_datasets=("dataset", "nunique"),
                     n_tie_datasets=("n_tied", lambda v: int((v > 1).sum())),
                     median_n_tied=("n_tied", "median"),
                     max_n_tied=("n_tied", "max")))
    out["share_tied"] = out.n_tie_datasets / out.n_datasets
    out.sort_values("share_tied", ascending=False).to_csv(out_dir / "tie_summary.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default=str(RESULTS_DIR / "benchmark" / "test_spike_mag6"))
    p.add_argument("--out-dir", default=None,
                   help="default: results/benchmark/analysis/<name of results dir>")
    p.add_argument("--reference", default="KAD1")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--exclude", nargs="*", default=["GAK"])  # GAK dropped; old CSVs may still hold its rows
    args = p.parse_args()

    out_dir = (Path(args.out_dir) if args.out_dir
               else RESULTS_DIR / "benchmark" / "analysis" / Path(args.results_dir).name)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, raw = load_results(args.results_dir)

    l0_check(df, out_dir)
    exclude = set(["KAD1-L0", "KAD2-L0"]) | set(args.exclude)

    eps_list = sorted(df.eps.unique())
    for eps in eps_list:
        table = pivot_accuracy(df, eps, exclude)
        if table.empty:
            print(f"eps={eps}: no complete cases, skipping")
            continue
        tag = f"eps{eps}".replace(".", "p")
        table.to_csv(out_dir / f"accuracy_table_{tag}.csv")

        ranks = mean_ranks(table)
        ranks.to_csv(out_dir / f"mean_ranks_{tag}.csv", header=["mean_rank"])

        cd_diagram(table, out_dir / f"cd_diagram_{tag}.pdf", alpha=args.alpha)
        win_tie_loss(table, args.reference, out_dir / f"win_tie_loss_{tag}.csv")
        scatter_grid(table, args.reference, out_dir / f"scatter_{tag}.pdf")

    tie_table(raw, exclude, out_dir)
    degradation_analysis(df, exclude, out_dir / "degradation.csv", out_dir / "degradation.pdf")
    drop_analysis(df, exclude, args.reference, out_dir, alpha=args.alpha)
    runtime_table(df, exclude, out_dir)
    print(f"Analysis outputs written to {out_dir}")


if __name__ == "__main__":
    main()
