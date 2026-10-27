"""
aggregate.py -- per-dataset summaries, statistics and figures for the scenarios.

    python aggregate.py DATASET [DATASET ...] --tag NAME
(also called by run_all.py). Reads outputs/per_dataset/, writes
outputs/agg_<tag>/.

Per dataset and measure:
  U1  median slope of Delta-D on M (a >= 8), median relative Delta-D at a = 16
  U2  mean relative inflation at eps = 5 / 10 / 20 %
  U3  preservation at 5 / 10 / 20 % and AUC over the eps grid, for the joint
      filter (u3j_*) and the per-measure filter (u3m_*)
Across datasets: mean ranks, Friedman test, Wilcoxon-Holm of the reference
measure (KAD1, and KAD1-L7) against every other measure (analyse.py's
win_tie_loss), CD diagrams, pooled tables with LaTeX rows, the observed vs
predicted slope of KAD1-L7 / KAD2-L7, and a comparison with the synthetic study (skipped here: its outputs are not part of the repository).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, spearmanr

from config import ROOT                                  # noqa: E402
from experiments.scenarios import common_ucr as cu       # noqa: E402
from experiments.scenarios.s61_single_outlier import fit_slopes   # noqa: E402
from experiments.benchmark.analyse import mean_ranks, cd_diagram, win_tie_loss  # noqa: E402

# Optional comparison with the outputs of a synthetic study; skipped when they are absent (they are not part of this repository).
SYN_DIR = ROOT / "synthetic_study_outputs"
_trapz = getattr(np, "trapezoid", None) or np.trapz

# metric -> (title, higher_is_better)
METRICS = {
    "u1_slope": ("U1 asymptotic slope of Delta-D", False),
    "u1_rel16": ("U1 relative Delta-D at a = 16", False),
    "u2_inf05": ("U2 relative inflation, eps = 5 %", False),
    "u2_inf10": ("U2 relative inflation, eps = 10 %", False),
    "u2_inf20": ("U2 relative inflation, eps = 20 %", False),
}
for _f, _t in (("j", "joint filter"), ("m", "per-measure filter")):
    for _e in ("05", "10", "20"):
        METRICS[f"u3{_f}_p{_e}"] = (f"U3 preservation, eps = {int(_e)} %, {_t}", True)
    METRICS[f"u3{_f}_auc"] = (f"U3 preservation AUC, {_t}", True)
CD_METRICS = ["u2_inf10", "u3j_auc", "u3m_auc"]
REFERENCES = ["KAD1", "KAD1-L7"]
SYN_MAP = {"KAD1": "KAD1-L7", "KAD2": "KAD2-L7", "Manhattan": "Manhattan", "ED": "ED",
           "DTW": "DTW", "cDTW-L7": "cDTW-L7", "MSM": "MSM", "TWE": "TWE",
           "ERP": "ERP", "LCSS": "LCSS", "EDR": "EDR"}
TEX = {"KAD1-L7": r"KAD$_1$-L7", "KAD2-L7": r"KAD$_2$-L7", "KAD1": r"KAD$_1$",
       "KAD2": r"KAD$_2$", "KAD1-2.5%": r"KAD$_1$-2.5\%", "KAD1-5%": r"KAD$_1$-5\%",
       "KAD2-2.5%": r"KAD$_2$-2.5\%", "KAD2-5%": r"KAD$_2$-5\%", "LAD1": r"LAD$_1$"}


# ---------------------------------------------------------------- loading

def load(names):
    d = cu.PER_DATASET_DIR
    miss = [n for n in names if not (d / f"meta_{n}.json").exists()]
    if miss:
        raise SystemExit(f"datasets not run yet: {miss}")
    parts = {k: [] for k in ("u1", "u2", "u3", "battery")}
    meta = []
    for n in names:
        for k in parts:
            parts[k].append(pd.read_csv(d / f"{k}_{n}.csv").assign(dataset=n))
        meta.append(json.loads((d / f"meta_{n}.json").read_text()))
    return ({k: pd.concat(v, ignore_index=True) for k, v in parts.items()},
            pd.DataFrame(meta))


# -------------------------------------------------------------- summaries

def _auc(eps, vals):
    o = np.argsort(eps)
    e, v = np.asarray(eps)[o], np.asarray(vals)[o]
    return float(_trapz(v, e) / (e.max() - e.min()))


def summarise(data):
    rows = []

    def add(ds, m, metric, val):
        rows.append((ds, m, metric, float(val) if val == val else np.nan))

    u1 = data["u1"]
    for ds, g in u1.groupby("dataset"):
        sl = fit_slopes(g).groupby("measure").slope.median()
        for m, v in sl.items():
            add(ds, m, "u1_slope", v)
        r16 = g[(g.kind == "grid") & (g.a == 16)].groupby("measure").rel_d.median()
        for m, v in r16.items():
            add(ds, m, "u1_rel16", v)
    u2 = data["u2"]
    for (ds, m, e), g in u2.groupby(["dataset", "measure", "eps"]):
        tag = {0.05: "05", 0.1: "10", 0.2: "20"}.get(round(e, 4))
        if tag:
            v = g.rel_infl.mean()      # NaN pairs (clean distance ~0) are skipped
            add(ds, m, f"u2_inf{tag}", v)
    u3 = data["u3"]
    for key, flag in (("j", "in_joint"), ("m", "in_permeasure")):
        sub = u3[u3[flag]]
        prate = sub.groupby(["dataset", "measure", "eps"]).preserved.mean().reset_index()
        for (ds, m), g in prate.groupby(["dataset", "measure"]):
            for e, tag in ((0.05, "05"), (0.1, "10"), (0.2, "20")):
                v = g.loc[np.isclose(g.eps, e), "preserved"]
                if len(v):
                    add(ds, m, f"u3{key}_p{tag}", v.iloc[0])
            add(ds, m, f"u3{key}_auc", _auc(g.eps, g.preserved))
    return pd.DataFrame(rows, columns=["dataset", "measure", "metric", "value"])


def table_for(summary, metric):
    t = summary[summary.metric == metric].pivot(index="dataset", columns="measure",
                                                values="value")
    return t[[m for m in cu.ORDER if m in t.columns]]


# ------------------------------------------------------------- statistics

def statistics(summary, out):
    rows = []
    for metric, (title, higher) in METRICS.items():
        tab = table_for(summary, metric)
        comp = tab.dropna(axis=0, how="any")
        dropped = sorted(set(tab.index) - set(comp.index))
        if dropped:
            print(f"  {metric}: {len(dropped)} dataset(s) dropped (a measure has no value): {dropped}")
        if len(comp) < 3:
            print(f"  {metric}: fewer than 3 complete datasets, skipped")
            continue
        score = comp if higher else -comp
        ranks = mean_ranks(score)
        ranks.rename("mean_rank").to_csv(out / f"ranks_{metric}.csv")
        try:
            chi2, p = friedmanchisquare(*[score[c].values for c in score.columns])
        except ValueError:
            chi2, p = np.nan, np.nan
        rows.append({"metric": metric, "title": title, "n_datasets": len(comp),
                     "n_measures": comp.shape[1], "friedman_chi2": chi2, "friedman_p": p,
                     "best": ranks.index[0], "best_rank": ranks.iloc[0]})
        for ref in REFERENCES:
            win_tie_loss(score, ref, out / f"wilcoxon_holm_{metric}_ref-{ref}.csv")
        if metric in CD_METRICS:
            cd_diagram(score, out / f"cd_{metric}.pdf")
    fr = pd.DataFrame(rows)
    fr.to_csv(out / "friedman.csv", index=False)
    return fr


# ----------------------------------------------------------- pooled tables

def pooled(summary, out):
    lines = []
    for block, metrics in (
            ("Table 3 (U1): asymptotic slope; relative Delta-D at a = 16",
             ["u1_slope", "u1_rel16"]),
            ("Table 4 (U2): relative inflation at eps = 5 / 10 / 20 %",
             ["u2_inf05", "u2_inf10", "u2_inf20"]),
            ("Table 5 (U3, joint filter): preservation at 5 / 10 / 20 %, AUC",
             ["u3j_p05", "u3j_p10", "u3j_p20", "u3j_auc"]),
            ("Table 5 (U3, per-measure filter): preservation at 5 / 10 / 20 %, AUC",
             ["u3m_p05", "u3m_p10", "u3m_p20", "u3m_auc"])):
        tabs = {m: table_for(summary, m) for m in metrics}
        stat = pd.concat({m: pd.DataFrame({"mean": t.mean(), "sd": t.std(), "n": t.count()})
                          for m, t in tabs.items()}, axis=1)
        order = (tabs[metrics[-1] if metrics[0].startswith("u3") else metrics[0]]
                 .mean().sort_values(ascending=metrics[0].startswith("u3") is False).index)
        stat = stat.loc[order]
        stat.to_csv(out / f"pooled_{metrics[0].rsplit('_', 1)[0]}.csv")
        lines += ["", f"-- {block} (mean +/- sd across datasets) --"]
        for m in order:
            cells = " & ".join(
                "--" if np.isnan(stat.loc[m, (k, 'mean')])
                else f"${stat.loc[m, (k, 'mean')]:.2f} \\pm {stat.loc[m, (k, 'sd')]:.2f}$"
                for k in metrics)
            lines.append(f"\t{TEX.get(m, m)} & {cells} \\\\")
    txt = "\n".join(lines)
    (out / "pooled_latex_rows.txt").write_text(txt + "\n")
    print(txt)


# ------------------------------------------------- observed vs predicted

def obs_vs_pred(summary, battery, out):
    slopes = summary[summary.metric == "u1_slope"][["dataset", "measure", "value"]]
    th = battery[["dataset", "measure", "L_eff", "theory_slope"]]
    d = slopes.merge(th, on=["dataset", "measure"]).rename(columns={"value": "observed"})
    d = d[d.theory_slope.notna() & d.measure.isin(["KAD1-L7", "KAD2-L7", "KAD1", "KAD2"])]
    d["ratio"] = d.observed / d.theory_slope
    d.to_csv(out / "u1_obs_vs_pred.csv", index=False)
    s = d.groupby("measure").apply(lambda g: pd.Series({
        "n": len(g), "mean_obs": g.observed.mean(), "mean_pred": g.theory_slope.mean(),
        "mean_ratio": g.ratio.mean(), "mae": (g.observed - g.theory_slope).abs().mean(),
        "corr": g.observed.corr(g.theory_slope) if g.theory_slope.nunique() > 1 else np.nan}),
        include_groups=False)
    s.to_csv(out / "u1_obs_vs_pred_summary.csv")
    print("\n-- U1: observed vs predicted slope (Proposition 2) --")
    print(s.round(3).to_string())
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    for m, c in (("KAD1-L7", "#6baed6"), ("KAD2-L7", "#08306b")):
        g = d[d.measure == m]
        ax.scatter(g.theory_slope, g.observed, s=22, color=c, label=m, alpha=0.85)
    lim = [0, max(0.6, d.observed.max() * 1.05)]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Predicted slope (Prop. 2, window actually used)")
    ax.set_ylabel("Observed median slope")
    ax.legend(frameon=False); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "fig_u1_obs_vs_pred.png", dpi=200)
    fig.savefig(out / "fig_u1_obs_vs_pred.pdf"); plt.close(fig)


# ---------------------------------------------------------------- figures

def _style(i, m):
    cmap = plt.get_cmap("tab20")
    return dict(color=cmap(i % 20), ls="--" if ("%" in m or m.endswith("L7")) else "-", lw=1.3)


def figures(data, summary, out):
    names = [m for m in cu.ORDER if m in set(data["u2"].measure)]
    # U2: inflation vs eps, median across datasets of the dataset means
    u2 = data["u2"]
    dm = u2.groupby(["dataset", "measure", "eps"]).rel_infl.mean().reset_index()
    med = dm.groupby(["measure", "eps"]).rel_infl.median().reset_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, m in enumerate(names):
        g = med[(med.measure == m) & (med.eps > 0)]
        ax.plot(g.eps, g.rel_infl, label=m, marker="o", ms=2.5, **_style(i, m))
    ax.set_yscale("log"); ax.set_xlabel("Contamination fraction")
    ax.set_ylabel("Relative inflation (median over datasets)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(alpha=0.3, which="both")
    ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_u2_inflation.png", dpi=200)
    fig.savefig(out / "fig_u2_inflation.pdf"); plt.close(fig)

    # U3: preservation vs eps, both filters
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (flag, ttl) in zip(axes, (("in_joint", "joint filter"),
                                      ("in_permeasure", "per-measure filter"))):
        sub = data["u3"][data["u3"][flag]]
        pm = (sub.groupby(["dataset", "measure", "eps"]).preserved.mean().reset_index()
                 .groupby(["measure", "eps"]).preserved.mean().reset_index())
        for i, m in enumerate(names):
            g = pm[pm.measure == m]
            ax.plot(g.eps, g.preserved, label=m, marker="o", ms=2.5, **_style(i, m))
        ax.set_title(ttl, fontsize=9); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_xlabel("Contamination fraction")
    axes[0].set_ylabel("Preservation rate (mean over datasets)")
    axes[0].legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(1.05, -0.14), frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_u3_preservation.png", dpi=200)
    fig.savefig(out / "fig_u3_preservation.pdf"); plt.close(fig)

    # boxplots across datasets
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric, ttl, log in ((axes[0], "u2_inf10", "U2 inflation at 10 %", True),
                                 (axes[1], "u3j_auc", "U3 AUC, joint filter", False),
                                 (axes[2], "u3m_auc", "U3 AUC, per-measure filter", False)):
        t = table_for(summary, metric)
        t = t[[m for m in names if m in t.columns]]
        ax.boxplot([t[m].dropna().values for m in t.columns], vert=False,
                   tick_labels=list(t.columns), showfliers=True,
                   flierprops=dict(markersize=2.5))
        if log:
            ax.set_xscale("log")
        ax.set_title(ttl, fontsize=9); ax.grid(alpha=0.3); ax.invert_yaxis()
        ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(out / "fig_boxplots.png", dpi=200)
    fig.savefig(out / "fig_boxplots.pdf"); plt.close(fig)


# ------------------------------------------------- synthetic vs UCR

def synthetic_vs_ucr(summary, out):
    if not SYN_DIR.exists():
        print("  [skip] no synthetic-study outputs")
        return
    s1 = pd.read_csv(SYN_DIR / "s1_slopes.csv").set_index("measure").slope_mean
    s2 = pd.read_csv(SYN_DIR / "s2_table.csv").set_index("measure")["mean_e0.1"]
    s3 = pd.read_csv(SYN_DIR / "s3_table.csv").set_index("measure").auc
    syn = {"slope": s1, "infl10": s2, "auc": s3}
    ucr = {"slope": table_for(summary, "u1_slope").median(),
           "infl10": table_for(summary, "u2_inf10").median(),
           "auc": table_for(summary, "u3j_auc").median(),
           "auc_m": table_for(summary, "u3m_auc").median()}
    rows = []
    for s_name, u_name in SYN_MAP.items():
        rows.append({"measure": s_name, "ucr_name": u_name,
                     "slope_syn": s1.get(s_name), "slope_ucr": ucr["slope"].get(u_name),
                     "infl10_syn": s2.get(s_name), "infl10_ucr": ucr["infl10"].get(u_name),
                     "auc_syn": s3.get(s_name), "auc_ucr_joint": ucr["auc"].get(u_name),
                     "auc_ucr_permeasure": ucr["auc_m"].get(u_name)})
    df = pd.DataFrame(rows)
    for c in ("slope_syn", "slope_ucr", "infl10_syn", "infl10_ucr"):
        df["rank_" + c] = df[c].rank()                          # low = good
    for c in ("auc_syn", "auc_ucr_joint", "auc_ucr_permeasure"):
        df["rank_" + c] = (-df[c]).rank()                       # high = good
    df.to_csv(out / "synthetic_vs_ucr.csv", index=False)
    rho = []
    for a, b in (("slope_syn", "slope_ucr"), ("infl10_syn", "infl10_ucr"),
                 ("auc_syn", "auc_ucr_joint"), ("auc_syn", "auc_ucr_permeasure")):
        ok = df[[a, b]].dropna()
        r, p = spearmanr(ok[a], ok[b]) if len(ok) > 3 else (np.nan, np.nan)
        rho.append({"synthetic": a, "ucr": b, "n": len(ok), "spearman": r, "p": p})
    rho = pd.DataFrame(rho)
    rho.to_csv(out / "synthetic_vs_ucr_spearman.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n-- Synthetic study vs UCR (median over datasets); DTW: synthetic = unconstrained, UCR = tuned window --")
    print(df.drop(columns=[c for c in df.columns if c.startswith("rank_")]).round(3).to_string(index=False))
    print(rho.round(3).to_string(index=False))


# ------------------------------------------------------------------- main

def main(names, tag):
    out = cu.agg_dir(tag)
    out.mkdir(parents=True, exist_ok=True)
    data, meta = load(names)
    meta.to_csv(out / "meta.csv", index=False)
    battery = data["battery"]
    pd.set_option("display.width", 220)
    print(f"\n== Aggregation: {len(names)} datasets -> {out}")
    print(f"   B < 7 on: {meta.loc[meta.B_lt_7, 'dataset'].tolist()}")
    print(f"   joint triplets kept (min / median / max of {cu.N_PAIRS}): "
          f"{meta.n_joint.min()} / {meta.n_joint.median():.0f} / {meta.n_joint.max()}")
    summary = summarise(data)
    summary.to_csv(out / "summary_per_dataset.csv", index=False)
    fr = statistics(summary, out)
    print("\n-- Friedman tests and best mean rank --")
    print(fr[["metric", "n_datasets", "friedman_p", "best", "best_rank"]].round(4).to_string(index=False))
    pooled(summary, out)
    obs_vs_pred(summary, battery, out)
    figures(data, summary, out)
    synthetic_vs_ucr(summary, out)
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--tag", default="custom")
    a = ap.parse_args()
    main(a.datasets, a.tag)
