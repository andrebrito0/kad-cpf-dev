"""Raw (not normalised) against z-normalised series: comparison of the two regimes.

    python -m paper.compare [--out results/paper/normalisation]

Scenarios (13 measures, results/scenarios_*/compact) and 1-NN under contamination (13 measures, results/benchmark*),
on all 50 datasets and on the datasets that are not already z-normalised (data/dataset_normalisation.csv).
For each outcome: the median across datasets per measure in both regimes, the paired Wilcoxon test of the two regimes across
datasets (Holm over measures), the Spearman correlation of the orderings of the measures (by median), and KAD1 with L = 7
against Manhattan, LCSS, EDR, MSM and DTW in each regime (wins-ties-losses and Holm-adjusted p; "verdict changes" marks a
change of better / worse / not different at p < 0.05).

Writes B_raw_vs_znorm_all50.md, B_raw_vs_znorm_notnormalised.md, the per-measure and KAD1-position CSVs and scatter plots.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests

from config import ROOT, RESULTS_DIR
from paper import section6_stats as S
from paper.section6_stats import paired
from paper.figstyle import STYLE2 as STYLE

OUT = RESULTS_DIR / "paper" / "normalisation"
BENCH_Z = RESULTS_DIR / "benchmark" / "scope50_test_spike_mag6"
BENCH_R = RESULTS_DIR / "benchmark_raw"
EXTRA_Z = RESULTS_DIR / "benchmark_L7"
EXTRA_R = RESULTS_DIR / "benchmark_raw_L7"
OTHERS = ["Manhattan", "LCSS", "EDR", "MSM", "DTW"]
# outcome -> (label, higher_is_better)
SC_OUT = {"u1_slope": ("U1 slope", False), "u1_rel16": ("U1 rel. dD at M=16", False),
          "u2_5": ("U2 inflation 5%", False), "u2_10": ("U2 inflation 10%", False), "u2_20": ("U2 inflation 20%", False),
          "u3_5": ("U3 preservation 5%", True), "u3_10": ("U3 preservation 10%", True),
          "u3_20": ("U3 preservation 20%", True), "u3_auc": ("U3 AUC", True)}
NN_OUT = {"nn_acc": ("1-NN clean accuracy", True), "nn_drop5": ("1-NN rel. drop 5%", False),
          "nn_drop10": ("1-NN rel. drop 10%", False), "nn_drop20": ("1-NN rel. drop 20%", False)}


def scen_tables(sc):
    return {"u1_slope": sc.slope, "u1_rel16": sc.rel[16],
            "u2_5": sc.infl[0.05], "u2_10": sc.infl[0.10], "u2_20": sc.infl[0.20],
            "u3_5": sc.pres["joint"][0.05], "u3_10": sc.pres["joint"][0.10], "u3_20": sc.pres["joint"][0.20],
            "u3_auc": sc.auc["joint"]}


def nn_tables(nn):
    return {"nn_acc": nn.acc[0.0], "nn_drop5": nn.drop[0.05], "nn_drop10": nn.drop[0.10], "nn_drop20": nn.drop[0.20]}


def compare(ta, tb, outcomes, la, lb, ref, subset=None):
    """ta, tb: {outcome: DataFrame(dataset x measure)} for the two settings."""
    rows, pos = [], []
    for k, (label, hb) in outcomes.items():
        a, b = ta[k], tb[k]
        common = a.index.intersection(b.index)
        if subset is not None:
            common = common.intersection(subset)
        a, b = a.loc[common], b.loc[common]
        ms = [m for m in a.columns if m in b.columns]
        ps = []
        for m in ms:
            d = (b[m] - a[m]).dropna()
            nz = d[d != 0]
            ps.append(wilcoxon(nz).pvalue if len(nz) > 1 else 1.0)
        ph = multipletests(ps, method="holm")[1]
        ma, mb = a[ms].median(), b[ms].median()
        rho = spearmanr(ma.values, mb.values)[0] if len(ms) > 2 else np.nan
        for m, p_raw, p_h in zip(ms, ps, ph):
            rows.append(dict(outcome=label, measure=m, n=len(common), **{f"median_{la}": ma[m], f"median_{lb}": mb[m],
                             "p_holm_paired": p_h}, spearman_rankings=rho))
        # position of the reference against the others in each setting
        pa = paired(a[ms].dropna(), ref, hb)
        pb = paired(b[ms].dropna(), ref, hb)
        for m in OTHERS:
            if m in pa.index and m in pb.index:
                sa = f"{int(pa.loc[m, 'wins'])}-{int(pa.loc[m, 'ties'])}-{int(pa.loc[m, 'losses'])} (p={pa.loc[m, 'p_holm']:.2g})"
                sb = f"{int(pb.loc[m, 'wins'])}-{int(pb.loc[m, 'ties'])}-{int(pb.loc[m, 'losses'])} (p={pb.loc[m, 'p_holm']:.2g})"
                def verdict(r):
                    return 0 if r.p_holm >= 0.05 else (1 if r.wins > r.losses else -1)
                chg = verdict(pa.loc[m]) != verdict(pb.loc[m])
                pos.append(dict(outcome=label, reference=ref, versus=m, n=len(common),
                                **{la: sa, lb: sb}, verdict_changes=chg))
    return pd.DataFrame(rows), pd.DataFrame(pos)


def write(tag, sections, la, lb, note):
    OUT.mkdir(parents=True, exist_ok=True)
    md = [f"# {tag}", "", note, ""]
    for name, (diff, pos) in sections.items():
        diff.to_csv(OUT / f"{tag}_{name}_measures.csv", index=False)
        pos.to_csv(OUT / f"{tag}_{name}_kad1_position.csv", index=False)
        md += [f"## {name}", "",
               "Spearman correlation of the measure rankings (median across datasets), and the number of measures whose "
               f"{la} vs {lb} values differ (paired Wilcoxon, Holm over measures, p < 0.05):", "",
               "| outcome | n datasets | Spearman | measures that differ |", "|---|---|---|---|"]
        for o, g in diff.groupby("outcome", sort=False):
            md.append(f"| {o} | {g.n.iloc[0]} | {g.spearman_rankings.iloc[0]:.3f} | {(g.p_holm_paired < .05).sum()} of {len(g)} |")
        md += ["", f"KAD1 against Manhattan, LCSS, EDR, MSM, DTW (wins-ties-losses of KAD1, p_Holm), {la} | {lb}; a verdict "
               "is 'better', 'worse' or 'not different' at p_Holm < 0.05:", "",
               f"| outcome | versus | {la} | {lb} | verdict changes |", "|---|---|---|---|---|"]
        for _, r in pos.iterrows():
            md.append(f"| {r.outcome} | {r.versus} | {r[la]} | {r[lb]} | {'**yes**' if r.verdict_changes else 'no'} |")
        md.append("")
    (OUT / f"{tag}.md").write_text("\n".join(md))
    print("wrote", OUT / f"{tag}.md")


def scatter(tag, diff_by_name, la, lb, keys):
    fig, axes = plt.subplots(1, len(keys), figsize=(3.0 * len(keys), 3.0))
    d = diff_by_name
    for ax, k in zip(np.atleast_1d(axes), keys):
        g = d[d.outcome == k]
        for _, r in g.iterrows():
            st = STYLE.get(r.measure) or STYLE.get({"cDTW-L": "cDTW-L7"}.get(r.measure, ""), None)
            c = st[1] if st else "#888888"
            ax.scatter(r[f"median_{la}"], r[f"median_{lb}"], color=c, s=22, zorder=3)
            ax.annotate(st[0] if st else r.measure, (r[f"median_{la}"], r[f"median_{lb}"]), fontsize=5, xytext=(2, 2), textcoords="offset points")
        lo = min(g[f"median_{la}"].min(), g[f"median_{lb}"].min()); hi = max(g[f"median_{la}"].max(), g[f"median_{lb}"].max())
        ax.plot([lo, hi], [lo, hi], color="#999999", lw=.7, ls="--", zorder=1)
        ax.set_title(k, fontsize=8); ax.set_xlabel(la, fontsize=7); ax.set_ylabel(lb, fontsize=7)
        ax.tick_params(labelsize=6); ax.grid(alpha=.25, lw=.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / f"{tag}_scatter.pdf", bbox_inches="tight")
    plt.close(fig)


def part_B():
    OUT.mkdir(parents=True, exist_ok=True)
    notn = pd.read_csv(ROOT / "data" / "dataset_normalisation.csv")
    sub = pd.Index(notn[~notn.already_normalised].dataset)
    z = S.Scenarios(RESULTS_DIR / "scenarios_znorm", "test", "znorm")
    r = S.Scenarios(RESULTS_DIR / "scenarios_raw", "test", "raw")
    nz, nr = S.OneNN(BENCH_Z, EXTRA_Z), S.OneNN(BENCH_R, EXTRA_R)
    for tag, subset, note in (("B_raw_vs_znorm_all50", None, "All 50 datasets."),
                              ("B_raw_vs_znorm_notnormalised", sub, f"The {len(sub)} datasets that are not already z-normalised: {', '.join(sub)}.")):
        d1, p1 = compare(scen_tables(z), scen_tables(r), SC_OUT, "znorm", "raw", "KAD1-L7", subset)
        d2, p2 = compare(nn_tables(nz), nn_tables(nr), NN_OUT, "znorm", "raw", "KAD1-L7", subset)
        write(tag, {"scenarios (13 measures)": (d1, p1), "1-NN benchmark (13 measures)": (d2, p2)}, "znorm", "raw",
              "Raw against z-normalised series, pairs / triplets from the test split. " + note)
        scatter(tag + "_scenarios", d1, "znorm", "raw", ["U1 slope", "U2 inflation 10%", "U3 AUC"])
        scatter(tag + "_1nn", d2, "znorm", "raw", ["1-NN clean accuracy", "1-NN rel. drop 10%", "1-NN rel. drop 20%"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT), help="output folder (default results/paper/normalisation)")
    OUT = Path(ap.parse_args().out)
    part_B()
