"""Section 6.1, single-outlier growth: table tab:scenario-single-ratio and the numbers quoted in the text.

Scenario code: experiments/scenarios/s61_single_outlier.py.
"""
import numpy as np
import pandas as pd

from paper import section6_stats as S
from paper.latex import render, tight
from paper.section6_stats import SCEN, NN, EPS3, THEORY, med_iqr, ranks, friedman, paired, nz


def table(sc, n, pre):
    order = sc.slope.median().sort_values().index
    rows = []
    for m in order:
        th = f"${THEORY[m]:.2f}$" if m in ("KAD1-L7", "KAD2-L7") else ("$1$" if m in THEORY else "--")
        rows.append([SCEN[m], med_iqr(sc.slope[m]), th, *(med_iqr(sc.rel[a][m]) for a in (4, 8, 16))])
    t3 = render("table*", rf"Single-outlier growth on ${n}$ UCR datasets ({pre} series, pairs drawn from the test split): "
                r"asymptotic slope of $\Delta\mathcal{D}$ against $M$ (estimated over $M \geq 8$) with its theoretical value from "
                r"Proposition~\ref{prop:resistance} (given for the $L=7$ setting only), and relative distance inflation "
                r"$\Delta\mathcal{D}/\mathcal{D}(\mathbf{x},\mathbf{y})$ at outlier magnitude $M=4$, $8$, $16$ standard deviations. "
                r"Median [IQR] across datasets of the per-dataset median over $40$ pairs. Lower is more resistant.",
                "tab:scenario-single-ratio", "lrrrrr",
                ["Measure", "Slope", "Theory", "$M=4$", "$M=8$", "$M=16$"], rows)
    return tight(t3, r"\footnotesize", "3pt")


def claims(add, sc, nn, fmt, p_fmt, k1, k2, acc_set):
    """Numbers quoted in the text of the section (one line per claim)."""
    meta = sc.meta
    s = sc.slope
    add("6.1", "median slope KAD1 (L7), KAD2 (L7)", f"{fmt(s[k1].median())}, {fmt(s[k2].median())}")
    add("6.1", "median slope KAD1 / KAD2 (tuned), extra", f"{fmt(s['KAD1'].median())}, {fmt(s['KAD2'].median())}")
    p1 = paired(s, k1, False)
    add("6.1", f"KAD1 slope smaller than ED on N of {len(s)}", f"{p1.loc['ED', 'wins']}")
    base = ["Manhattan", "DTW", "cDTW-L7", "MSM", "ERP"]
    add("6.1", "KAD1 slope smaller than every other lock-step/elastic baseline: min wins, max p_Holm",
        f"{p1.loc[base, 'wins'].min()}, p={p_fmt(p1.loc[base, 'p_holm'].max())}")
    p2 = paired(s, k2, False)
    add("6.1", "KAD2 slope smaller than ED and the baselines: min wins over ED+baselines, max p_Holm",
        f"{p2.loc[['ED'] + base, 'wins'].min()}, p={p_fmt(p2.loc[['ED'] + base, 'p_holm'].max())}")
    add("6.1", "KAD1 vs KAD2 slope, p_Holm", f"{p_fmt(p1.loc[k2, 'p_holm'])} (wins {p1.loc[k2, 'wins']}, losses {p1.loc[k2, 'losses']})")
    r16 = sc.rel[16].median()
    add("6.1", "median relative inflation at M=16: KAD1, Manhattan, ERP", f"{fmt(r16[k1])}, {fmt(r16['Manhattan'])}, {fmt(r16['ERP'])}")
    add("6.1", "median relative inflation at M=16: MSM, StrawMed, StrawMean", f"MSM {fmt(r16['MSM'])}, StrawMed {fmt(r16['StrawMed'])}, StrawMean {fmt(r16['StrawMean'])}")
    add("6.1", "median relative inflation at M=16: ED, DTW, cDTW", f"ED {fmt(r16['ED'])}, DTW {fmt(r16['DTW'])}, cDTW {fmt(r16['cDTW-L7'])}")
    for m, name, dr in ((k1, "KAD1", "median 1.32, range 1.00-2.03"), (k2, "KAD2", "median 0.63, range 0.25-0.99")):
        r = sc.ratio[m].dropna()
        near, far = (r - 1).abs().idxmin(), (r - 1).abs().idxmax()
        add("6.1", f"observed/predicted slope {name}: median, range", f"median {fmt(r.median())}, range {fmt(r.min())}-{fmt(r.max())}; nearest to 1: {near} ({fmt(r[near])}), furthest: {far} ({fmt(r[far])})")
    r1, r2 = sc.ratio[k1], sc.ratio[k2]
    add("6.1", "KAD1 observed >= predicted in every dataset / KAD2 observed <= predicted in every dataset",
        f"{(r1 >= 1 - 1e-9).sum()} of {r1.notna().sum()} / {(r2 <= 1 + 1e-9).sum()} of {r2.notna().sum()}")
    for ds_list, claim, dr in ((["Wine", "Meat", "Adiac"], "(v1) smooth datasets Wine, Meat, Adiac: ratios KAD1 / KAD2", "1.00-1.02 / 0.98-0.99"),
                               (["ShapeletSim", "WordSynonyms", "ToeSegmentation2"], "(v1) rough datasets ShapeletSim, WordSynonyms, ToeSegmentation2: ratios KAD1 / KAD2", "(furthest)")):
        ds_list = [d for d in ds_list if d in r1.index]
        if not ds_list:
            continue
        a = ", ".join(f"{d} {fmt(r1[d])}" for d in ds_list)
        b = ", ".join(f"{d} {fmt(r2[d])}" for d in ds_list)
        add("6.1", claim, f"{a} / {b}")
    for m, v in (("MSM", 1), ("ERP", 1), ("LCSS", 0), ("EDR", 0)):
        add("6.1", f"slope of {m} equals {v} in every dataset: max |slope - {v}|", f"{(s[m] - v).abs().max():.2g}")
