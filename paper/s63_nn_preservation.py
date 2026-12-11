"""Section 6.3, nearest-neighbour preservation: table tab:scenario-nn and the numbers quoted in the text.

Scenario code: experiments/scenarios/s63_nn_preservation.py.
"""
import numpy as np
import pandas as pd

from paper import section6_stats as S
from paper.latex import render, tight
from paper.section6_stats import SCEN, NN, EPS3, THEORY, med_iqr, ranks, friedman, paired, nz


def table(sc, n, pre):
    order = sc.auc["joint"].median().sort_values(ascending=False).index
    rows = [[SCEN[m], *(med_iqr(sc.pres["joint"][e][m]) for e in EPS3), med_iqr(sc.auc["joint"][m])]
            for m in order]
    t5 = render("table*", r"Median values (IQR between square brackets) of the per-dataset mean preservation rate over $40$ triplets "
                r"for outlier fraction $\varepsilon \in \{0.05, 0.10, 0.20\}$, and area under the preservation curve (AUC), "
                rf"on ${n}$ UCR datasets ({pre} series).",
                "tab:scenario-nn", "lcccc",
                ["Measure", *[r"$\varepsilon=0.05$", r"$\varepsilon=0.10$", r"$\varepsilon=0.20$"], "AUC"], rows, group=(1, 3, "Outlier fraction"))
    return tight(t5, r"\small", "4pt")


def claims(add, sc, nn, fmt, p_fmt, k1, k2, acc_set):
    """Numbers quoted in the text of the section (one line per claim)."""
    meta = sc.meta
    add("6.3", "all datasets reached 40 joint triplets; median draws", f"{(meta.n_joint >= 40).sum()} of {len(meta)}, median {meta.draws.median():.0f}")
    au_j, au_m = sc.auc["joint"].median(), sc.auc["perm"].median()
    add("6.3", "per-measure filter: median AUC KAD1 / EDR (joint -> per-measure)", f"KAD1 {fmt(au_j[k1])} -> {fmt(au_m[k1])}; EDR {fmt(au_j['EDR'])} -> {fmt(au_m['EDR'])}")
    pj = sc.pres["joint"]
    add("6.3", "median preservation of KAD1 at 5 % and 10 %", f"{fmt(pj[0.05][k1].median())}, {fmt(pj[0.10][k1].median())}")
    add("6.3", "median preservation at 10 %: Manhattan, ERP, KAD2 (L7)", f"{fmt(pj[0.10]['Manhattan'].median())}, {fmt(pj[0.10]['ERP'].median())}, {fmt(pj[0.10][k2].median())}")
    add("6.3", "median preservation at 10 %: MSM, ED, DTW, cDTW (v1: none)", ", ".join(f"{m} {fmt(pj[0.10][m].median())}" for m in ("MSM", "ED", "DTW", "cDTW-L7")))
    add("6.3", "median preservation at 10 % and AUC: StrawMed, StrawMean", ", ".join(f"{m} {fmt(pj[0.10][m].median())} / {fmt(au_j[m])}" for m in S.STRAW))
    pa = paired(sc.auc["joint"], k1, True)
    add("6.3", "KAD1 AUC higher than every accumulating measure: min wins, max p_Holm", f"{pa.loc[acc_set, 'wins'].min()}, p={p_fmt(pa.loc[acc_set, 'p_holm'].max())}")
    add("6.3", "median AUC EDR, LCSS", f"{fmt(au_j['EDR'])}, {fmt(au_j['LCSS'])}")
    for m in ("EDR", "LCSS"):
        add("6.3", f"{m} AUC higher than KAD1's on N datasets, p_Holm", f"{int(pa.loc[m, 'losses'])}, p={p_fmt(pa.loc[m, 'p_holm'])}")
    add("6.3", "(extra) KAD1 tuned AUC median and KAD2 tuned", f"{fmt(au_j['KAD1'])}, {fmt(au_j['KAD2'])}")
