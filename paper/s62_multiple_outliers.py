"""Section 6.2, multiple point outliers: table tab:scenario-multipoint and the numbers quoted in the text.

Scenario code: experiments/scenarios/s62_multiple_outliers.py.
"""
import numpy as np
import pandas as pd

from paper import section6_stats as S
from paper.latex import render, tight
from paper.section6_stats import SCEN, NN, EPS3, THEORY, med_iqr, ranks, friedman, paired, nz


def table(sc, n, pre):
    order = sc.infl[0.10].median().sort_values().index
    rows = [[SCEN[m], *(med_iqr(sc.infl[e][m]) for e in EPS3)] for m in order]
    t4 = render("table*", r"Median values (IQR between square brackets) of the relative distance inflation "
                r"$(\mathcal{D}_{\varepsilon}-\mathcal{D})/\mathcal{D}$ for outlier fraction $\varepsilon \in \{0.05, 0.10, 0.20\}$. "
                rf"Values computed over $40$ pairs drawn from the test split across outlier fractions on ${n}$ UCR datasets ({pre} series).",
                "tab:scenario-multipoint", "lccc",
                ["Measure", *[r"$\varepsilon=0.05$", r"$\varepsilon=0.10$", r"$\varepsilon=0.20$"]], rows, group=(1, 3, "Outlier fraction"))
    return tight(t4, r"\small", "4pt")


def claims(add, sc, nn, fmt, p_fmt, k1, k2, acc_set):
    """Numbers quoted in the text of the section (one line per claim)."""
    meta = sc.meta
    fr = {e: friedman(sc.infl[e]) for e in EPS3}
    add("6.2", "Friedman p at eps = 5/10/20 % (inflation)", ", ".join(p_fmt(v) for v in fr.values()))
    pe = {e: paired(sc.infl[e], k1, False) for e in EPS3}
    acc9 = [m for m in acc_set]
    add("6.2", "KAD1 inflates less than Manhattan, ERP, MSM, ED, DTW, cDTW, KAD2 (L7): min wins over eps, max p_Holm",
        f"{min(pe[e].loc[acc9, 'wins'].min() for e in EPS3)}, p={p_fmt(max(pe[e].loc[acc9, 'p_holm'].max() for e in EPS3))}")
    i10 = sc.infl[0.10].median()
    add("6.2", "median inflation at 10 %: KAD1, Manhattan, ERP", f"{fmt(i10[k1])}, {fmt(i10['Manhattan'])}, {fmt(i10['ERP'])}")
    add("6.2", "ratio of Manhattan / ERP to KAD1 (about half)", f"{fmt(i10['Manhattan'] / i10[k1], 1)}, {fmt(i10['ERP'] / i10[k1], 1)}")
    add("6.2", "ratio MSM to KAD1 (v1: a quarter)", f"{fmt(i10['MSM'] / i10[k1], 1)}")
    add("6.2", "median inflation at 10 %: StrawMed, StrawMean", f"{fmt(i10['StrawMed'])}, {fmt(i10['StrawMean'])}")
    add("6.2", "ratio DTW, cDTW to KAD1 (a seventh to a ninth)", f"{fmt(i10['DTW'] / i10[k1], 1)}, {fmt(i10['cDTW-L7'] / i10[k1], 1)}")
    wk = [sum((sc.infl[e][k2] < sc.infl[e]['Manhattan']).dropna()) for e in EPS3]
    add("6.2", "KAD2 inflation lower than Manhattan's on N datasets at eps 5/10/20 %", ", ".join(map(str, wk)))
    for m, dn in (("EDR", 43), ("LCSS", 37)):
        r = pe[0.10].loc[m]
        add("6.2", f"{m} inflates less than KAD1 at 10 % on N datasets, p_Holm", f"{int(r.losses)}, p={p_fmt(r.p_holm)}")
