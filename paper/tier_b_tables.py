"""Tier B tables of the Supplementary Material: contamination variants (SAP amendment 01, tier B).

    python -m paper.tier_b_tables

Inputs: runs/B_variants_znorm/<tag>/<dataset>.csv (evaluation only, A's tuning, 3 seeds averaged within a dataset)
        and tier A (paths.ZN["bench"]) for the rank comparison.
Writes to runs/paper/supplement/tables/:
  S_B_<tag>.tex     per variant: mean clean accuracy and mean relative drop at 5/10/20 %, and KAD1 (L = 7) against
                    each measure, a-b-c (p_Holm), as in S_raw_1nn
  S_B_ranks.tex     mean rank of the drop at 10 % in A and in each variant, with Spearman's rho against A
Reported separately from A, never pooled (SAP amendment 01).
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import spearmanr

from paper import paths as P
from paper import section6_stats as S
from paper import supplement_tables as T
from paper.section6_stats import NN

REF = T.REF
VARIANTS = {
    "both_spike_mag6": r"training and test splits contaminated, isolated spikes of magnitude $6$",
    "test_burst_mag6": r"test split contaminated, bursts of $5$ consecutive points of magnitude $6$",
    "test_spike_mag3": r"test split contaminated, isolated spikes of magnitude $3$",
}
SHORTTAG = {"both_spike_mag6": "both", "test_burst_mag6": "burst", "test_spike_mag3": "mag. 3"}
EPS = (.05, .1, .2)


def t_variant(tag, desc, nn):
    a0 = nn.acc[0.0]
    order = pd.Series({m: T.at(nn.drop, .2)[m].mean() for m in NN}).sort_values().index
    pc = S.paired(a0, REF, True)
    pd_ = {e: S.paired(T.at(nn.drop, e), REF, False) for e in EPS}
    rows = []
    for m in order:
        cells = [T.num(a0[m].mean(), 3), *(T.num(100 * T.at(nn.drop, e)[m].mean(), 1) for e in EPS)]
        tests = ["--"] * 4 if m == REF else [T.wtl(pc.loc[m]), *(T.wtl(pd_[e].loc[m]) for e in EPS)]
        rows.append([NN[m], *cells])
        rows.append(["", *tests])
    n = len(nn.names)
    T.write(f"S_B_{tag}.tex", T.table(
        rf"1-NN classification under a contamination variant (tier B): {desc}; ${n}$ datasets, z-normalised, "
        r"parameters from the main benchmark, $3$ contamination seeds averaged within a dataset. First line of each "
        r"measure: mean clean accuracy and mean relative drop (\%); second line: \texttt{KAD$_1$} ($L=7$) against that "
        r"measure, $a$--$b$--$c$ ($p_{\mathrm{Holm}}$), as in Table~\ref{M-tab:ucr-kad1-tests}.",
        f"tab:S-B-{tag.replace('_', '-')}", "lrrrr",
        ["Measure", "Clean acc.", r"Drop, $5\%$", r"Drop, $10\%$", r"Drop, $20\%$"], rows,
        size=r"\scriptsize", pad="3pt"))


def mean_rank(drop10):
    return drop10[list(NN)].rank(axis=1, method="average").mean()


def t_ranks(nn_a, nn_b):
    ranks = {"A": mean_rank(T.at(nn_a.drop, .1))}
    for tag, nn in nn_b.items():
        ranks[SHORTTAG[tag]] = mean_rank(T.at(nn.drop, .1))
    r = pd.DataFrame(ranks).sort_values("A")
    rows = [[NN[m], *(T.num(v, 1) for v in r.loc[m])] for m in r.index]
    rho = [spearmanr(r["A"], r[c]).statistic for c in r.columns[1:]]
    rows += [r"\midrule", [r"Spearman $\rho$ with A", "--", *(T.num(x, 2) for x in rho)]]
    T.write("S_B_ranks.tex", T.table(
        r"Mean rank of the relative accuracy drop at $\varepsilon=10\%$ (lower is better) in the main benchmark (A) and "
        r"under each contamination variant (tier B: both splits contaminated; bursts; spikes of magnitude $3$), "
        r"and Spearman's correlation of each variant's ordering of the measures with A's.",
        "tab:S-B-ranks", "l" + "r" * len(r.columns), ["Measure", *r.columns], rows,
        size=r"\footnotesize", pad="4pt"))


def main():
    nn_a = S.OneNN(P.ZN["bench"])
    nn_b = {}
    for tag, desc in VARIANTS.items():
        nn_b[tag] = S.OneNN(P.B_VARIANTS / tag)
        t_variant(tag, desc, nn_b[tag])
    t_ranks(nn_a, nn_b)


if __name__ == "__main__":
    main()
