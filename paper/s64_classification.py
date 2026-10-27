"""Section 6.4, 1-NN classification under contamination: tables tab:ucr-1nn and tab:ucr-kad1-tests and the numbers quoted in the text.

Experiment code: experiments/benchmark/benchmark.py (results/benchmark, results/benchmark_L7).
"""
import numpy as np
import pandas as pd

from paper import section6_stats as S
from paper.latex import render, tight
from paper.section6_stats import SCEN, NN, EPS3, THEORY, med_iqr, ranks, friedman, paired, nz


def tables(nn, pre):
    acc0 = nn.acc[0.0]
    order = pd.Series({m: nn.drop[0.2][m].mean() for m in NN}).sort_values().index
    rows = []
    for m in order:
        cells = [nz(f"{100 * nn.drop[e][m].mean():.1f}") for e in (0.05, 0.1, 0.2)]
        rows.append([NN[m], f"{acc0[m].mean():.3f}", *cells])
    nds = len(nn.names)
    t6 = render("table", rf"1-NN classification on ${nds}$ UCR datasets ({pre} series): mean clean test accuracy and mean relative "
                r"accuracy drop (\%) at $\varepsilon = 5\%$, $10\%$, $20\%$, over the $13$ measures. Lower drop is better.",
                "tab:ucr-1nn", r"lrrrr", ["Measure", "Clean acc.", r"Drop, $5\%$", r"Drop, $10\%$", r"Drop, $20\%$"], rows)
    # ---- Table 7: KAD1 (L = 7) against each other measure (replaces the rank / CD summary)
    ref = "KAD1-L7"
    pc = S.paired(acc0, ref, True)
    pdrop = {e: S.paired(nn.drop[e], ref, False) for e in (0.05, 0.1, 0.2)}

    def cell(r):
        p = r.p_holm
        ps = r"$<0.001$" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")
        return f"{int(r.wins)}--{int(r.ties)}--{int(r.losses)} ({ps})"
    rows = []
    for m in order:
        if m == ref:
            continue
        rows.append([NN[m], cell(pc.loc[m]), *(cell(pdrop[e].loc[m]) for e in (0.05, 0.1, 0.2))])
    t7 = render("table*", rf"\texttt{{KAD$_1$}} ($L=7$) compared with each of the other $12$ measures in 1-NN classification on ${nds}$ UCR datasets ({pre} series). "
                r"Each cell has the form $a$--$b$--$c$ ($p$). Here $a$ is the number of datasets on which \texttt{KAD$_1$} ($L=7$) is better than the measure in that row "
                r"(higher clean accuracy, or smaller relative accuracy drop at the given $\varepsilon$), $b$ the number of datasets on which the two have exactly the same value, "
                r"and $c$ the number on which \texttt{KAD$_1$} ($L=7$) is worse, so that $a+b+c=50$. The value $p$ is the $p$-value of a two-sided Wilcoxon signed-rank test "
                r"on the $50$ paired differences, with Holm's correction over the $12$ rows of the column; the difference is significant at the $5\%$ level when $p < 0.05$. "
                r"Datasets with equal values are not used by the test.",
                "tab:ucr-kad1-tests", "lrrrr", ["Measure", "Clean acc.", r"Drop, $5\%$", r"Drop, $10\%$", r"Drop, $20\%$"], rows)
    return t6, tight(t7, r"\footnotesize", "3pt")


def claims(add, sc, nn, fmt, p_fmt, k1, k2, acc_set):
    """Numbers quoted in the text of the section (one line per claim)."""
    meta = sc.meta
    acc0, drop = nn.acc[0.0], nn.drop
    ref = "KAD1"
    rk = {e: ranks(drop[e], False) for e in drop}
    add("6.4", "KAD1 best mean rank on the drop at every eps", ", ".join(f"{e}: best={rk[e].idxmin()} ({rk[e].min():.1f})" for e in rk))
    add("6.4", "KAD1 mean drop (%) at 5/10/20", ", ".join(fmt(100 * drop[e][ref].mean(), 1) for e in drop))
    pw = {e: paired(drop[e], ref, False) for e in drop}
    g1 = ["ED", "DTW", "cDTW-L", "KAD2"]
    add("6.4", "vs ED, DTW, cDTW, KAD2: significantly smaller drop at every eps, max p_Holm", f"{max(pw[e].loc[g1, 'p_holm'].max() for e in drop):.2g}")
    g2 = ["Manhattan", "MSM", "TWE", "ERP", "LCSS"]
    add("6.4", "vs Manhattan, MSM, TWE, ERP, LCSS: not significant at eps<=10 % (min p_Holm over 5/10 %)", f"{min(pw[e].loc[g2, 'p_holm'].min() for e in (0.05, 0.1)):.2g}")
    add("6.4", "same, at eps = 20 %: max p_Holm", f"{pw[0.2].loc[g2, 'p_holm'].max():.2g}")
    add("6.4", "vs EDR: min p_Holm over eps", f"{min(pw[e].loc['EDR', 'p_holm'] for e in drop):.2g}")
    pc = paired(acc0, ref, True)
    add("6.4", "clean accuracy KAD1 / Manhattan, p_Holm", f"{acc0[ref].mean():.3f} / {acc0['Manhattan'].mean():.3f}, p={p_fmt(pc.loc['Manhattan', 'p_holm'])}")
    add("6.4", "KAD1 more accurate than ED and KAD2: max p_Holm", f"{pc.loc[['ED', 'KAD2'], 'p_holm'].max():.2g}")
    el = ["DTW", "cDTW-L", "MSM", "TWE", "ERP"]
    add("6.4", "elastic mean clean accuracy range; max p_Holm", f"{acc0[el].mean().min():.3f}-{acc0[el].mean().max():.3f}, p<={pc.loc[el, 'p_holm'].max():.2g}")
    add("6.4", "EDR mean clean accuracy, p_Holm", f"{acc0['EDR'].mean():.3f}, p={p_fmt(pc.loc['EDR', 'p_holm'])}")
    add("6.4", "LCSS vs KAD1 clean accuracy, p_Holm", p_fmt(pc.loc['LCSS', 'p_holm']))
    raw = nn.raw
    k1 = raw[(raw.measure == "KAD1") & (raw.eps == raw.eps.min()) & (raw.seed_rep == 0)]
    add("6.4", "KAD1 tuning ended in a tie in N of 50 datasets", f"{(k1.n_tied > 1).sum()} of {k1.dataset.nunique()}")
    df = nn.df
    a0 = df[np.isclose(df.eps, 0)].pivot_table(index="dataset", columns="measure", values="test_acc")
    a2 = df[np.isclose(df.eps, 0.2)].pivot_table(index="dataset", columns="measure", values="test_acc")
    fx = {m: 100 * ((a0[m] - a2[m]) / a0[m].where(a0[m] > 0)).mean() for m in ("KAD1-2.5%", "KAD1-5%")}
    add("6.4", "fixed windows (2.5 %, 5 %): mean drop at eps=20 %", ", ".join(f"{m} {fmt(v, 1)} %" for m, v in fx.items()))

    r7 = "KAD1-L7"
    add("6.4+", "KAD1 (L=7) and KAD2 (L=7): mean clean accuracy", f"{acc0[r7].mean():.3f}, {acc0['KAD2-L7'].mean():.3f} (tuned: {acc0['KAD1'].mean():.3f}, {acc0['KAD2'].mean():.3f})")
    add("6.4+", "KAD1 (L=7): mean drop (%) at 5/10/20 and best mean rank of the drop at every eps", ", ".join(fmt(100 * drop[e][r7].mean(), 1) for e in drop) + " | best=" + ", ".join(rk[e].idxmin() for e in rk))
    pw7 = {e: paired(drop[e], r7, False) for e in drop}
    for m in ("Manhattan", "LCSS", "EDR", "MSM", "DTW", "KAD1"):
        add("6.4+", f"KAD1 (L=7) against {m}: drop at 5/10/20 (wins-ties-losses, p_Holm)", "; ".join(f"{int(pw7[e].loc[m, 'wins'])}-{int(pw7[e].loc[m, 'ties'])}-{int(pw7[e].loc[m, 'losses'])} (p={pw7[e].loc[m, 'p_holm']:.2g})" for e in drop))
    pc7 = paired(acc0, r7, True)
    for m in ("Manhattan", "EDR", "LCSS", "KAD1"):
        add("6.4+", f"clean accuracy: KAD1 (L=7) against {m} (wins-ties-losses, p_Holm)", f"{int(pc7.loc[m, 'wins'])}-{int(pc7.loc[m, 'ties'])}-{int(pc7.loc[m, 'losses'])} (p={pc7.loc[m, 'p_holm']:.2g})")
