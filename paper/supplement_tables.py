"""Tables and figure of the Supplementary Material (Online Resource 1), from the shipped results.

    python -m paper.supplement_tables [--out results/paper/supplement]

Writes <out>/tables/*.tex (the files that supplementary.tex inputs) and <out>/figures/slope_ratio_vs_length.pdf.
Inputs (all in the repository):
  results/scenarios_znorm, results/scenarios_raw          compact summaries of the scenario runs
  results/benchmark/scope50_test_spike_mag6, results/benchmark_raw     1-NN benchmark with the tuned KAD (only L tuned, equal kernel, diamond support)
  results/benchmark_L7, results/benchmark_raw_L7          KAD1 and KAD2 with L = 7
  results/paper/normalisation                              raw against z-normalised (paper/compare.py)
  results/supplement_inputs/A_test_vs_pooled_*.csv        test-split against pooled sampling; the pooled run is not shipped
  data/shapes.json, data/dataset_normalisation.csv        series lengths and sizes, normalisation of the archive
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import argparse
from pathlib import Path

from config import ROOT, RESULTS_DIR
from experiments.benchmark import analyse
from paper import section6_stats as S
from paper.section6_stats import SCEN, NN, med_iqr

TAB = RESULTS_DIR / "paper" / "supplement" / "tables"
FIG = RESULTS_DIR / "paper" / "supplement" / "figures"
ZN = dict(scen=RESULTS_DIR / "scenarios_znorm",
          bench=RESULTS_DIR / "benchmark" / "scope50_test_spike_mag6",
          extra=RESULTS_DIR / "benchmark_L7", norm="znorm")
RAW = dict(scen=RESULTS_DIR / "scenarios_raw",
           bench=RESULTS_DIR / "benchmark_raw",
           extra=RESULTS_DIR / "benchmark_raw_L7", norm="raw")
NORM_CMP = RESULTS_DIR / "paper" / "normalisation"
SAMPLING_CMP = RESULTS_DIR / "supplement_inputs"
SHAPES = ROOT / "data" / "shapes.json"
NORMCHK = ROOT / "data" / "dataset_normalisation.csv"

SIMULATED = {"BME", "CBF", "ShapeletSim", "SmoothSubspace", "SyntheticControl", "UMD"}
SC_ORDER, NN_ORDER = list(SCEN), list(NN)
SHORT = {"KAD1-L7": r"$K_1^{7}$", "KAD2-L7": r"$K_2^{7}$", "KAD1": r"$K_1^{\ast}$", "KAD2": r"$K_2^{\ast}$",
         "Manhattan": "Man.", "ED": "ED", "DTW": "DTW", "cDTW-L7": "cDTW", "cDTW-L": "cDTW", "MSM": "MSM",
         "TWE": "TWE", "ERP": "ERP", "LCSS": "LCSS", "EDR": "EDR"}
KERN = {"equal": "E", "linear": "Lin", "gaussian": "G"}
REF = "KAD1-L7"


# ------------------------------------------------------------------ helpers

def write(name, text):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text(text + "\n")
    print("wrote", TAB / name)


def num(v, d):
    if pd.isna(v):
        return "--"
    s = f"{v:.{d}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace("-", "$-$")


def ptex(p):
    return r"$<0.001$" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")


def psci(p):
    if p == 0:
        return r"$<10^{-300}$"
    m, e = f"{p:.1e}".split("e")
    return rf"${m}\times 10^{{{int(e)}}}$"


def wtl(r):
    return f"{int(r.wins)}--{int(r.ties)}--{int(r.losses)} ({ptex(r.p_holm)})"


def lines(rows):
    return [r if isinstance(r, str) else " & ".join(r) + r" \\" for r in rows]


def table(caption, label, fmt, header, rows, size=r"\small", pad="4pt", pre=None):
    h = ([pre] if pre else []) + [" & ".join(header) + r" \\"]
    return "\n".join([r"\begin{table}[!ht]", r"\centering", rf"\caption{{{caption}}}\label{{{label}}}",
                      size + rf"\setlength{{\tabcolsep}}{{{pad}}}", rf"\begin{{tabular}}{{{fmt}}}", r"\toprule",
                      *h, r"\midrule", *lines(rows), r"\bottomrule", r"\end{tabular}",
                      r"\end{table}"])


def longtable(caption, label, fmt, header, rows, size=r"\footnotesize", pad="3pt", landscape=False, pre=None):
    n, h = len(header), (pre + "\n" if pre else "") + " & ".join(header) + r" \\"
    out = [r"\begin{landscape}"] if landscape else []
    out += [r"\begingroup", size, rf"\setlength{{\tabcolsep}}{{{pad}}}", rf"\begin{{longtable}}{{{fmt}}}",
            rf"\caption{{{caption}}}\label{{{label}}}\\", r"\toprule", h, r"\midrule", r"\endfirsthead",
            rf"\multicolumn{{{n}}}{{l}}{{\emph{{Table~\ref{{{label}}}, continued}}}}\\", r"\toprule", h, r"\midrule",
            r"\endhead", r"\midrule", rf"\multicolumn{{{n}}}{{r}}{{\emph{{Continued on next page}}}}\\", r"\endfoot",
            r"\bottomrule", r"\endlastfoot", *lines(rows), r"\end{longtable}", r"\endgroup"]
    if landscape:
        out.append(r"\end{landscape}")
    return "\n".join(out)


def by_name(index):
    return sorted(index, key=str.lower)


def at(d, e):
    """Value of dict d at the float key closest to e (eps keys are floats)."""
    return d[min(d, key=lambda k: abs(k - e))]


def bench_params(bench_dir, names, measures):
    parts = []
    for ds in names:
        d = pd.read_csv(bench_dir / f"{ds}.csv", usecols=["dataset", "measure", "eps", "seed_rep", "params", "n_tied"])
        d = d[(d.eps == d.eps.min()) & (d.seed_rep == 0) & d.measure.isin(measures)]
        parts.append(d.drop_duplicates("measure"))
    out = pd.concat(parts)
    out["params"] = out.params.apply(json.loads)
    return out.set_index(["dataset", "measure"])


def nn_tables(df, measures):
    sub = df[df.measure.isin(measures)]
    acc = {e: sub[np.isclose(sub.eps, e)].pivot_table(index="dataset", columns="measure", values="test_acc")[measures]
           for e in sorted(sub.eps.unique())}
    a0 = acc[0.0]
    drop = {e: (a0 - acc[e]) / a0.where(a0 > 0) for e in acc if e > 0}
    return acc, drop


# ------------------------------------------------------------------ S2: theory


def t_slope_theory(sc):
    obs1, obs2 = sc.slope["KAD1-L7"], sc.slope["KAD2-L7"]
    r1, r2 = sc.ratio["KAD1-L7"], sc.ratio["KAD2-L7"]
    th1, th2 = obs1 / r1, obs2 / r2
    leff = pd.read_csv(ZN["scen"] / "u1_obs_vs_pred.csv").query("measure == 'KAD1-L7'").set_index("dataset").L_eff
    rows = []
    for ds in by_name(sc.slope.index):
        rows.append([ds, str(int(leff[ds])), num(th1[ds], 3), num(obs1[ds], 3), num(r1[ds], 2),
                     num(th2[ds], 3), num(obs2[ds], 3), num(r2[ds], 2)])
    rows += [r"\midrule"]
    for lab, f in (("Median", "median"), ("Minimum", "min"), ("Maximum", "max")):
        rows.append([lab, "", "", num(getattr(obs1, f)(), 3), num(getattr(r1, f)(), 2), "",
                     num(getattr(obs2, f)(), 3), num(getattr(r2, f)(), 2)])
    write("S_slope_theory.tex", longtable(
        r"Observed and predicted asymptotic slope of $\Delta\mathcal{D}$ against $M$ for \texttt{KAD$_1$} and \texttt{KAD$_2$} "
        r"with $L=7$, per dataset (z-normalised series, test split). $L$ is the window actually used (capped at $\lfloor m/4\rfloor$). "
        r"Predicted: $c_L$ and $\sqrt{c_L}$ (Proposition~\ref{M-prop:resistance}). Observed: median over $40$ pairs of the "
        r"least-squares slope over $M\geq 8$. Ratio: observed/predicted.",
        "tab:S-slope-theory", "lrrrrrrr",
        ["Dataset", "$L$", r"$c_L$", r"Obs. $K_1^{7}$", "Ratio", r"$\sqrt{c_L}$", r"Obs. $K_2^{7}$", "Ratio"], rows))
    # figure: ratio against series length
    FIG.mkdir(parents=True, exist_ok=True)
    m = sc.meta.set_index("dataset").length.reindex(r1.index)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for a, r, t in ((ax[0], r1, r"KAD$_1$ ($L=7$)"), (ax[1], r2, r"KAD$_2$ ($L=7$)")):
        a.scatter(m, r, s=18, color="0.2")
        a.axhline(1, color="0.5", lw=0.8, ls="--")
        a.set_xscale("log")
        a.set_xlabel("Series length $m$")
        a.set_title(t, fontsize=10)
    ax[0].set_ylabel("Observed / predicted slope")
    fig.tight_layout()
    fig.savefig(FIG / "slope_ratio_vs_length.pdf")
    plt.close(fig)
    print("wrote", FIG / "slope_ratio_vs_length.pdf")


# ------------------------------------------------------------------ S3: data and setup

def t_datasets(sc):
    shapes = json.loads(SHAPES.read_text())
    norm = pd.read_csv(NORMCHK).set_index("dataset").already_normalised
    meta = sc.meta.set_index("dataset")
    leff = pd.read_csv(ZN["scen"] / "u1_obs_vs_pred.csv").query("measure == 'KAD1-L7'").set_index("dataset").L_eff
    rows = []
    for ds in by_name(meta.index):
        s = shapes[ds]
        rows.append([ds + (r"$^{\dagger}$" if ds in SIMULATED else ""), str(s["n_train"]), str(s["n_test"]),
                     str(s["length"]), str(int(meta.loc[ds, "n_classes"])), str(int(leff[ds])),
                     "yes" if bool(norm[ds]) else "no", str(int(meta.loc[ds, "draws"]))])
    write("S_datasets.tex", longtable(
        r"The $50$ UCR datasets \citep{Dau2019}. Train, Test: number of series in each split; $m$: series length; "
        r"Classes: number of classes; $L$: window of \texttt{KAD$_1$} and \texttt{KAD$_2$} in the $L=7$ setting "
        r"(capped at $\lfloor m/4\rfloor$); z-norm.: series distributed already z-normalised (every series with "
        r"$|\text{mean}|<0.01$ and $|\text{sd}-1|<0.01$, sample sd); Draws: triplets drawn to obtain $40$ that every measure "
        r"orders correctly (Section~\ref{M-sec:scenario-nn}). $^{\dagger}$Simulated dataset.",
        "tab:S-datasets", "lrrrrrcr",
        ["Dataset", "Train", "Test", "$m$", "Classes", "$L$", "z-norm.", "Draws"], rows))


def t_params(names):
    meas = ["KAD1", "KAD2", "DTW", "cDTW-L", "MSM", "TWE", "ERP", "LCSS", "EDR"]
    P = bench_params(ZN["bench"], names, meas)

    def kad(ds, m):
        p, t = P.loc[(ds, m), "params"], int(P.loc[(ds, m), "n_tied"])
        return [str(p["L"]), str(t)]
    rows = [[ds, *kad(ds, "KAD1"), *kad(ds, "KAD2")] for ds in by_name(names)]
    write("S_params_kad.tex", longtable(
        r"Configuration of the tuned \texttt{KAD$_1$} and \texttt{KAD$_2$} selected by leave-one-out 1-NN accuracy on the clean "
        r"training split (z-normalised). Only the window $L$ is tuned, with the equal kernel and the diamond support. Ties: "
        r"number of windows reaching the highest leave-one-out accuracy, resolved towards the largest.",
        "tab:S-params-kad", "lrrrr",
        ["Dataset", r"$L$", "Ties", r"$L$", "Ties"], rows,
        pre=r"& \multicolumn{2}{c}{\texttt{KAD$_1$} (tuned)} & \multicolumn{2}{c}{\texttt{KAD$_2$} (tuned)} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}"))

    def g(v):
        return f"{v:g}"
    rows = []
    for ds in by_name(names):
        p = {m: P.loc[(ds, m), "params"] for m in meas[2:]}
        rows.append([ds, g(p["DTW"]["window"]), str(p["cDTW-L"]["L"]), g(p["MSM"]["c"]),
                     f"{g(p['TWE']['nu'])}, {g(p['TWE']['lmbda'])}", f"{g(p['ERP']['g'])}, {g(p['ERP']['window'])}",
                     f"{g(p['LCSS']['epsilon'])}, {g(p['LCSS']['window'])}", f"{g(p['EDR']['epsilon'])}, {g(p['EDR']['window'])}"])
    write("S_params_baselines.tex", longtable(
        r"Parameters of the tuned baselines selected by leave-one-out 1-NN accuracy on the clean training split "
        r"(z-normalised). \texttt{DTW}: window as a fraction of $m$; \texttt{cDTW}: Sakoe--Chiba band $\pm L$ points; "
        r"\texttt{MSM}: $c$; \texttt{TWE}: $\nu$, $\lambda$; \texttt{ERP}: $g$, window; \texttt{LCSS} and \texttt{EDR}: "
        r"$\varepsilon$ (tolerance $\tau$), window. The grids are in Table~\ref{tab:S-grids}.",
        "tab:S-params-baselines", "lrrrrrrr",
        ["Dataset", "DTW", "cDTW", "MSM", "TWE", "ERP", "LCSS", "EDR"], rows))

    rows = []
    for m in meas:
        t = P.xs(m, level="measure").n_tied
        rows.append([NN.get(m, SCEN.get(m, m)), str(int((t > 1).sum())), str(int(t.max()))])
    write("S_ties.tex", table(
        r"Ties in leave-one-out tuning on the $50$ datasets: number of datasets on which more than one grid configuration "
        r"reached the highest leave-one-out accuracy, and the largest number of tied configurations.",
        "tab:S-ties", "lrr", ["Measure", "Datasets with ties", "Max.\\ tied"], rows))


# ------------------------------------------------------------------ S4: scenarios

def t_friedman(sc, acc, drop):
    outs = [("Single outlier", "Slope", sc.slope), ("Single outlier", r"Relative inflation, $M=16$", sc.rel[16])]
    outs += [("Multiple outliers", rf"Relative inflation, $\varepsilon={int(e*100)}\%$", at(sc.infl, e)) for e in (.05, .1, .2)]
    outs += [("NN preservation (joint)", rf"Preservation, $\varepsilon={int(e*100)}\%$", at(sc.pres["joint"], e)) for e in (.05, .1, .2)]
    outs += [("NN preservation (joint)", "AUC", sc.auc["joint"]), ("NN preservation (per measure)", "AUC", sc.auc["perm"])]
    outs += [("1-NN", "Clean accuracy", acc[0.0])]
    outs += [("1-NN", rf"Relative drop, $\varepsilon={int(e*100)}\%$", at(drop, e)) for e in (.05, .1, .2)]
    rows = [[a, b, str(len(t.dropna())), psci(S.friedman(t))] for a, b, t in outs]
    write("S_friedman.tex", table(
        r"Friedman tests of the differences among the $13$ measures, with datasets as blocks (z-normalised series).",
        "tab:S-friedman", "llrr", ["Experiment", "Outcome", "Datasets", "$p$"], rows))


def t_scen_tests(sc):
    lo = [("Slope", sc.slope), ("$M=16$", sc.rel[16])] + \
         [(rf"$\varepsilon={int(e*100)}\%$", at(sc.infl, e)) for e in (.05, .1, .2)]
    hi = [(rf"$\varepsilon={int(e*100)}\%$", at(sc.pres["joint"], e)) for e in (.05, .1, .2)] + [("AUC", sc.auc["joint"])]
    for name, outs, hb, cap, grp in (
            ("S_tests_u1u2.tex", lo, False,
             r"Single-outlier growth (slope and relative inflation at $M=16$) and multiple point outliers (relative inflation)",
             r"& \multicolumn{2}{c}{Single outlier} & \multicolumn{3}{c}{Multiple outliers} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-6}"),
            ("S_tests_u3.tex", hi, True,
             r"Nearest-neighbour preservation (joint filter): preservation rate and AUC", None)):
        P = [S.paired(t, REF, hb) for _, t in outs]
        rows = [[SCEN[m], *(wtl(p.loc[m]) for p in P)] for m in SC_ORDER if m != REF]
        write(name, table(
            cap + r" on $50$ UCR datasets (z-normalised, test split): \texttt{KAD$_1$} ($L=7$) against each other measure. "
            r"Each cell is $a$--$b$--$c$ ($p$): datasets on which \texttt{KAD$_1$} ($L=7$) is better, equal, worse, and the "
            r"Holm-adjusted $p$-value of a two-sided Wilcoxon signed-rank test over the $12$ rows of the column.",
            "tab:" + name[:-4].replace("_", "-"), "l" + "r" * len(outs),
            ["Measure", *[o for o, _ in outs]], rows, size=r"\footnotesize", pad="3pt", pre=grp))


def t_permeasure(sc):
    order = sc.auc["perm"].median().sort_values(ascending=False).index
    rows = [[SCEN[m], *(med_iqr(at(sc.pres["perm"], e)[m]) for e in (.05, .1, .2)), med_iqr(sc.auc["perm"][m])]
            for m in order]
    write("S_u3_permeasure.tex", table(
        r"Nearest-neighbour preservation with the per-measure filter: each measure is evaluated on $40$ triplets that it "
        r"orders correctly when clean (z-normalised, test split). Median [IQR] across $50$ datasets. Compare Table~\ref{M-tab:scenario-nn}.",
        "tab:S-u3-permeasure", "lrrrr",
        ["Measure", r"$\varepsilon=5\%$", r"$\varepsilon=10\%$", r"$\varepsilon=20\%$", "AUC"], rows,
        size=r"\footnotesize", pad="3pt"))


# ------------------------------------------------------------------ S5: 1-NN

def t_fixed_windows(df):
    meas = ["KAD1-L7", "KAD1-2.5%", "KAD1-5%", "KAD1", "KAD2-L7", "KAD2-2.5%", "KAD2-5%", "KAD2", "Manhattan", "ED"]
    lab = {"KAD1-L7": r"\texttt{KAD$_1$}, $L=7$", "KAD1-2.5%": r"\texttt{KAD$_1$}, $L=2.5\%$ of $m$",
           "KAD1-5%": r"\texttt{KAD$_1$}, $L=5\%$ of $m$", "KAD1": r"\texttt{KAD$_1$}, tuned",
           "KAD2-L7": r"\texttt{KAD$_2$}, $L=7$", "KAD2-2.5%": r"\texttt{KAD$_2$}, $L=2.5\%$ of $m$",
           "KAD2-5%": r"\texttt{KAD$_2$}, $L=5\%$ of $m$", "KAD2": r"\texttt{KAD$_2$}, tuned",
           "Manhattan": r"Manhattan ($L_1$)", "ED": r"\texttt{ED}"}
    acc, drop = nn_tables(df, meas)
    rows = [[lab[m], num(acc[0.0][m].mean(), 3), *(num(100 * at(drop, e)[m].mean(), 1) for e in (.05, .1, .2))]
            for m in meas]
    rows.insert(4, r"\midrule")
    rows.insert(9, r"\midrule")
    write("S_fixed_windows.tex", table(
        r"1-NN classification on $50$ UCR datasets (z-normalised) for fixed windows of \texttt{KAD} (equal kernel, diamond "
        r"support) and the tuned versions: mean clean test accuracy and mean relative accuracy drop (\%) under the protocol of "
        r"Section~\ref{M-sec:ucr-1nn}.",
        "tab:S-fixed-windows", "lrrrr", ["Measure", "Clean acc.", r"Drop, $5\%$", r"Drop, $10\%$", r"Drop, $20\%$"], rows))



# ------------------------------------------------------------------ S6: robustness checks

def outlab(o):
    o = o.replace("rel. dD at M=16", r"relative inflation, $M=16$").replace("rel. drop", "relative drop")
    o = o.replace("U1 ", "Single outlier: ").replace("U2 ", "Multiple outliers: ").replace("U3 ", "NN preservation: ")
    return o.replace("%", r"\%")


def cmp_tables(csv, a, b, la, lb, label, caption, measure_key):
    d = pd.read_csv(csv)
    summ = d.groupby("outcome", sort=False).agg(rho=("spearman_rankings", "first"),
                                                 nsig=("p_holm_paired", lambda p: int((p < 0.05).sum())),
                                                 pmin=("p_holm_paired", "min"))
    rows = [[outlab(o), num(r.rho, 2), str(r.nsig), num(r.pmin, 3)] for o, r in summ.iterrows()]
    return table(caption, label, "lrrr", ["Outcome", "Spearman", r"Measures with $p_{\mathrm{Holm}}<0.05$",
                                          r"Smallest $p_{\mathrm{Holm}}$"], rows, size=r"\footnotesize", pad="4pt")


def t_robustness(sc_raw, acc_raw, drop_raw):
    A = SAMPLING_CMP / "A_test_vs_pooled_scenarios, znorm (13 measures, 50 datasets)_measures.csv"
    write("S_sampling.tex", cmp_tables(
        A, "median_test", "median_pooled", "Test", "Pooled", "tab:S-sampling",
        r"Pairs and triplets drawn from the test split against draws from the pooled training and test splits "
        r"(z-normalised, $13$ measures, $50$ datasets). Spearman: correlation between the orderings of the $13$ measures by "
        r"median value under the two samplings. The paired Wilcoxon test compares, for each measure, the per-dataset values "
        r"under the two samplings, with Holm's correction over the $13$ measures.", None))
    d = pd.read_csv(A)
    rows = []
    for m in SC_ORDER:
        r = d[d.measure == m].set_index("outcome")
        rows.append([SCEN[m], *(f"{num(r.loc[o, 'median_test'], 2)} ({num(r.loc[o, 'median_pooled'], 2)})"
                                 for o in ("U1 slope", "U2 inflation 10%", "U3 AUC"))])
    write("S_sampling_medians.tex", table(
        r"Median across datasets under test-split sampling, with pooled sampling in parentheses (z-normalised).",
        "tab:S-sampling-medians", "lrrr", ["Measure", "Slope", r"Inflation, $\varepsilon=10\%$", "AUC"], rows,
        size=r"\footnotesize", pad="4pt"))

    for tag, lab in (("all50", "all $50$ datasets"), ("notnormalised", "the $8$ datasets not distributed z-normalised")):
        parts = [NORM_CMP / f"B_raw_vs_znorm_{tag}_scenarios (13 measures)_measures.csv",
                 NORM_CMP / f"B_raw_vs_znorm_{tag}_1-NN benchmark (13 measures)_measures.csv"]
        tmp = TAB / f"_tmp_{tag}.csv"
        TAB.mkdir(parents=True, exist_ok=True)
        pd.concat([pd.read_csv(p) for p in parts]).to_csv(tmp, index=False)
        write(f"S_raw_{tag}.tex", cmp_tables(
            tmp, "median_znorm", "median_raw", "z-norm.", "Raw", f"tab:S-raw-{tag}",
            rf"Raw (not normalised) against z-normalised series, {lab}, $13$ measures: Spearman correlation of the orderings "
            r"of the measures and paired Wilcoxon tests per measure with Holm's correction over the $13$ measures.", None))
        tmp.unlink()

    rows = []
    for m in SC_ORDER:
        rows.append([SCEN[m], med_iqr(sc_raw.slope[m]), med_iqr(at(sc_raw.infl, .1)[m]), med_iqr(sc_raw.auc["joint"][m])])
    write("S_raw_scenarios.tex", table(
        r"The three scenarios on raw (not normalised) series, $50$ datasets, test split: slope of the single-outlier response, "
        r"relative inflation at $\varepsilon=10\%$, and preservation AUC (joint filter). Median [IQR] across datasets. "
        r"Outlier magnitudes are in standard deviations of each raw series.",
        "tab:S-raw-scenarios", "lrrr", ["Measure", "Slope", r"Inflation, $\varepsilon=10\%$", "AUC"], rows,
        size=r"\footnotesize", pad="3pt"))

    a0 = acc_raw[0.0]
    order = pd.Series({m: at(drop_raw, .2)[m].mean() for m in NN_ORDER}).sort_values().index
    pc = S.paired(a0, REF, True)
    pd_ = {e: S.paired(at(drop_raw, e), REF, False) for e in (.05, .1, .2)}
    rows = []
    for m in order:
        cells = [num(a0[m].mean(), 3), *(num(100 * at(drop_raw, e)[m].mean(), 1) for e in (.05, .1, .2))]
        tests = ["--"] * 4 if m == REF else [wtl(pc.loc[m]), *(wtl(pd_[e].loc[m]) for e in (.05, .1, .2))]
        rows.append([NN[m], *cells])
        rows.append(["", *tests])
    write("S_raw_1nn.tex", table(
        r"1-NN classification on raw (not normalised) series, $50$ datasets, parameters tuned on the raw training split "
        r"(absolute-scale grids multiplied by the training set's median per-series sd). First line of each measure: mean clean "
        r"accuracy and mean relative drop (\%); second line: \texttt{KAD$_1$} ($L=7$) against that measure, $a$--$b$--$c$ "
        r"($p_{\mathrm{Holm}}$), as in Table~\ref{M-tab:ucr-kad1-tests}.",
        "tab:S-raw-1nn", "lrrrr", ["Measure", "Clean acc.", r"Drop, $5\%$", r"Drop, $10\%$", r"Drop, $20\%$"], rows,
        size=r"\scriptsize", pad="3pt"))


# ------------------------------------------------------------------ S7: per-dataset results

def per_dataset(t, order, d, higher_better, label, caption, scale=1.0):
    t = t.reindex(columns=order) * scale
    rows = []
    for ds in by_name(t.index):
        r = t.loc[ds]
        best = round(float(r.max() if higher_better else r.min()), d)   # Python floats: numpy's scalar round differs between builds on exact ties (e.g. 0.975)
        rows.append([ds, *((rf"\textbf{{{num(v, d)}}}" if not pd.isna(v) and round(float(v), d) == best else num(v, d)) for v in r)])
    rows += [r"\midrule", ["Median", *(num(v, d) for v in t.median())], ["Mean", *(num(v, d) for v in t.mean())]]
    write(label.replace("tab:", "") + ".tex", longtable(
        caption + r" $K_p^{7}$: \texttt{KAD$_p$} with $L=7$; $K_p^{\ast}$: tuned \texttt{KAD$_p$}. The best value of each "
        r"row is in bold.", label, "l" + "r" * len(order), ["Dataset", *(SHORT[m] for m in order)], rows,
        size=r"\scriptsize", pad="2.5pt", landscape=True))


def t_per_dataset(sc, acc, drop):
    per_dataset(sc.slope, SC_ORDER, 2, False, "tab:S-pd-slope",
                r"Asymptotic slope of $\Delta\mathcal{D}$ against $M$ per dataset (z-normalised, test split; median over $40$ "
                r"pairs). \texttt{cDTW} has a band of $\pm 7$ points. Lower is more resistant.")
    per_dataset(at(sc.infl, .1), SC_ORDER, 2, False, "tab:S-pd-infl10",
                r"Relative inflation $(\mathcal{D}_{\varepsilon}-\mathcal{D})/\mathcal{D}$ at $\varepsilon=10\%$ per dataset "
                r"(z-normalised, test split; mean over $40$ pairs). Lower is better.")
    per_dataset(sc.auc["joint"], SC_ORDER, 2, True, "tab:S-pd-auc",
                r"Nearest-neighbour preservation AUC per dataset (z-normalised, test split, joint filter, $40$ triplets). "
                r"Higher is better.")
    per_dataset(acc[0.0], NN_ORDER, 3, True, "tab:S-pd-acc",
                r"Clean 1-NN test accuracy per dataset (z-normalised). \texttt{cDTW} has a tuned band. Higher is better.")
    per_dataset(at(drop, .1), NN_ORDER, 1, False, "tab:S-pd-drop10",
                r"Relative 1-NN accuracy drop (\%) at $\varepsilon=10\%$ per dataset (z-normalised; mean accuracy over $5$ "
                r"contaminations). \texttt{cDTW} has a tuned band. Lower is better.", scale=100.0)


# ------------------------------------------------------------------ main

def main(out=RESULTS_DIR / "paper" / "supplement"):
    global TAB, FIG
    TAB, FIG = Path(out) / "tables", Path(out) / "figures"
    sc = S.Scenarios(ZN["scen"], norm=ZN["norm"])
    nn = S.OneNN(ZN["bench"], ZN["extra"])
    names = sc.names
    assert len(names) == 50, len(names)

    t_slope_theory(sc)
    t_datasets(sc)
    t_params(names)
    t_friedman(sc, nn.acc, nn.drop)
    t_scen_tests(sc)
    t_permeasure(sc)
    t_fixed_windows(nn.df)
    t_per_dataset(sc, nn.acc, nn.drop)

    sc_raw = S.Scenarios(RAW["scen"], norm=RAW["norm"])
    nn_raw = S.OneNN(RAW["bench"], RAW["extra"])
    t_robustness(sc_raw, nn_raw.acc, nn_raw.drop)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS_DIR / "paper" / "supplement"), help="output folder")
    main(Path(ap.parse_args().out))
