"""Per-dataset values and tests behind the Section 6 tables and figures.

Shared by section6_tables.py (tables, numbers) and section6_figures.py. Everything is computed
on 14 measures (SAP amendment 01): KAD1 and KAD2 in the L = 7 setting (Proposition 1) and in the tuned
setting, eight baselines (TWE dropped) and the two strawman baselines StrawMed / StrawMean. Holm
corrections are over these measures only. Datasets are the unit of analysis.

``Scenarios`` reads either the per-pair outputs of a scenarios run (``<dir>/per_dataset``) or, when
those are not available, the compact per-dataset values written by ``paper/export_compact.py``
(``<dir>/compact``); both routes give the same numbers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests

from config import ROOT                                   # noqa: E402,F401
from experiments.scenarios import common_ucr as cu        # noqa: E402
from experiments.scenarios import aggregate               # noqa: E402
from experiments.scenarios.s61_single_outlier import fit_slopes    # noqa: E402
from experiments.benchmark import analyse                 # noqa: E402

# scenarios: internal name -> label (order of the tables is by results, not by this order)
SCEN = {
    "KAD1-L7": r"\texttt{KAD$_1$} ($L{=}7$)", "KAD2-L7": r"\texttt{KAD$_2$} ($L{=}7$)",
    "KAD1": r"\texttt{KAD$_1$} (tuned)", "KAD2": r"\texttt{KAD$_2$} (tuned)",
    "Manhattan": r"Manhattan ($L_1$)", "ED": r"\texttt{ED}", "DTW": r"\texttt{DTW}",
    "cDTW-L7": r"\texttt{cDTW}", "MSM": r"\texttt{MSM}",
    "ERP": r"\texttt{ERP}", "LCSS": r"\texttt{LCSS}", "EDR": r"\texttt{EDR}",
    "StrawMed": r"\texttt{Straw-med}", "StrawMean": r"\texttt{Straw-mean}"}
# 1-NN benchmark (Table 6): KAD with L = 7 and tuned, cDTW = cDTW-L; 14 measures, all in the same result files of a tier.
NN = {
    "KAD1-L7": r"\texttt{KAD$_1$} ($L{=}7$)", "KAD2-L7": r"\texttt{KAD$_2$} ($L{=}7$)",
    "KAD1": r"\texttt{KAD$_1$} (tuned)", "KAD2": r"\texttt{KAD$_2$} (tuned)",
    "Manhattan": r"Manhattan ($L_1$)", "ED": r"\texttt{ED}", "DTW": r"\texttt{DTW}",
    "cDTW-L": r"\texttt{cDTW}", "MSM": r"\texttt{MSM}",
    "ERP": r"\texttt{ERP}", "LCSS": r"\texttt{LCSS}", "EDR": r"\texttt{EDR}",
    "StrawMed": r"\texttt{Straw-med}", "StrawMean": r"\texttt{Straw-mean}"}
STRAW = ["StrawMed", "StrawMean"]
EPS3 = (0.05, 0.10, 0.20)
THEORY = {"KAD1-L7": (7 * 2 + 1) / 8 ** 2, "KAD2-L7": np.sqrt(15 / 64), "Manhattan": 1.0, "ED": 1.0}


# ----------------------------------------------------------------- generic helpers

def nz(s):
    """Print a rounded zero without a minus sign: "-0.0" -> "0.0" (other values unchanged)."""
    return s.lstrip("-") if float(s) == 0 else s


def med_iqr(x, d=2):
    x = pd.Series(x).dropna()
    q1, q3 = x.quantile([.25, .75])
    return f"{x.median():.{d}f} [{q1:.{d}f}, {q3:.{d}f}]"


def ranks(table, higher_better):
    return table.rank(axis=1, ascending=not higher_better).mean()


def friedman(table):
    t = table.dropna()
    return float(friedmanchisquare(*[t[c] for c in t.columns]).pvalue)


def paired(table, ref, higher_better):
    """Wins / ties / losses of `ref` against each other column, and the Holm-adjusted
    Wilcoxon signed-rank p over those comparisons."""
    rows = []
    for m in table.columns:
        if m == ref:
            continue
        d = (table[ref] - table[m]) * (1 if higher_better else -1)       # > 0: ref better
        d = d.dropna()
        nz = d[d != 0]
        p = wilcoxon(nz).pvalue if len(nz) else 1.0
        rows.append((m, int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum()), p))
    df = pd.DataFrame(rows, columns=["measure", "wins", "ties", "losses", "p_raw"]).set_index("measure")
    df["p_holm"] = multipletests(df.p_raw, method="holm")[1]
    return df


def trapz_auc(eps, vals):
    o = np.argsort(eps)
    e, v = np.asarray(eps)[o], np.asarray(vals)[o]
    return float(analyse_trapz(v, e) / (e.max() - e.min()))


analyse_trapz = getattr(np, "trapezoid", None) or np.trapz


# ------------------------------------------------------------------ scenario values

class Scenarios:
    """Per-dataset values for the scenario measures (SCEN) of one regime."""

    def __init__(self, scen_dir, sample="test", norm="znorm", agg="agg"):
        self.dir = Path(scen_dir)
        meta = self.dir / agg / "meta.csv"
        self.meta = pd.read_csv(meta if meta.exists() else self.dir / "meta.csv")
        self.names = self.meta.dataset.tolist()
        per = self.dir / "per_dataset"
        if per.exists() and all((per / f"meta_{n}.json").exists() for n in self.names):
            cu.configure(out_dir=self.dir, sample=sample, norm=norm)
            data, _ = aggregate.load(self.names)
            keep = list(SCEN)
            self.u1 = data["u1"][data["u1"].measure.isin(keep)]
            self.u2 = data["u2"][data["u2"].measure.isin(keep)]
            self.u3 = data["u3"][data["u3"].measure.isin(keep)]
            self.battery = data["battery"]
            self._compute()
        elif (self.dir / "compact").exists():
            self._load_compact(self.dir / "compact")
        else:
            raise FileNotFoundError(f"neither {per} nor {self.dir / 'compact'} found")

    def _tab(self, g, col):
        return g.groupby(["dataset", "measure"])[col].agg("mean").unstack()[list(SCEN)]

    def _compute(self):
        u1, u2, u3 = self.u1, self.u2, self.u3
        sl = pd.concat({ds: fit_slopes(g).groupby("measure").slope.median()
                        for ds, g in u1.groupby("dataset")}, axis=1).T
        self.slope = sl[list(SCEN)]
        grid = u1[u1.kind == "grid"]
        self.rel = {a: grid[grid.a == a].groupby(["dataset", "measure"]).rel_d.median()
                    .unstack()[list(SCEN)] for a in (4, 8, 16)}
        self.infl = {e: self._tab(u2[np.isclose(u2.eps, e)], "rel_infl")
                     for e in sorted(u2.eps.unique()) if e > 0}
        self.pres, self.auc = {}, {}
        for key, flag in (("joint", "in_joint"), ("perm", "in_permeasure")):
            sub = u3[u3[flag]]
            self.pres[key] = {e: self._tab(sub[np.isclose(sub.eps, e)], "preserved")
                              for e in sorted(sub.eps.unique())}
            per = sub.groupby(["dataset", "measure", "eps"]).preserved.mean().reset_index()
            auc = per.groupby(["dataset", "measure"]).apply(
                lambda g: trapz_auc(g.eps, g.preserved), include_groups=False)
            self.auc[key] = auc.unstack()[list(SCEN)]
        # observed vs predicted slope (Proposition 1), KAD-L7 only
        self.theory = {}
        self.ratio = {}
        for m in ("KAD1-L7", "KAD2-L7"):
            th = self.battery[self.battery.measure == m].groupby("dataset").theory_slope.first()
            self.theory[m] = th
            self.ratio[m] = (self.slope[m] / th.reindex(self.slope.index))
        # influence curve (top row of the scenarios figure): per dataset and magnitude bin, median relative inflation
        ub = u1[u1.d_clean > 1e-6].copy()
        ub["bin"] = np.minimum((ub.a // 1).astype(int), 15) + 0.5
        ub.loc[ub.a == 0, "bin"] = 0.0
        self.inf_bins = {m: ub[ub.measure == m].groupby(["dataset", "bin"]).rel_d.median().unstack() for m in SCEN}

    # ---- compact per-dataset values (what the paper's tables and figures need), see paper/export_compact.py
    @staticmethod
    def _long(df, **extra):
        out = df.copy()
        out.index.name, out.columns.name = "dataset", "measure"
        out = out.stack(future_stack=True).rename("value").reset_index()
        for k, v in extra.items():
            out.insert(0, k, v)
        return out

    def save_compact(self, out):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        cat = lambda frames: pd.concat(frames, ignore_index=True)
        self._long(self.slope).to_csv(out / "slope.csv", index=False)
        cat([self._long(t, a=a) for a, t in self.rel.items()]).to_csv(out / "rel.csv", index=False)
        cat([self._long(t, eps=e) for e, t in self.infl.items()]).to_csv(out / "infl.csv", index=False)
        cat([self._long(t, filter=k, eps=e) for k, d in self.pres.items() for e, t in d.items()]).to_csv(out / "pres.csv", index=False)
        cat([self._long(t, filter=k) for k, t in self.auc.items()]).to_csv(out / "auc.csv", index=False)
        pd.DataFrame({m: th for m, th in self.theory.items()}).rename_axis("dataset").reset_index() \
            .to_csv(out / "theory.csv", index=False)
        cat([t.stack(future_stack=True).rename("value").rename_axis(["dataset", "bin"]).reset_index().assign(measure=m)
             for m, t in self.inf_bins.items()]).to_csv(out / "inf_bins.csv", index=False)

    def _load_compact(self, d):
        # exact parsing: the default fast float parser of read_csv can be one bit off for 17-digit values
        rd = lambda name: pd.read_csv(d / name, float_precision="round_trip")
        wide = lambda df: df.pivot(index="dataset", columns="measure", values="value")[list(SCEN)]
        self.slope = wide(rd("slope.csv"))
        rel = rd("rel.csv")
        self.rel = {int(a): wide(g) for a, g in rel.groupby("a")}
        infl = rd("infl.csv")
        self.infl = {float(e): wide(g) for e, g in infl.groupby("eps")}
        pres = rd("pres.csv")
        self.pres = {k: {float(e): wide(g) for e, g in gk.groupby("eps")} for k, gk in pres.groupby("filter")}
        auc = rd("auc.csv")
        self.auc = {k: wide(g) for k, g in auc.groupby("filter")}
        th = rd("theory.csv").set_index("dataset")
        self.theory = {m: th[m] for m in th.columns}
        self.ratio = {m: self.slope[m] / self.theory[m].reindex(self.slope.index) for m in self.theory}
        ib = rd("inf_bins.csv")
        self.inf_bins = {m: g.pivot(index="dataset", columns="bin", values="value") for m, g in ib.groupby("measure")}
        self.inf_bins = {m: self.inf_bins[m] for m in SCEN}


# ---------------------------------------------------------------------- 1-NN (Table 6)

class OneNN:
    """Clean accuracy and relative drop of the measures in NN from a result folder (extra_dir: a separate L = 7 run, v1 only)."""

    def __init__(self, results_dir, extra_dir=None):
        df, raw = analyse.load_results(results_dir)
        if extra_dir is not None:                       # KAD1-L7 / KAD2-L7, run separately with identical settings
            df2, raw2 = analyse.load_results(extra_dir)
            df, raw = pd.concat([df, df2], ignore_index=True), pd.concat([raw, raw2], ignore_index=True)
        self.df, self.raw = df, raw
        sub = df[df.measure.isin(NN)]
        self.acc = {e: sub[np.isclose(sub.eps, e)].pivot_table(index="dataset", columns="measure",
                                                                values="test_acc")[list(NN)]
                    for e in sorted(sub.eps.unique())}
        a0 = self.acc[0.0]
        self.drop = {e: ((a0 - self.acc[e]) / a0.where(a0 > 0)).dropna(axis=0, how="any")
                     for e in self.acc if e > 0}
        self.names = list(a0.index)
