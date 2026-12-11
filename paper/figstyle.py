"""Common style of the figures of Section 6: colours, line styles and markers per measure, taxonomy columns, fonts."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from paper.paths import OUT, ZN
from paper.section6_stats import SCEN

SC_DIR = ZN["scen"]


def band_stats(per_ds):
    """per_ds: DataFrame (dataset x x-value) -> median, q1, q3 across datasets."""
    return per_ds.median(), per_ds.quantile(.25), per_ds.quantile(.75)


def curves_by_measure(frames, key):
    """frames: {eps: DataFrame(dataset x measure)} -> {measure: DataFrame(dataset x eps)}."""
    return {m: pd.DataFrame({e: f[m] for e, f in frames.items()}) for m in SCEN}

STYLE2 = {   # name -> (label, colour, linestyle, marker)
    "KAD1-L7": ("KAD$_1$ ($L$=7)", "#08306b", "-", "o"), "KAD1": ("KAD$_1$ (tuned)", "#4292c6", "--", "o"),
    "KAD2-L7": ("KAD$_2$ ($L$=7)", "#a63603", "-", "s"), "KAD2": ("KAD$_2$ (tuned)", "#fd8d3c", "--", "s"),
    "Manhattan": ("Manhattan", "#e7298a", "-", "^"), "ED": ("ED", "#6a3d9a", ":", "v"),
    "DTW": ("DTW", "#525252", "-", "D"), "cDTW-L7": ("cDTW", "#7b3294", "-.", "d"), "MSM": ("MSM", "#8c8c8c", "--", "P"),
    "ERP": ("ERP", "#800000", "-.", "h"),
    "LCSS": ("LCSS", "#CC79A7", "-", "*"), "EDR": ("EDR", "#66a61e", "--", "p"),
    "StrawMed": ("Straw-med", "#a6761d", "-", "X"), "StrawMean": ("Straw-mean", "#d9a400", ":", "x")}
FAMILIES = [("Lock-step", ["Manhattan", "ED"]), ("Elastic", ["DTW", "cDTW-L7", "MSM", "ERP"]),
            ("Threshold-based", ["LCSS", "EDR"]), ("Smoothing (strawman)", ["StrawMed", "StrawMean"])]
KAD = ["KAD1-L7", "KAD1", "KAD2-L7", "KAD2"]
BAND = ("KAD1-L7", "KAD2-L7")
WIDTH = 6.9

# Lettering in Helvetica or Arial (journal guidelines); Liberation Sans and DejaVu Sans are metric-compatible fallbacks.
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "stixsans",
                     "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def kw(m, n_markers=None, kad=False):
    lab, c, ls, mk = STYLE2[m]
    d = dict(color=c, linestyle=ls, marker=mk, ms=3.0 if mk != "*" else 4.5, lw=1.5 if kad else 0.9, label=lab,
             markeredgewidth=0)
    if n_markers:
        d["markevery"] = n_markers
    return d
