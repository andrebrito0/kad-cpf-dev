"""Figure fig:scenarios (Sections 6.1-6.3): the three scenarios by family of measures, one combined figure.

    python -m paper.fig_scenarios_by_family [--out runs/paper]      -> outlier_scenarios_by_family_v3.pdf

Rows: single-outlier growth (6.1), multiple point outliers (6.2), nearest-neighbour preservation (6.3); columns: (A) lock-step,
(B) elastic and (C) threshold-based measures; KAD1 (L = 7) and tuned KAD1 are repeated in every column (KAD2 is not drawn).
IQR band only for KAD1 (L = 7). Input: tier D's scenarios (paper/paths.py).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from paper import section6_stats as S
from paper.figstyle import OUT, SC_DIR, STYLE2 as STYLE_V2, FAMILIES, WIDTH, band_stats, curves_by_measure

# v3 palette: blue reserved for KAD, one Okabe-Ito-style hue per competitor, line styles and markers unchanged
NEW_COLOURS = {"Manhattan": "#D55E00", "ED": "#C2559B", "DTW": "#333333", "cDTW-L7": "#00805a", "MSM": "#9a9a9a",
               "ERP": "#882255", "LCSS": "#999933", "EDR": "#2e7d32", "StrawMed": "#E69F00", "StrawMean": "#b07c00"}
STYLE2 = {m: (lab, NEW_COLOURS.get(m, c), ls, mk) for m, (lab, c, ls, mk) in STYLE_V2.items()}


def kw(m, n_markers=None, kad=False):
    lab, c, ls, mk = STYLE2[m]
    d = dict(color=c, linestyle=ls, marker=mk, ms=3.0 if mk != "*" else 4.5, lw=1.5 if kad else 0.9, label=lab,
             markeredgewidth=0)
    if n_markers:
        d["markevery"] = n_markers
    return d


KAD = ["KAD1-L7", "KAD1"]  # KAD2 (both versions) dropped from the plots

BAND = ("KAD1-L7","KAD1")
COLS = "ABCDEFG"
NF = len(FAMILIES)


def load():
    sc = S.Scenarios(SC_DIR, "test", "znorm")
    return sc.inf_bins, curves_by_measure(sc.infl, "infl"), curves_by_measure(sc.pres["joint"], "pres")

def draw_panel(ax, i, members, data):
    inf_bins, infl_curves, pres_curves = data
    ax.grid(alpha=.22, lw=.4)
    for m in members + KAD:
        kad = m in KAD
        if i == 0:
            per = inf_bins[m]
            x = np.array(per.columns, dtype=float)
            med, q1, q3 = band_stats(per)
            nm = 3
        elif i == 1:
            t = infl_curves[m]
            x = np.array(t.columns) * 100
            med, q1, q3 = band_stats(t)
            nm = None
        else:
            t = pres_curves[m]
            x = np.r_[0, np.array(t.columns) * 100]
            med, q1, q3 = band_stats(t)
            med, q1, q3 = np.r_[1, med], np.r_[1, q1], np.r_[1, q3]
            nm = None
        if m in BAND:
            ax.fill_between(x, q1, q3, color=STYLE2[m][1], alpha=.10, lw=0)
        ax.plot(x, med, zorder=3 if kad else 2, **kw(m, nm, kad))
    if i == 0:
        ax.set_xlim(0, 16)
        top = ax.get_ylim()[1]  # independent y scale per panel (set in main)
        ax.set_ylim(-0.03 * top, top)
    elif i == 1:
        ax.set_yscale("log")
        ax.set_xticks([1, 2, 5, 10, 20])
        ax.set_xlim(0.4, 21.5)
    else:
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks([0, 1, 2, 5, 10, 20])
        ax.set_xlim(-0.6, 21.5)


YLABS = ["Median relative inflation", "Median relative inflation", "Median preservation rate"]
XLABS = [r"$M$", r"Fraction $\varepsilon$", r"Fraction $\varepsilon$"]


def add_legend(fig, n_rows, ncol_rows=None, bbox=(0.5, -0.005)):
    cols = [("KAD", KAD)] + [(f"({COLS[k]}) {f}", mem) for k, (f, mem) in enumerate(FAMILIES)]
    handles, labels = [], []
    blank = Line2D([], [], alpha=0)
    for head, mem in cols:
        col = [(blank, head)] + [(Line2D([], [], **{k: v for k, v in kw(m, None, m in KAD).items() if k != "markevery"}), STYLE2[m][0]) for m in mem]
        col += [(blank, "")] * (n_rows - len(col))
        handles += [h for h, _ in col]
        labels += [l for _, l in col]
    leg = fig.legend(handles, labels, loc="lower center", ncol=NF + 1, frameon=False, bbox_to_anchor=bbox,
                     columnspacing=2.2, handlelength=2.6, handletextpad=0.6, labelspacing=0.35)
    heads = {h for h, _ in cols}
    for t in leg.get_texts():
        if t.get_text() in heads:
            t.set_fontweight("bold")


# Figure height (inches). At the journal's text width the figure (9.2 in wide) is scaled by 0.56, so 11.4 in fills
# about 0.84 of the text height, leaving room for the caption; the panels are about 2.3 times taller than with the
# first version's 6.4 in (the editor asked for a taller aspect ratio).
HEIGHT = 11.4

GRID_ROWS = ["Single outlier\n(magnitude $M$)", "Multiple outliers\n(fraction $\\varepsilon$)", "NN preservation\n(fraction $\\varepsilon$)"]


def add_strips(fig, axes, h=0.032, w=0.038, pad=0.0):
    h = h * 6.4 / fig.get_figheight()   # strip height fixed in inches (0.2 in), whatever the figure height
    """Facet-style grid labels: column headers in strips above the top row, row labels in strips right of the last column."""
    from matplotlib.patches import Rectangle
    for ax in axes.flat:  # theme_bw: closed panel border
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.8)
            sp.set_edgecolor("0.2")
        ax.grid(alpha=.5, lw=.4, color="0.85")
        ax.set_axisbelow(True)
    kw_r = dict(transform=fig.transFigure, facecolor="#d9d9d9", edgecolor="0.2", lw=0.8)
    for j, (fam, _) in enumerate(FAMILIES):
        bb = axes[0, j].get_position()
        fig.add_artist(Rectangle((bb.x0, bb.y1 + pad), bb.width, h, **kw_r))
        fig.text(bb.x0 + bb.width / 2, bb.y1 + pad + h / 2, f"({COLS[j]}) {fam}", ha="center", va="center", fontweight="bold")
    for i in range(3):
        bb = axes[i, NF - 1].get_position()
        fig.add_artist(Rectangle((bb.x1 + pad, bb.y0), w, bb.height, **kw_r))
        fig.text(bb.x1 + pad + w / 2, bb.y0 + bb.height / 2, GRID_ROWS[i], rotation=270, ha="center", va="center",
                 fontweight="bold", fontsize=7)


def main(out=OUT):
    data = load()
    fig, axes = plt.subplots(3, NF, figsize=(WIDTH * NF / 3, HEIGHT), sharex="row", sharey=False, constrained_layout=False)
    for i in (1, 2):  # rows 2-3 keep a common y scale; row 1 has one scale per panel
        for j in range(1, NF):
            axes[i, j].sharey(axes[i, 0])
            axes[i, j].tick_params(labelleft=True)  # repeat the y scale in every panel
    for j, (fam, members) in enumerate(FAMILIES):
        for i in range(3):
            draw_panel(axes[i, j], i, members, data)
        for i in range(3):
            axes[i, j].tick_params(axis="y", labelleft=True, labelsize=6.5, pad=1.5)
    for i in range(3):
        axes[i, 0].set_ylabel(YLABS[i])
        axes[i, NF // 2].set_xlabel(XLABS[i])
    add_legend(fig, 6)
    # margins and gaps fixed in inches (legend 1.28 in, strips 0.42 in, 0.44 in between rows), so the panels take the extra height
    bottom, top = 1.28 / HEIGHT, 1 - 0.42 / HEIGHT
    axis_h = (HEIGHT * (top - bottom) - 2 * 0.44) / 3
    fig.subplots_adjust(left=0.085, right=0.955, top=top, bottom=bottom, hspace=0.44 / axis_h, wspace=0.17)
    add_strips(fig, axes)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "outlier_scenarios_by_family_v3.pdf")
    print("wrote", out / "outlier_scenarios_by_family_v3.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT), help="output folder (default runs/paper)")
    main(Path(ap.parse_args().out))
