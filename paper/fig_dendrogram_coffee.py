"""Illustration for the editor's pre-review point 1: smoothing as a strawman, on his own example.

    python -m paper.fig_dendrogram_coffee [--which editor|grid|both] [--out runs/paper] [--draws 1000] [--seed 0]

The editor's example: Coffee, test series 13-18 (MATLAB rows, 3 per class), three points of every series replaced by
3 * N(0, 1), average-linkage clustering under ED (scrambled) and under ED after a 5-point moving median (fixed).

This figure: rows ED, StrawMed (L = 2, i.e. the editor's movmedian(x, 5)) and KAD1 (L = 7); columns
  clean | isolated outliers (the editor's setting: 3 random points per series) | burst (the same 3 corrupted points,
  consecutive: one value 3 * N(0, 1) held for 3 points)
Each panel shows the draw with --seed (not selected) and, in its title, the share of --draws independent draws in which the
2-cluster cut recovers the two classes. Illustration only: the systematic evidence is U3 (nearest-neighbour preservation)
and the 1-NN tables (SAP amendment 01).
Writes fig_dendrogram_editor.pdf (his three steps, --which editor), fig_dendrogram_coffee.pdf and
fig_dendrogram_coffee.csv (the 3 x 3 grid and its recovery rates, --which grid).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform

from config import DATA_DIR
from experiments.benchmark import benchmark as bm
from measures.measures import MEASURES
from paper.paths import OUT
from paper.figstyle import WIDTH  # also sets the paper's fonts and sizes
from matplotlib.lines import Line2D

ROWS = slice(12, 18)                       # MATLAB rows 13:18 of Coffee_TEST
N_BAD = 3                                  # corrupted points per series (editor: three)
SCALE = 3.0                                # replacement values 3 * N(0, 1) (editor: randn * 3)
MEAS = [("ED", "ED", {}), ("Straw-med ($L$=2)", "StrawMed", {"L": 2}), ("KAD$_1$ ($L$=7)", "KAD1-L7", {})]
SETTINGS = ["clean", "isolated", "burst"]
TITLES = {"clean": "Clean", "isolated": "Three isolated outliers", "burst": "Three-point burst"}
# Caption text for the paper (the panels show a tick or cross for the displayed draw and the share of 1000 draws in which
# the 2-cluster cut recovers the two classes): see CAPTION below.
CAPTION = (r"Average-linkage clustering of six Coffee test series (three per class; the example of the editor's pre-review). "
           r"Each panel shows the series (left, coloured by class) and the dendrogram (right). Columns: clean series; three "
           r"isolated outliers per series (values $3\,\mathcal{N}(0,1)$ at random positions); the same three points as one "
           r"burst. Below each panel: $\checkmark$/$\times$, the two classes recovered by the 2-cluster cut in the displayed "
           r"draw, and the percentage of $1000$ independent draws in which they are.")


def coffee():
    res = bm.load_dataset("Coffee", Path(DATA_DIR))
    if res is None:
        raise SystemExit(f"Coffee not found in {DATA_DIR} (set KAD_DATA_DIR)")
    _, _, Xte, yte = res
    return np.asarray(Xte[ROWS], dtype=float), np.asarray(yte[ROWS])


def corrupt(X, setting, rng):
    X = X.copy()
    n, m = X.shape
    for i in range(n):
        if setting == "isolated":
            idx = rng.choice(m, N_BAD, replace=False)
            X[i, idx] = SCALE * rng.standard_normal(N_BAD)
        elif setting == "burst":
            s = rng.integers(0, m - N_BAD + 1)
            X[i, s:s + N_BAD] = SCALE * rng.standard_normal()
    return X


def tree(X, measure, params):
    D = np.asarray(MEASURES[measure]["pairwise"](X, None, params, X.shape[1]), dtype=float)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    return linkage(squareform(D, checks=False), method="average")


CLASS_COLOURS = ("#2f5d8c", "#b5523b")
INK = "0.15"


def draw_dendro_ts(fig, cell, X, Z, y, colours, header=None, rowlabel=None, footer="", letter=None):
    """The editor's style: the series on the left, stacked in leaf order and coloured by class (numbered 1-6 as in his
    example), and the horizontal tree on the right (root at the far right, leaves next to the series)."""
    sub = cell.subgridspec(1, 2, width_ratios=[2.2, 0.75], wspace=0.0)
    asr, at = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    dn = dendrogram(Z, ax=at, orientation="right", no_labels=True, color_threshold=0, above_threshold_color=INK)
    for c in at.collections:
        c.set_linewidth(0.6)
    n, m = len(y), X.shape[1]
    for pos, k in enumerate(dn["leaves"]):            # leaf `pos` sits at height 10 * pos + 5
        x = X[k]
        lo, hi = float(np.min(x)), float(np.max(x))
        base = 10 * pos + 5
        asr.plot(np.arange(m), base - 3.4 + 6.8 * (x - lo) / (hi - lo + 1e-12), color=colours[y[k]], lw=0.6,
                 solid_joinstyle="round")
        asr.text(1.015 * m, base, str(k + 1), ha="left", va="center", fontsize=5.5, color="0.45")
    for ax in (at, asr):
        ax.set_ylim(0, 10 * n)
        ax.axis("off")
    asr.set_xlim(0, 1.06 * m)
    if header:
        asr.set_title(header, loc="left", fontsize=7.5, pad=3)
    if rowlabel:
        asr.text(-0.05, 0.5, rowlabel, transform=asr.transAxes, rotation=90, ha="right", va="center", fontsize=7.5)
    if letter:
        asr.text(0.0, 1.0, f"({letter})", transform=asr.transAxes, ha="left", va="bottom", fontsize=6.5,
                 fontweight="bold", color=INK)
    asr.text(1.0, -0.02, footer, transform=asr.transAxes, ha="right", va="top", fontsize=6, color="0.35")


def verdict(ok, r=None, draws=None):
    """Compact: tick or cross for the shown draw, then the share of draws that recover the classes (see caption)."""
    sym = "\u2713" if ok else "\u00d7"
    return sym if r is None else f"{sym}  {100 * r:.0f}%"


def class_legend(fig, y, colours, y0):
    labs = list(np.unique(y))
    handles = [Line2D([], [], color=colours[l], lw=1.0) for l in labs]
    names = [f"class {l}" for l in labs]
    fig.legend(handles, names, loc="lower center", ncol=len(labs), frameon=False, fontsize=6.5, handlelength=1.6,
               columnspacing=1.6, bbox_to_anchor=(0.5, y0))


def correct(Z, y):
    """Does the 2-cluster cut equal the class partition?"""
    c = fcluster(Z, 2, criterion="maxclust")
    return len({(a, b) for a, b in zip(c, y)}) == 2 and len(set(c)) == 2


# ============================================================ the editor's example, step by step

def editor_corrupt(X, rng):
    """His loop: for each series, three times  index = floor(rand*286); x(index) = randn*3  (with replacement)."""
    X = X.copy()
    n, m = X.shape
    for i in range(n):
        for _ in range(3):
            X[i, rng.integers(0, m)] = 3.0 * rng.standard_normal()
    return X


def movmedian(X, k=5):
    """MATLAB movmedian(x, k): centred window of k points, shrunk at the ends ('shrink', the default)."""
    n, m = X.shape
    h = k // 2
    return np.array([[np.median(x[max(0, t - h): t + h + 1]) for t in range(m)] for x in X])


def ed_tree(X):
    return tree(X, "ED", {})


def editor_replication(out, draws, seed):
    """Three panels as in his PDF: clean (ED), three random outliers per series (ED), then movmedian(., 5) (ED).
    Assumption: his dendro_ts_new(., 2, 1) is ED with average linkage. His random draw cannot be reproduced; the panels
    show the draw with --seed and the titles the share of `draws` draws in which the classes are recovered."""
    X, y = coffee()
    rng = np.random.default_rng(seed + 1)
    rate_out, rate_med = [], []
    for _ in range(draws):
        Xc = editor_corrupt(X, rng)
        rate_out.append(correct(ed_tree(Xc), y))
        rate_med.append(correct(ed_tree(movmedian(Xc)), y))
    Xc = editor_corrupt(X, np.random.default_rng(seed))
    panels = [("1. Clean (ED)", X, None), ("2. Three random outliers per series (ED)", Xc, np.mean(rate_out)),
              ("3. movmedian(x, 5), then ED", movmedian(Xc), np.mean(rate_med))]
    colours = dict(zip(np.unique(y), CLASS_COLOURS))
    heads = ["Clean", "Three outliers per series", "Moving median (5 points)"]
    fig = plt.figure(figsize=(WIDTH, 1.9))
    gs = fig.add_gridspec(1, 3, wspace=0.12, left=0.01, right=0.99, top=0.86, bottom=0.14)
    for j, ((_, D, r), head) in enumerate(zip(panels, heads)):
        Z = ed_tree(D)
        draw_dendro_ts(fig, gs[0, j], D, Z, y, colours, header=head, letter="abc"[j],
                       footer=verdict(correct(Z, y), r, draws if r is not None else None))
    class_legend(fig, y, colours, -0.02)
    fig.savefig(out / "fig_dendrogram_editor.pdf", bbox_inches="tight")
    print("wrote", out / "fig_dendrogram_editor.pdf")
    print(f"editor's example over {draws} draws: classes recovered with outliers (ED) {np.mean(rate_out):.3f}, "
          f"after movmedian(5) {np.mean(rate_med):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--which", choices=["editor", "grid", "both"], default="both",
                    help="editor: his three-step example; grid: ED / Straw-med / KAD1 x clean / isolated / burst")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.which in ("editor", "both"):
        editor_replication(out, a.draws, a.seed)
    if a.which == "editor":
        return
    X, y = coffee()

    # recovery rates over independent draws (clean: one deterministic case)
    rates = []
    for lab, meas, par in MEAS:
        for st in SETTINGS:
            if st == "clean":
                r = float(correct(tree(X, meas, par), y))
            else:
                rng = np.random.default_rng(a.seed + 1)
                r = float(np.mean([correct(tree(corrupt(X, st, rng), meas, par), y) for _ in range(a.draws)]))
            rates.append(dict(measure=meas, setting=st, recovered=r, draws=1 if st == "clean" else a.draws))
    rt = pd.DataFrame(rates)
    rt.to_csv(out / "fig_dendrogram_coffee.csv", index=False)

    # the shown example: one draw per corrupted setting, the same corrupted data for every measure
    rng = np.random.default_rng(a.seed)
    data = {"clean": X, "isolated": corrupt(X, "isolated", rng), "burst": corrupt(X, "burst", rng)}
    colours = dict(zip(np.unique(y), CLASS_COLOURS))
    fig = plt.figure(figsize=(WIDTH, 5.0))
    gs = fig.add_gridspec(len(MEAS), len(SETTINGS), wspace=0.12, hspace=0.38, left=0.05, right=0.99, top=0.94, bottom=0.07)
    for i, (lab, meas, par) in enumerate(MEAS):
        for j, st in enumerate(SETTINGS):
            Z = tree(data[st], meas, par)
            r = rt[(rt.measure == meas) & (rt.setting == st)].recovered.iloc[0]
            draw_dendro_ts(fig, gs[i, j], data[st], Z, y, colours,
                           header=TITLES[st] if i == 0 else None, rowlabel=lab if j == 0 else None,
                           letter="abcdefghi"[3 * i + j],
                           footer=verdict(correct(Z, y), None if st == "clean" else r, a.draws))
    class_legend(fig, y, colours, -0.005)
    fig.savefig(out / "fig_dendrogram_coffee.pdf", bbox_inches="tight")
    print("wrote", out / "fig_dendrogram_coffee.pdf")
    print(rt.pivot(index="measure", columns="setting", values="recovered").loc[[m for _, m, _ in MEAS], SETTINGS].round(3))


if __name__ == "__main__":
    main()
