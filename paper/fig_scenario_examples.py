"""Figure fig:probes_example (Section 6): the three scenarios on one GunPoint pair / triplet of the test split.

    python -m paper.fig_scenario_examples [--out results/paper]       -> outlier_probes_example_v2.pdf

Needs the UCR data (data/README.md): the series are taken from the GunPoint test split.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from paper.figstyle import OUT, WIDTH


def main(out=OUT):
    """outlier_probes_example_v2: the three scenarios on one GunPoint pair / triplet (test split)."""
    from experiments.scenarios import common_ucr as cu
    cu.configure(sample="test", norm="znorm")
    X, y = cu.load_series("GunPoint")
    length = X.shape[1]
    tuned, src = cu.load_params("GunPoint")
    battery = cu.build_battery("GunPoint", length, tuned, src)
    B, _ = cu.boundary_margin(battery, length)
    rng = np.random.default_rng(4)                     # fixed seed
    classes = cu._classes(y)
    t = np.arange(length)
    C = {"x": "#000000", "y": "#7f7f7f", "z": "#000000", "c": "#D55E00"}   # greyscale-safe: solid black, grey, dotted black; outliers in vermillion
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 4.9), sharex=True)
    lw = 1.0

    def circle(ax, v, idx, alpha=1.0):
        ax.plot(t[idx], v[idx], "o", mfc="none", mec=C["c"], ms=6, mew=0.9, alpha=alpha, zorder=4)

    # (a) single outlier of growing size
    i, j = cu.sample_same_pair(y, rng, classes)
    sd0 = cu.sd_of(X[j]); pos = int(rng.integers(B, length - B)); sgn = float(rng.choice([-1, 1]))
    ax = axes[0]
    ax.plot(t, X[i], color=C["x"], lw=lw)
    ax.plot(t, X[j], color=C["y"], lw=1.4)
    for M, a in ((4, .45), (8, .7), (16, 1.0)):
        v = X[j].copy(); v[pos] += sgn * M * sd0
        ax.plot(t, v, color=C["c"], lw=0.8, alpha=a)
        circle(ax, v, [pos], a)
        ax.annotate(f"$M={M}$", (t[pos], v[pos]), xytext=(5, -2 if M < 16 else 0), textcoords="offset points", fontsize=6.5, va="center", color=C["c"])
    ax.set_ylim(top=ax.get_ylim()[1] * 1.12)
    ax.set_title("Single-outlier growth: one index, $M = 4, 8, 16$ standard deviations of $\\mathbf{y}$", loc="left", fontsize=7.5)
    # (b) multiple point outliers
    i, j = cu.sample_same_pair(y, rng, classes)
    ax = axes[1]
    ax.plot(t, X[i], color=C["x"], lw=lw)
    ax.plot(t, X[j], color=C["y"], lw=1.4)
    yc, idx = cu.add_spikes(X[j], rng, cu.n_spikes(0.10, length), B, cu.MAG)
    ax.plot(t, yc, color=C["c"], lw=0.7)
    circle(ax, yc, idx)
    ax.set_title(r"Multiple point outliers: $\varepsilon = 10\%$ of the points of $\mathbf{y}$, $\pm 6$ standard deviations", loc="left", fontsize=7.5)
    # (c) triplet
    a, p, q = cu.sample_triplet(y, rng, classes)
    ax = axes[2]
    ax.plot(t, X[a], color=C["x"], lw=lw)
    ax.plot(t, X[p], color=C["y"], lw=1.4)
    ax.plot(t, X[q], color=C["z"], lw=lw, ls=":")
    yc, idx = cu.add_spikes(X[p], rng, cu.n_spikes(0.10, length), B, cu.MAG)
    ax.plot(t, yc, color=C["c"], lw=0.7)
    circle(ax, yc, idx)
    ax.set_title(r"Nearest-neighbour preservation: outliers injected into the closer series $\mathbf{y}$", loc="left", fontsize=7.5)
    ax.set_xlabel("Time index")
    for k, ax in enumerate(axes):
        lo, hi = ax.get_ylim()
        if k:
            ax.set_ylim(lo, hi + 0.05 * (hi - lo))
        ax.set_ylabel("z-score")
        ax.grid(alpha=.22, lw=.4)
        ax.text(-0.075, 1.12, "(" + "abc"[k] + ")", transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom")
        ax.margins(x=0.01)
    handles = [Line2D([], [], color=C["x"], lw=lw), Line2D([], [], color=C["y"], lw=1.4),
               Line2D([], [], color=C["z"], lw=lw, ls=":"), Line2D([], [], color=C["c"], lw=0.8),
               Line2D([], [], color=C["c"], marker="o", mfc="none", ls="", ms=6, mew=0.9)]
    labels = [r"$\mathbf{x}$ (anchor / first series)", r"$\mathbf{y}$ (same class)", r"$\mathbf{z}$ (other class, (c) only)",
              "contaminated $\\mathbf{y}$", "injected outlier"]
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.005), columnspacing=1.6, handlelength=2.2)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.955, bottom=0.145, hspace=0.42)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "outlier_probes_example_v2.pdf")
    print("wrote", out / "outlier_probes_example_v2.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT), help="output folder (default results/paper)")
    main(Path(ap.parse_args().out))
