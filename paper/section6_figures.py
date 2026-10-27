"""Figures of Section 6 of the paper (vector PDF): driver for the two figure scripts.

    python -m paper.section6_figures [scenarios|probes] [--out results/paper]

``scenarios`` -> paper/fig_scenarios_by_family.py  (fig:scenarios, Sections 6.1-6.3)
``probes``    -> paper/fig_scenario_examples.py    (fig:probes_example; needs the GunPoint data, see data/README.md)
"""
import argparse
from pathlib import Path

from paper import fig_scenario_examples, fig_scenarios_by_family
from paper.figstyle import OUT

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="?", default="scenarios", choices=["scenarios", "probes"])
    ap.add_argument("--out", default=str(OUT), help="output folder (default results/paper)")
    a = ap.parse_args()
    (fig_scenario_examples if a.which == "probes" else fig_scenarios_by_family).main(Path(a.out))
