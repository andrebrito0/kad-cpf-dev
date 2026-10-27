"""Write the compact per-dataset values that the paper's tables and figures need.

    python -m paper.export_compact --scen-dir <scenarios run folder> --out results/scenarios_znorm/compact

A scenarios run (experiments/scenarios/run_all.py) writes one file per dataset and outcome with one row per pair
or triplet (about 160 MB for the 50 datasets). The paper only uses per-dataset summaries of them (medians and means over
the pairs or triplets of each dataset), which are small. This script computes exactly those summaries with the same code
as paper/section6_stats.py and writes them as CSV, so that tables and figures can be regenerated without the per-pair files.
"""
import argparse
from pathlib import Path

from paper import section6_stats as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen-dir", required=True, help="a scenarios run folder with per_dataset/ and agg/")
    ap.add_argument("--out", default=None, help="default: <scen-dir>/compact")
    ap.add_argument("--norm", choices=["znorm", "raw"], default="znorm")
    a = ap.parse_args()
    scen = Path(a.scen_dir)
    sc = S.Scenarios(scen, "test", a.norm)
    out = Path(a.out) if a.out else scen / "compact"
    sc.save_compact(out)
    print(f"{len(sc.names)} datasets -> {out}")


if __name__ == "__main__":
    main()
