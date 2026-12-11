"""Where the paper scripts read results and write outputs (SAP amendment 01).

Environment variables (all optional):
  KAD_RUNS          folder with the tier outputs (default: runs/ in the repository). Point it at the unpacked results
                    deposit to rebuild every table and figure without running the experiments.
  KAD_PAPER_SOURCE  tiers (default): tiers A (1-NN, z-norm), B (contamination variants), C (1-NN, raw), D (scenarios, z-norm and raw)
                    S0: the gate run S0 (4 datasets, z-norm only), to test the scripts before the tiers are done
                    ("turing" is accepted as an old name of "tiers")
  KAD_PAPER_OUT     output folder (default: <KAD_RUNS>/paper, or <KAD_RUNS>/paper_S0 for the S0 source)
"""
from __future__ import annotations

import os

from config import ROOT

from pathlib import Path

RUNS = Path(os.environ.get("KAD_RUNS", ROOT / "runs")).expanduser().resolve()
_src = os.environ.get("KAD_PAPER_SOURCE", "tiers")
SOURCE = "tiers" if _src == "turing" else _src

_SOURCES = {
    "tiers": {
        "znorm": dict(scen=RUNS / "D_scenarios_znorm", bench=RUNS / "A_main_znorm" / "test_spike_mag6", norm="znorm"),
        "raw": dict(scen=RUNS / "D_scenarios_raw", bench=RUNS / "C_raw" / "test_spike_mag6_raw", norm="raw"),
    },
    "S0": {
        "znorm": dict(scen=RUNS / "S0" / "scenarios", bench=RUNS / "S0" / "S0_gate" / "test_spike_mag6", norm="znorm"),
        "raw": None,
    },
}
if SOURCE not in _SOURCES:
    raise SystemExit(f"KAD_PAPER_SOURCE={SOURCE!r}: use one of {list(_SOURCES)}")

ZN = _SOURCES[SOURCE]["znorm"]
RAW = _SOURCES[SOURCE]["raw"]                      # None when the source has no raw runs
OUT = Path(os.environ.get("KAD_PAPER_OUT", RUNS / ("paper" if SOURCE == "tiers" else f"paper_{SOURCE}"))).expanduser().resolve()
B_VARIANTS = RUNS / "B_variants_znorm"             # tier B: <tag>/<dataset>.csv
SHAPES = ROOT / "data" / "shapes_ucr128.json"
NORMCHK = ROOT / "data" / "normalisation_ucr128.csv"
SAMPLING_CMP = RUNS / "supplement_inputs"          # test vs pooled sampling (optional; not part of the tiers)
