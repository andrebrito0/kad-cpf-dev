"""Where the paper scripts read results and write outputs (SAP amendment 01).

Source: environment variable KAD_PAPER_SOURCE
  turing (default)  the tier outputs in runs/: A (1-NN, z-norm), C (1-NN, raw), D (scenarios, z-norm and raw)
  S0                the gate run runs/S0 (4 datasets, z-norm only), to test the scripts before the tiers are done
Outputs go to runs/paper (runs/paper_S0 for the S0 source).
"""
from __future__ import annotations

import os

from config import ROOT

RUNS = ROOT / "runs"
SOURCE = os.environ.get("KAD_PAPER_SOURCE", "turing")

_SOURCES = {
    "turing": {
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
OUT = RUNS / ("paper" if SOURCE == "turing" else f"paper_{SOURCE}")
B_VARIANTS = RUNS / "B_variants_znorm"             # tier B: <tag>/<dataset>.csv
A_LONG = RUNS / "A_long_znorm" / "test_spike_mag6"  # tier A-long (supplementary)
SHAPES = ROOT / "data" / "shapes_ucr128.json"
NORMCHK = ROOT / "data" / "normalisation_ucr128.csv"
SAMPLING_CMP = RUNS / "supplement_inputs"          # test vs pooled sampling (optional; not part of the tiers)
