"""Gate 2d: the scenarios (U1-U3) after the strawman / TWE changes.

    python -m experiments.scenarios.run_all --scope tests/fixtures/paper_v1/benchmark --sample test --n-jobs 18 --out runs/S0/scenarios_v1battery
    python -m experiments.scenarios.run_all --scope runs/S0/S0_gate/test_spike_mag6 --sample test --n-jobs 18 --out runs/S0/scenarios
    pytest -m data tests/test_scenarios_v1.py -rs

1. With v1's battery (v1 parameters: TWE, no strawman) every v1 value is reproduced exactly, U3 included: the code is unchanged
   in effect.
2. With the new battery, U1 and U2 (per-measure, battery-independent) are identical to v1 for the shared measures. U3 is not
   compared: its triplet draws are filtered jointly over the whole battery, so a different battery gives different draws
   (SAP amendment 01, section 7).
"""
import pandas as pd
import pytest

from config import ROOT

pytestmark = pytest.mark.data
V1 = ROOT / "tests" / "fixtures" / "paper_v1" / "scenarios_znorm"
RUNS = {"v1battery": ROOT / "runs" / "S0" / "scenarios_v1battery" / "agg",
        "new": ROOT / "runs" / "S0" / "scenarios" / "agg"}


def _diff(run, metrics_prefix):
    f = RUNS[run] / "summary_per_dataset.csv"
    if not f.exists():
        pytest.skip(f"{f} not found; run the commands in this file's docstring")
    new, v1 = pd.read_csv(f), pd.read_csv(V1 / "summary_per_dataset.csv")
    v1 = v1[v1.measure.isin(set(new.measure)) & v1.metric.str.startswith(metrics_prefix)]
    m = v1.merge(new, on=["dataset", "measure", "metric"], how="left", suffixes=("_v1", "_new"))
    assert m.value_new.notna().all(), f"rows missing: {m[m.value_new.isna()].head()}"
    bad = m[(m.value_v1 - m.value_new).abs() > 1e-9]
    assert bad.empty, f"{len(bad)} values differ\n{bad.head(20).to_string()}"


def test_v1_battery_reproduces_v1_exactly():
    _diff("v1battery", ("u1", "u2", "u3"))


def test_new_battery_u1_u2_match_v1():
    _diff("new", ("u1", "u2"))
