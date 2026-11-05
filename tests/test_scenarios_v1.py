"""Gate 2d: the scenarios (U1-U3) after the strawman change reproduce v1 for the v1 measures.

    python -m experiments.scenarios.run_all --scope runs/S0/S0_gate/test_spike_mag6 --sample test --n-jobs 18 --out runs/S0/scenarios
    pytest -m data tests/test_scenarios_v1.py -rs

Compares runs/S0/scenarios/agg/summary_per_dataset.csv with v1's (tests/fixtures/paper_v1/scenarios_znorm, from tag
v1.0.0-paper) for the 4 S0 datasets and the 13 v1 measures. Expected exception, by design (SAP amendment 01, section 3):
the boundary margin B is the largest window of any measure, so where a strawman window exceeds every v1 window, B grows and
the sampled positions change for all measures. Such datasets are reported and skipped, not failed.
"""
import pandas as pd
import pytest

from config import ROOT

pytestmark = pytest.mark.data
NEW = ROOT / "runs" / "S0" / "scenarios" / "agg"
V1 = ROOT / "tests" / "fixtures" / "paper_v1" / "scenarios_znorm"
DATASETS = ["Chinatown", "ItalyPowerDemand", "Coffee", "ECG200"]

if not (NEW / "summary_per_dataset.csv").exists():
    pytest.skip(f"S0 scenarios not found in {NEW}; run the command in this file's docstring", allow_module_level=True)


@pytest.mark.parametrize("ds", DATASETS)
def test_scenarios_match_v1(ds):
    meta_new, meta_v1 = pd.read_csv(NEW / "meta.csv").set_index("dataset"), pd.read_csv(V1 / "meta.csv").set_index("dataset")
    if int(meta_new.loc[ds, "B"]) != int(meta_v1.loc[ds, "B"]):
        pytest.skip(f"{ds}: margin B {meta_v1.loc[ds, 'B']} -> {meta_new.loc[ds, 'B']} (strawman window larger; "
                    f"expected, sampled positions differ)")
    new, v1 = pd.read_csv(NEW / "summary_per_dataset.csv"), pd.read_csv(V1 / "summary_per_dataset.csv")
    v1 = v1[(v1.dataset == ds) & v1.measure.isin(set(new.measure))]   # TWE dropped (amendment 01, section 9)
    m = v1.merge(new[new.dataset == ds], on=["dataset", "measure", "metric"], how="left", suffixes=("_v1", "_new"))
    assert m.value_new.notna().all(), f"{ds}: v1 rows missing in the new run: {m[m.value_new.isna()].head()}"
    d = (m.value_v1 - m.value_new).abs()
    bad = m[d > 1e-9]
    assert bad.empty, f"{ds}: {len(bad)} values differ\n{bad.head(20).to_string()}"
