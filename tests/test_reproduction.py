"""Gate 2 (reproduction): the S0 run reproduces the paper's v1 rows (tests/fixtures/paper_v1, from tag v1.0.0-paper).

    python -m experiments.engine.run configs/S0_gate.yaml --n-jobs 20
    pytest -m data tests/test_reproduction.py

Compares, for the 4 datasets of S0 and every measure in the shipped files (11 tuned + KAD1-L7, KAD2-L7): the tuned
parameters, the LOOCV accuracy and the test accuracy of every (eps, replicate). The shipped results were computed from
aeon's .ts files, S0 from the official .tsv files, so a failure can come from the data source as well as from the code:
look at the differing rows before deciding (SAP amendment 01, section 7).
"""
import json

import pandas as pd
import pytest

from config import ROOT

pytestmark = pytest.mark.data
RUN = ROOT / "runs" / "S0" / "S0_gate" / "test_spike_mag6"
FIXTURE = ROOT / "tests" / "fixtures" / "paper_v1"
SHIPPED = [FIXTURE / "benchmark", FIXTURE / "benchmark_L7"]
DATASETS = ["Chinatown", "ItalyPowerDemand", "Coffee", "ECG200"]

if not RUN.exists():
    pytest.skip(f"S0 run not found ({RUN}); run configs/S0_gate.yaml first", allow_module_level=True)


@pytest.mark.parametrize("ds", DATASETS)
def test_matches_shipped(ds):
    new = pd.read_csv(RUN / f"{ds}.csv")
    old = pd.concat([pd.read_csv(d / f"{ds}.csv") for d in SHIPPED if (d / f"{ds}.csv").exists()])
    old = old[old.measure.isin(set(new.measure))]                 # TWE dropped (SAP amendment 01, section 9)
    key = ["measure", "eps", "seed_rep"]
    m = old.merge(new, on=key, suffixes=("_old", "_new"), how="left", validate="one_to_one")
    assert m.test_acc_new.notna().all(), "measures / rows missing in the new run"
    diffs = []
    for r in m.itertuples():
        if json.loads(r.params_old) != json.loads(r.params_new):
            diffs.append(f"{r.measure} eps={r.eps} rep={r.seed_rep}: params {r.params_old} -> {r.params_new}")
        elif abs(r.test_acc_old - r.test_acc_new) > 1e-12:
            diffs.append(f"{r.measure} eps={r.eps} rep={r.seed_rep}: test_acc {r.test_acc_old} -> {r.test_acc_new}")
        elif pd.notna(r.loocv_acc_old) and abs(r.loocv_acc_old - r.loocv_acc_new) > 1e-12:
            diffs.append(f"{r.measure}: loocv_acc {r.loocv_acc_old} -> {r.loocv_acc_new}")
    assert not diffs, f"{ds}: {len(diffs)} differences\n" + "\n".join(diffs[:30])
