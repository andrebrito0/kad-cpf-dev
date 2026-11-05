"""
common_ucr.py -- shared pieces of the Section 6 scenarios on UCR series.

Measures are NOT re-implemented here: every distance goes through the registry
of measures/measures.py (aeon wrappers + kad). This module only
adds
  * the measure battery of the scenarios (tuned parameters read from the benchmark
    results; fixed variants),
  * pooling / sampling of same-class pairs and triplets,
  * interior-only spike injection with boundary margin B.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_DIR as DATA_DIR_DEFAULT, RESULTS_DIR, ROOT                 # noqa: E402
from experiments.benchmark import benchmark as bm      # noqa: E402  load_dataset, znorm, seeded_rng
from measures.measures import MEASURES         # noqa: E402

OUT_DIR = RESULTS_DIR / "scenarios"
PER_DATASET_DIR = OUT_DIR / "per_dataset"
DATA_DIR = bm.DATA_DIR_DEFAULT

# Benchmark folders the tuned parameters are read from, in order of preference.
# tuned parameters: tier A of the scope128 runs (SAP amendment 01); run_all --scope overrides
PARAM_SOURCES = [ROOT / "runs" / "A_main_znorm" / "test_spike_mag6"]

# Run configuration. The defaults are the original behaviour: pooled train + test,
# z-normalised, results under results/scenarios/. configure() changes them for one process; run_all.py
# calls it in every worker.
SAMPLE = "pooled"          # "pooled" (train + test) or "test" (test split only)
NORM = "znorm"             # "znorm" or "raw" (series as distributed)
AGG_DIR = None             # set by configure(out_dir=...): aggregates go to <out>/agg


def configure(out_dir=None, sample="pooled", norm="znorm", param_sources=None):
    """Set the sampling split, the normalisation, the output folder and (optionally)
    the benchmark folders the tuned parameters are read from."""
    global SAMPLE, NORM, OUT_DIR, PER_DATASET_DIR, AGG_DIR, PARAM_SOURCES
    assert sample in ("pooled", "test") and norm in ("znorm", "raw")
    SAMPLE, NORM = sample, norm
    if out_dir is not None:
        OUT_DIR = Path(out_dir).resolve()
        PER_DATASET_DIR = OUT_DIR / "per_dataset"
        AGG_DIR = OUT_DIR / "agg"
    if param_sources is not None:
        PARAM_SOURCES = [Path(p) for p in param_sources]


def agg_dir(tag):
    """Folder of the aggregates: <out>/agg when an output folder was given, else
    outputs/agg_<tag>."""
    return AGG_DIR if AGG_DIR is not None else OUT_DIR / f"agg_{tag}"


SEED = 0
N_PAIRS = 40               # same-class pairs (U1, U2) and kept triplets (U3)
MAX_TRIPLET_DRAWS = 20 * N_PAIRS
MAG = 6.0                  # spike size in units of sd(series)
EPS_GRID = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
L_PROP2 = 7                # window of Proposition 2

TUNED = ["KAD1", "KAD2", "DTW", "MSM", "ERP", "LCSS", "EDR"]
# strawman baselines (SAP amendment 01): used when the benchmark source has them, so the paper's shipped results
# (which do not) still run unchanged
TUNED_OPTIONAL = ["StrawMed", "StrawMean", "TWE"]   # TWE: v1 only (dropped in amendment 01)
_P2 = {"L": L_PROP2, "kernel": "equal", "support": "diamond"}
# name -> (registry name, params, KAD power p or None)
FIXED = {
    "KAD1-L7":   ("KAD1", _P2, 1),
    "KAD2-L7":   ("KAD2", _P2, 2),
    "cDTW-L7":   ("cDTW-L7", {}, None),
    "Manhattan": ("Manhattan", {}, None),
    "ED":        ("ED", {}, None),
}
ORDER = ["KAD1-L7", "KAD2-L7", "KAD1", "KAD2", "Manhattan", "ED", "DTW", "cDTW-L7", "MSM", "TWE",
         "ERP", "LCSS", "EDR", "StrawMed", "StrawMean"]
LABELS = {"DTW": "DTW (aeon, squared cost)"}   # used in tables that name the DTW cost


@dataclass
class Measure:
    name: str
    reg: str                 # key in measures.MEASURES
    params: dict
    L_eff: int = 0           # window half-width in points actually used (0 = none)
    kad_p: int | None = None
    prop2: bool = False      # equal kernel + diamond support: Proposition 2 applies
    source: str = ""

    @property
    def theory_slope(self):
        """Proposition 2 + outer root: c_L (KAD1), sqrt(c_L) (KAD2); 1 for
        lock-step Manhattan / ED; NaN otherwise."""
        if self.kad_p and self.prop2:
            c = (2 * self.L_eff + 1) / (self.L_eff + 1) ** 2
            return c if self.kad_p == 1 else float(np.sqrt(c))
        if self.name in ("Manhattan", "ED"):
            return 1.0
        return float("nan")

    @property
    def pairwise(self):
        return MEASURES[self.reg]["pairwise"]


def _kad_L(L, length):
    return min(int(L), length // 4) if L > 0 else 0


def load_params(dataset):
    """Per-dataset parameters chosen at eps = 0 by the benchmark, for every
    tuned measure. Stops with a clear error if the dataset or a measure is
    missing from every source."""
    problems = []
    for src in PARAM_SOURCES:
        f = src / f"{dataset}.csv"
        if not f.exists():
            problems.append(f"{src.name}: no file for {dataset}")
            continue
        df = pd.read_csv(f, usecols=["measure", "eps", "seed_rep", "params"])
        df = df[(df.eps == df.eps.min()) & (df.seed_rep == 0)]
        got = {r.measure: json.loads(r.params) for r in df.itertuples()
               if r.measure in TUNED + TUNED_OPTIONAL}
        missing = [m for m in TUNED if m not in got]
        if not missing:
            return got, src.name
        problems.append(f"{src.name}: measures missing for {dataset}: {missing}")
    raise SystemExit(f"Cannot find tuned parameters for {dataset}:\n  " + "\n  ".join(problems))


def build_battery(dataset, length, tuned_params=None, source=""):
    """The 13 measures of the scenarios for a series length. `tuned_params` maps the
    tuned measure names to their parameter dicts (read from the benchmark)."""
    if tuned_params is None:
        tuned_params, source = load_params(dataset)
    out = {}
    for name in TUNED + [n for n in TUNED_OPTIONAL if n in tuned_params]:
        p = tuned_params[name]
        m = Measure(name, name, p, source=source)
        if name in ("KAD1", "KAD2"):
            m.kad_p = 1 if name == "KAD1" else 2
            m.L_eff = _kad_L(p["L"], length)
            m.prop2 = p.get("kernel") == "equal" and p.get("support", "diamond") == "diamond"
        elif name in ("DTW", "ERP", "LCSS", "EDR"):
            m.L_eff = int(np.ceil(p.get("window", 0.0) * length))   # band half-width
        elif name in ("StrawMed", "StrawMean"):
            m.L_eff = _kad_L(p["L"], length)                         # smoothing half-width
        out[name] = m
    for name, (reg, p, kad_p) in FIXED.items():
        m = Measure(name, reg, p, kad_p=kad_p, source="fixed")
        if kad_p:
            m.L_eff = _kad_L(p["L"], length)
            m.prop2 = True
        elif name == "cDTW-L7":
            m.L_eff = L_PROP2
        out[name] = m
    return [out[n] for n in ORDER if n in out]


def boundary_margin(battery, length):
    """B = min(L_max, (m - 1) // 4), L_max = largest window of any measure."""
    L_max = max(m.L_eff for m in battery)
    return int(min(L_max, (length - 1) // 4)), int(L_max)


def battery_table(battery):
    return pd.DataFrame([{"measure": m.name, "registry": m.reg,
                          "params": json.dumps(m.params), "L_eff": m.L_eff,
                          "theory_slope": m.theory_slope, "source": m.source}
                         for m in battery])


# ------------------------------------------------------------------ data

def load_series(dataset, data_dir=DATA_DIR, sample=None, norm=None):
    """Series to sample from, per the run configuration (SAMPLE, NORM): train + test
    pooled or the test split only, z-normalised or raw. Returns X, y."""
    sample, norm = sample or SAMPLE, norm or NORM
    res = bm.load_dataset(dataset, data_dir)
    if res is None:
        raise SystemExit(f"Cannot load {dataset}")
    Xtr, ytr, Xte, yte = res
    if sample == "test":
        X, y = Xte, np.asarray(yte)
    else:
        X, y = np.vstack([Xtr, Xte]), np.concatenate([np.asarray(ytr), np.asarray(yte)])
    if norm == "znorm":
        X = bm.znorm(X)
    return np.ascontiguousarray(X), y


def load_pooled(dataset, data_dir=DATA_DIR):
    """Train + test pooled, z-normalised (as in the benchmark). Returns X, y."""
    return load_series(dataset, data_dir, sample="pooled", norm="znorm")


def rng_for(dataset, scenario, seed=SEED):
    """Deterministic per dataset and scenario (benchmark.seeded_rng)."""
    return bm.seeded_rng(seed, dataset, 0.0, rep=100 + scenario, split="test")


# --------------------------------------------------------------- sampling

def _classes(y):
    labs, inv = np.unique(y, return_inverse=True)
    return labs, [np.flatnonzero(inv == k) for k in range(len(labs))]


def sample_same_pair(y, rng, classes=None, seen=None, max_tries=800):
    """Class drawn in proportion to its size (classes with >= 2 series), then
    two distinct series of that class. With `seen` (a set), pairs already drawn are
    redrawn (up to max_tries; then the duplicate is accepted) and the new one is added."""
    for _ in range(max_tries if seen is not None else 1):
        i, j = _sample_same_pair(y, rng, classes)
        if seen is None:
            return i, j
        key = (min(i, j), max(i, j))
        if key not in seen:
            seen.add(key)
            return i, j
    return i, j


def _sample_same_pair(y, rng, classes=None):
    _, idx = classes or _classes(y)
    ok = [c for c in idx if len(c) >= 2]
    if not ok:
        raise SystemExit("no class with two series")
    w = np.array([len(c) for c in ok], dtype=float)
    c = ok[rng.choice(len(ok), p=w / w.sum())]
    i, j = rng.choice(c, size=2, replace=False)
    return int(i), int(j)


def sample_triplet(y, rng, classes=None, seen=None, max_tries=800):
    """(anchor, positive, negative): anchor and positive from one class (drawn
    in proportion to size), negative uniformly from another class. With `seen`
    (a set) triplets already drawn are redrawn (up to max_tries)."""
    classes = classes or _classes(y)
    for _ in range(max_tries if seen is not None else 1):
        i, j = _sample_same_pair(y, rng, classes)
        others = np.flatnonzero(y != y[i])
        if len(others) == 0:
            raise SystemExit("single-class dataset")
        t = (i, j, int(rng.choice(others)))
        if seen is None or t not in seen:
            if seen is not None:
                seen.add(t)
            return t
    return t


# ---------------------------------------------------------- contamination

def sd_of(v):
    s = float(np.std(v))
    return s if s > 0 else 1.0


def add_spikes(v, rng, k, B, mag=MAG):
    """k spikes of +/- mag * sd(v) at distinct interior indices in [B, m - B)."""
    if k <= 0:
        return v.copy(), np.array([], dtype=int)
    pool = np.arange(B, len(v) - B)
    idx = np.sort(rng.choice(pool, size=min(k, len(pool)), replace=False))
    out = v.copy()
    out[idx] += rng.choice([-1.0, 1.0], size=len(idx)) * mag * sd_of(v)
    return out, idx


def n_spikes(eps, length):
    return 0 if eps <= 0 else max(1, int(round(eps * length)))


# -------------------------------------------------------------- distances

def dist_row(x, Ys, battery, length):
    """{measure: distances from x to each row of Ys}."""
    X1 = np.ascontiguousarray(np.asarray(x, dtype=np.float64)[None, :])
    Ys = np.ascontiguousarray(np.atleast_2d(np.asarray(Ys, dtype=np.float64)))
    return {m.name: np.asarray(m.pairwise(X1, Ys, m.params, length))[0] for m in battery}


def safe_rel(delta, base, min_base=1e-6):
    """delta / base, NaN where the clean distance is ~0 (LCSS / EDR)."""
    base = np.asarray(base, dtype=float)
    ok = base > min_base
    return np.where(ok, np.asarray(delta) / np.where(ok, base, 1.0), np.nan)
