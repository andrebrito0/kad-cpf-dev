"""Configuration, data, block planning and the two task kinds (tune, eval) of the engine.

Exactness. The original code computes D = pairwise(X, None) for LOOCV and D = pairwise(test, train) for evaluation and
takes np.argmin along rows. Here:
  * LOOCV: diagonal blocks are pairwise(X[I], None), off-diagonal blocks (I before J) pairwise(X[I], X[J]); every pair is
    therefore computed in the same orientation (earlier series first) as the symmetric full-matrix code of aeon and kad;
  * evaluation: pairwise(test[K], train), i.e. a subset of the rows of the original matrix;
  * the per-block argmins are merged with np.argmin's rules (first NaN wins; otherwise smallest value, ties to the
    smallest column index), so the predicted neighbour is the one the full matrix gives.
tests/test_engine.py checks this against the original functions for every measure.
"""
from __future__ import annotations

import functools
import json
import math
import os
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from config import DATA_DIR, ROOT

# The 14 measures of the experiments (SAP amendment 01, sections 4 and 9).
# TWE dropped before tier A on cost (SAP amendment 01, section 9)
DEFAULT_MEASURES = ["ED", "Manhattan", "DTW", "cDTW-L", "MSM", "ERP", "LCSS", "EDR",
                    "KAD1", "KAD2", "StrawMed", "StrawMean", "KAD1-L7", "KAD2-L7"]

# A measure tuned to L = 0 is its lock-step equivalent (used by the run checks).
L0_EQUIVALENT = {"KAD1": "Manhattan", "KAD2": "ED", "StrawMed": "ED", "StrawMean": "ED", "cDTW-L": "ED"}


# ============================================================ configuration

@dataclass
class Config:
    name: str
    norm: str = "znorm"
    datasets: list = field(default_factory=list)
    measures: list = field(default_factory=lambda: list(DEFAULT_MEASURES))
    contaminations: list = field(default_factory=lambda: [{"regime": "test", "contam": "spike", "mag": 6.0}])
    eps: list = field(default_factory=lambda: [0.0, 0.05, 0.1, 0.2])
    n_seeds: int = 5
    seed: int = 0
    burst_len: int = 5
    stages: list = field(default_factory=lambda: ["tune", "eval"])
    work_target: float = 4e10            # work units per task (pairs x per-pair weight); calibrated by the pilot
    runs_dir: Path = ROOT / "runs"
    data_dir: Path = DATA_DIR
    n_seeds_3: list = field(default_factory=list)          # fallback 1 (SAP 8)
    subsample_tuning: list = field(default_factory=list)   # fallback 2 (SAP 8)
    subsample_n: int = 1000
    pilot_sample: dict = field(default_factory=dict)       # {dataset: k} -> only k tasks per (stage, measure)
    exclude: list = field(default_factory=list)
    length_excluded: list = field(default_factory=list)   # datasets outside [min_length, max_length]

    @property
    def out_dir(self):
        return self.runs_dir / self.name

    @property
    def tuning_dir(self):
        return self.runs_dir / "tuning" / self.norm


def _read_list(spec):
    """A list in the YAML, or a path (relative to the repository) to a file with one name per line."""
    if isinstance(spec, (list, tuple)):
        return [str(x) for x in spec]
    p = Path(spec)
    p = p if p.is_absolute() else ROOT / p
    return [l.strip() for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")]


def load_config(path, require_exclude_file=True):
    import yaml
    raw = yaml.safe_load(Path(path).read_text())
    cfg = Config(name=raw["name"])
    for k in ("norm", "n_seeds", "seed", "burst_len", "work_target", "subsample_n", "stages", "pilot_sample"):
        if k in raw:
            setattr(cfg, k, raw[k])
    cfg.datasets = _read_list(raw["datasets"])
    if "measures" in raw and raw["measures"] != "default":
        cfg.measures = _read_list(raw["measures"])
    if "contaminations" in raw:
        cfg.contaminations = [{"regime": c["regime"], "contam": c["contam"], "mag": float(c["mag"])}
                              for c in raw["contaminations"]]
    if "eps" in raw:
        cfg.eps = [float(e) for e in raw["eps"]]
    if "runs_dir" in raw:
        cfg.runs_dir = ROOT / raw["runs_dir"]
    # YAML 1.1 reads 2.0e6 (no exponent sign) as a string: convert the numeric fields explicitly
    cfg.work_target, cfg.n_seeds, cfg.seed = float(cfg.work_target), int(cfg.n_seeds), int(cfg.seed)
    cfg.burst_len, cfg.subsample_n = int(cfg.burst_len), int(cfg.subsample_n)
    cfg.pilot_sample = {str(k): int(v) for k, v in (cfg.pilot_sample or {}).items()}
    if os.environ.get("KAD_DATA_DIR"):
        cfg.data_dir = Path(os.environ["KAD_DATA_DIR"])
    fb = raw.get("fallback", {}) or {}
    if raw.get("fallback_file"):
        f = ROOT / raw["fallback_file"]
        if f.exists():
            fb = {**fb, **json.loads(f.read_text())}
    cfg.n_seeds_3 = list(fb.get("n_seeds_3", []))
    cfg.subsample_tuning = list(fb.get("subsample_tuning", []))
    excl = list(raw.get("exclude", []))
    if raw.get("exclude_file"):
        f = ROOT / raw["exclude_file"]
        if f.exists():
            excl += json.loads(f.read_text())["exclude"]
        elif require_exclude_file:
            raise SystemExit(f"exclude_file {f} does not exist yet (write it with experiments.engine.project --b-scope)")
    cfg.exclude = excl
    cfg.datasets = [d for d in cfg.datasets if d not in set(excl)]
    if "max_length" in raw or "min_length" in raw:          # length cap (SAP amendment 01, section 9)
        shp = json.loads((ROOT / "data" / "shapes_ucr128.json").read_text())
        lo, hi = int(raw.get("min_length", 0)), int(raw.get("max_length", 10 ** 9))
        cfg.length_excluded = [d for d in cfg.datasets if not lo <= shp[d]["length"] <= hi]
        cfg.datasets = [d for d in cfg.datasets if d not in set(cfg.length_excluded)]
    from measures.measures import MEASURES
    bad = [m for m in cfg.measures if m not in MEASURES]
    if bad:
        raise SystemExit(f"unknown measure(s) {bad}")
    assert cfg.norm in ("znorm", "raw")
    return cfg


def contam_tag(c, norm):
    """Same folder names as benchmark.py: <regime>_<contam>_mag<mag>[_raw]."""
    return f"{c['regime']}_{c['contam']}_mag{c['mag']:g}" + ("_raw" if norm == "raw" else "")


def n_seeds_for(cfg, dataset):
    return min(cfg.n_seeds, 3) if dataset in cfg.n_seeds_3 else cfg.n_seeds


def eps_reps(cfg, dataset):
    """(eps, replicate) pairs in benchmark.py's order: eps = 0 once, other eps n_seeds times."""
    k = n_seeds_for(cfg, dataset)
    return [(e, r) for e in cfg.eps for r in range(1 if e <= 0 else k)]


def eps_code(eps):
    return f"{int(round(eps * 1e6)):07d}"


# ============================================================ data (cached per worker process)

@functools.lru_cache(maxsize=4)
def prepared(dataset, norm, data_dir):
    """Normalised train / test arrays, the raw-regime grid scale and the source flag."""
    from experiments.benchmark import benchmark as bm
    from data.ucr import dataset_dir
    res = bm.load_dataset(dataset, Path(data_dir))
    if res is None:
        raise RuntimeError(f"{dataset}: cannot be loaded (unequal length or no complete series)")
    Xtr, ytr, Xte, yte = res
    if norm == "znorm":
        Xtr, Xte, scale = bm.znorm(Xtr), bm.znorm(Xte), 1.0
    else:
        scale = float(np.median(Xtr.std(axis=1)))
    adjusted = bool(dataset_dir(dataset, data_dir)[1])
    return {"Xtr": np.ascontiguousarray(Xtr), "ytr": np.asarray(ytr), "Xte": np.ascontiguousarray(Xte),
            "yte": np.asarray(yte), "length": int(Xtr.shape[1]), "scale": scale, "adjusted": adjusted}


@functools.lru_cache(maxsize=4)
def contaminated(dataset, norm, data_dir, regime, contam, mag, eps, rep, seed, burst_len):
    """(train reference, test set) for one (eps, replicate): benchmark.py's construction, same seeds."""
    from experiments.benchmark import benchmark as bm
    P = prepared(dataset, norm, data_dir)
    te = bm.contaminate(P["Xte"], eps, bm.seeded_rng(seed, dataset, eps, rep, "test"),
                        mag=mag, kind=contam, burst_len=burst_len)
    if regime == "both":
        tr = bm.contaminate(P["Xtr"], eps, bm.seeded_rng(seed, dataset, eps, rep, "train"),
                            mag=mag, kind=contam, burst_len=burst_len)
    else:
        tr = P["Xtr"]
    return np.ascontiguousarray(tr), np.ascontiguousarray(te)


def tuning_indices(cfg, dataset, ytr):
    """All training series, or the stratified subsample of fallback 2 (proportional allocation, at least one per class,
    deterministic seed)."""
    n = len(ytr)
    if dataset not in cfg.subsample_tuning or n <= cfg.subsample_n:
        return np.arange(n)
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, zlib.crc32(dataset.encode()), 7]))
    labs, inv = np.unique(ytr, return_inverse=True)
    counts = np.bincount(inv)
    exact = counts * cfg.subsample_n / n
    alloc = np.maximum(1, np.floor(exact).astype(int))
    alloc = np.minimum(alloc, counts)
    order = np.argsort(-(exact - np.floor(exact)))
    i = 0
    while alloc.sum() < cfg.subsample_n and i < 10 * len(order):
        k = order[i % len(order)]
        if alloc[k] < counts[k]:
            alloc[k] += 1
        i += 1
    pick = [rng.choice(np.flatnonzero(inv == k), size=alloc[k], replace=False) for k in range(len(labs))]
    return np.sort(np.concatenate(pick))


# ============================================================ grids

def tuning_grid(measure, cfg, dataset):
    """The grid benchmark.tune_measure would use (raw regime: absolute grids scaled)."""
    from measures.measures import MEASURES, resolve_grid
    from experiments.benchmark.benchmark import ABS_SCALE_PARAMS
    P = prepared(dataset, cfg.norm, str(cfg.data_dir))
    spec = MEASURES[measure]
    grid = resolve_grid(spec, P["Xtr"], P["length"])
    if P["scale"] != 1.0 and measure in ABS_SCALE_PARAMS:
        keys = ABS_SCALE_PARAMS[measure]
        grid = [{**g, **{k: g[k] * P["scale"] for k in keys}} for g in grid]
    return grid


# ============================================================ cost model and blocks

def pair_weight(measure, m):
    """Relative cost of one distance: m for lock-step / strawman, m * |D_L| for KAD, m^2 for elastic and edit measures.
    Only ratios within one measure matter (the pilot fits one rate per measure)."""
    from measures.measures import MEASURES
    fam = MEASURES[measure].get("family", "")
    if fam in ("lock-step", "strawman"):
        return float(m)
    if fam == "proposed":
        Lc = min(15, max(0, m // 4))
        return float(m * (2 * Lc * Lc + 2 * Lc + 1))
    return float(m) * m


def row_blocks(n, size):
    size = max(1, int(size))
    return [(a, min(n, a + size)) for a in range(0, n, size)]


def loocv_blocks(n, m, measure, work_target):
    b = max(64, int(math.sqrt(work_target / pair_weight(measure, m))))
    return row_blocks(n, n if b >= n else b)


def eval_blocks(n_test, n_train, m, measure, work_target):
    b = max(1, int(work_target / (n_train * pair_weight(measure, m))))
    return row_blocks(n_test, n_test if b >= n_test else b)


def dataset_cost(shape):
    """Sorting key only (largest first): benchmark.py's formula."""
    return (shape["n_train"] ** 2 / 2 + shape["n_test"] * shape["n_train"]) * shape["length"] ** 2


# ============================================================ argmin merge (np.argmin semantics)

def argmin_rows(D):
    """Per row: (index, value) of np.argmin."""
    idx = np.argmin(D, axis=1)
    return idx, D[np.arange(D.shape[0]), idx]


def merge_argmin(cur_idx, cur_val, new_idx, new_val):
    """Combine two candidate (index, value) arrays as np.argmin over the union of their columns would:
    a NaN beats any number (first NaN wins); otherwise the smaller value, ties to the smaller index."""
    cn, nn = np.isnan(cur_val), np.isnan(new_val)
    take = np.where(nn & ~cn, True,
           np.where(cn & ~nn, False,
           np.where(nn & cn, new_idx < cur_idx,
                    (new_val < cur_val) | ((new_val == cur_val) & (new_idx < cur_idx)))))
    return np.where(take, new_idx, cur_idx), np.where(take, new_val, cur_val)


def reduce_candidates(n, parts):
    """Merge per-block candidates into one predicted neighbour per row.
    parts: iterable of (rows, cand, vals) with unique rows inside each part. The merge is the minimum of a total order
    (NaN first by index, then value, then index), so the result does not depend on the order of the parts."""
    best_i = np.full(n, -1, dtype=np.int64)
    best_v = np.full(n, np.inf)
    have = np.zeros(n, dtype=bool)
    for rows, cand, vals in parts:
        rows, cand, vals = np.asarray(rows), np.asarray(cand), np.asarray(vals, dtype=np.float64)
        new = ~have[rows]
        best_i[rows[new]], best_v[rows[new]] = cand[new], vals[new]
        have[rows[new]] = True
        old = ~new
        if old.any():
            r = rows[old]
            bi, bv = merge_argmin(best_i[r], best_v[r], cand[old], vals[old])
            best_i[r], best_v[r] = bi, bv
    if not have.all():
        raise RuntimeError(f"{int((~have).sum())} rows without a candidate")
    return best_i


# ============================================================ file layout

def tune_json(cfg, dataset, measure):
    return cfg.tuning_dir / dataset / f"{measure}.json"


def _bsize(blocks):
    return blocks[0][1] - blocks[0][0]


def tune_work(cfg, dataset, measure, gi, bi, bj, blocks):
    """The block size is part of the name, so files from a run with another work_target are never mixed in."""
    return (cfg.tuning_dir / "_work" / dataset / measure /
            f"g{gi:03d}_s{_bsize(blocks)}_{bi:04d}_{bj:04d}.npz")


def eval_work(cfg, tag, dataset, measure, eps, rep, k, blocks):
    return (cfg.out_dir / "_work" / tag / dataset / measure /
            f"e{eps_code(eps)}_r{rep}_s{_bsize(blocks)}_b{k:05d}.npz")


def result_csv(cfg, tag, dataset):
    return cfg.out_dir / tag / f"{dataset}.csv"


def _save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + f".tmp{os.getpid()}.npz")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _error(cfg, task, exc):
    import traceback
    d = cfg.out_dir / "_errors"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{'_'.join(str(x) for x in task)}.log").write_text(traceback.format_exc())
    return ("error", task, repr(exc))


# ============================================================ pure block computations (tested in tests/test_engine.py)

def loocv_block(pw, X, params, m, blocks, bi, bj):
    """Candidates of one LOOCV block: (rows, candidate columns, values, number of pairs)."""
    (a, b), (c, d) = blocks[bi], blocks[bj]
    if bi == bj:
        D = np.array(pw(X[a:b], None, params, m), dtype=np.float64)
        np.fill_diagonal(D, np.inf)
        i, v = argmin_rows(D)
        return np.arange(a, b), i + a, v, (b - a) * (b - a - 1) / 2
    D = np.asarray(pw(X[a:b], X[c:d], params, m), dtype=np.float64)
    i, v = argmin_rows(D)                    # rows of block I, candidates in block J
    j, w = argmin_rows(D.T)                  # rows of block J, candidates in block I
    return (np.concatenate([np.arange(a, b), np.arange(c, d)]), np.concatenate([i + c, j + a]),
            np.concatenate([v, w]), (b - a) * (d - c))


def eval_block(pw, te, tr, params, m, blocks, k):
    """Nearest training series of the test rows of block k: (rows, candidate columns)."""
    a, b = blocks[k]
    D = np.asarray(pw(te[a:b], tr, params, m), dtype=np.float64)
    return np.arange(a, b), np.argmin(D, axis=1)


def select_params(grid, accs, tiebreak):
    """benchmark.tune_measure's choice: best LOOCV accuracy; among ties (np.isclose, atol 1e-12) the largest tiebreak
    key, else the first grid entry."""
    accs = np.asarray(accs)
    best_acc = float(accs.max())
    tied = [g for g, a in zip(grid, accs) if np.isclose(a, best_acc, atol=1e-12)]
    best = max(tied, key=tiebreak) if tiebreak else tied[0]
    return best, best_acc, len(tied)


# ============================================================ tasks

def run_tune_task(cfg, task, threads=1):
    """task = ("tune", dataset, measure, gi, bi, bj, blocks)."""
    try:
        import numba
        numba.set_num_threads(threads)
        from measures.measures import MEASURES
        _, ds, measure, gi, bi, bj, blocks = task
        P = prepared(ds, cfg.norm, str(cfg.data_dir))
        X = np.ascontiguousarray(P["Xtr"][tuning_indices(cfg, ds, P["ytr"])])
        params = tuning_grid(measure, cfg, ds)[gi]
        t0 = time.time()
        rows, cand, vals, pairs = loocv_block(MEASURES[measure]["pairwise"], X, params, P["length"], blocks, bi, bj)
        secs = time.time() - t0
        _save(tune_work(cfg, ds, measure, gi, bi, bj, blocks), rows=rows, cand=cand, vals=vals, secs=secs,
              units=pairs * pair_weight(measure, P["length"]))
        return ("ok", task[:6], secs)
    except Exception as e:
        return _error(cfg, task[:6], e)


def run_eval_task(cfg, task, threads=1):
    """task = ("eval", tag, contamination dict, dataset, measure, eps, rep, k, blocks)."""
    try:
        import numba
        numba.set_num_threads(threads)
        from measures.measures import MEASURES
        _, tag, c, ds, measure, eps, rep, k, blocks = task
        P = prepared(ds, cfg.norm, str(cfg.data_dir))
        tr, te = contaminated(ds, cfg.norm, str(cfg.data_dir), c["regime"], c["contam"], c["mag"], eps, rep,
                              cfg.seed, cfg.burst_len)
        params = tuned_params(cfg, ds, measure)["params"]
        t0 = time.time()
        rows, cand = eval_block(MEASURES[measure]["pairwise"], te, tr, params, P["length"], blocks, k)
        secs = time.time() - t0
        _save(eval_work(cfg, tag, ds, measure, eps, rep, k, blocks), rows=rows, cand=cand, secs=secs,
              units=len(rows) * tr.shape[0] * pair_weight(measure, P["length"]))
        return ("ok", (tag, ds, measure, eps, rep, k), secs)
    except Exception as e:
        return _error(cfg, ("eval", task[1], task[3], task[4], eps_code(task[5]), task[6], task[7]), e)


def tuned_params(cfg, dataset, measure):
    """The cached tuning result; in pilot mode (tuning sampled, not complete) the LAST grid entry, the costliest
    for windowed measures, so the projection errs on the safe side."""
    f = tune_json(cfg, dataset, measure)
    if f.exists():
        return json.loads(f.read_text())
    if dataset in cfg.pilot_sample:
        return {"params": tuning_grid(measure, cfg, dataset)[-1], "pilot": True}
    raise RuntimeError(f"no tuned parameters for {dataset}/{measure} (run the tune stage first)")
