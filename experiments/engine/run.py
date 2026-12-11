"""Run one tier of the experiments from a YAML config.

    python -m experiments.engine.run configs/A_main_znorm.yaml --n-jobs 20          # tune -> eval -> collect -> checks
    python -m experiments.engine.run configs/A_main_znorm.yaml --plan               # task counts and work, nothing run
    python -m experiments.engine.run configs/A_main_znorm.yaml --stage collect      # only rebuild the result CSVs

Stages
  tune     LOOCV 1-NN on the clean training split, in row blocks; reduced into runs/tuning/<norm>/<dataset>/<measure>.json
           (shared by every config with the same normalisation, so tier B never re-tunes)
  eval     train-vs-test 1-NN for every contamination configuration, (eps, replicate) and test-row block
  collect  one CSV per dataset in runs/<name>/<tag>/, same columns as experiments/benchmark/benchmark.py (+ tune_n,
           fallback, adjusted), so the analysis and paper scripts read them unchanged
Everything resumes: finished tasks (their .npz files), tuning results and CSVs are skipped.
Cores: n_jobs x threads must not exceed $KAD_MAX_CORES (default 20: the per-user core limit of the server the results were produced on).
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from config import ROOT
from experiments.engine import core as C


# ============================================================ shapes

def shapes(cfg):
    f = ROOT / "data" / "shapes_ucr128.json"
    known = json.loads(f.read_text()) if f.exists() else {}
    out = {}
    for ds in cfg.datasets:
        if ds in known:
            out[ds] = known[ds]
        else:
            P = C.prepared(ds, cfg.norm, str(cfg.data_dir))
            out[ds] = {"n_train": len(P["ytr"]), "n_test": len(P["yte"]), "length": P["length"]}
    return out


def by_cost(cfg, sh):
    return sorted(cfg.datasets, key=lambda d: -C.dataset_cost(sh[d]))


def _sample(tasks, k):
    """k tasks evenly spread over the list (pilot mode)."""
    if k >= len(tasks):
        return tasks
    pos = np.linspace(0, len(tasks) - 1, k).round().astype(int)
    return [tasks[i] for i in sorted(set(pos))]


# ============================================================ planning

def plan_tune(cfg, sh, include_done=False):
    tasks = []
    for ds in by_cost(cfg, sh):
        P = C.prepared(ds, cfg.norm, str(cfg.data_dir))
        n = len(C.tuning_indices(cfg, ds, P["ytr"]))
        for measure in cfg.measures:
            if C.tune_json(cfg, ds, measure).exists() and not include_done:
                continue
            grid = C.tuning_grid(measure, cfg, ds)
            if len(grid) == 1:
                continue                                           # nothing to tune (written by reduce_tune)
            blocks = C.loocv_blocks(n, P["length"], measure, cfg.work_target)
            mt = [("tune", ds, measure, gi, bi, bj, blocks)
                  for gi in range(len(grid)) for bi in range(len(blocks)) for bj in range(bi, len(blocks))]
            if ds in cfg.pilot_sample:
                mt = _sample(mt, int(cfg.pilot_sample[ds]))
            tasks += [t for t in mt if include_done or not C.tune_work(cfg, *t[1:7]).exists()]
    return tasks


def plan_eval(cfg, sh, include_done=False, warn=True):
    tasks = []
    for c in cfg.contaminations:
        tag = C.contam_tag(c, cfg.norm)
        for ds in by_cost(cfg, sh):
            if C.result_csv(cfg, tag, ds).exists() and not include_done:
                continue
            s = sh[ds]
            for measure in cfg.measures:
                try:
                    C.tuned_params(cfg, ds, measure)
                except RuntimeError:
                    if warn:
                        print(f"  [wait] {ds}/{measure}: not tuned yet", flush=True)
                    continue
                blocks = C.eval_blocks(s["n_test"], s["n_train"], s["length"], measure, cfg.work_target)
                mt = [("eval", tag, c, ds, measure, e, r, k, blocks)
                      for e, r in C.eps_reps(cfg, ds) for k in range(len(blocks))]
                if ds in cfg.pilot_sample:
                    mt = _sample([t for t in mt if t[5] > 0], int(cfg.pilot_sample[ds]))
                tasks += [t for t in mt
                          if include_done or not C.eval_work(cfg, tag, ds, measure, *t[5:9]).exists()]
    return tasks


# ============================================================ execution

def execute(cfg, tasks, n_jobs, threads, label):
    if not tasks:
        print(f"[{label}] nothing to do", flush=True)
        return 0
    from joblib import Parallel, delayed
    fn = C.run_tune_task if label == "tune" else C.run_eval_task
    print(f"[{label}] {len(tasks)} tasks on {n_jobs} workers", flush=True)
    t0 = last = time.time()
    done = errors = 0
    gen = Parallel(n_jobs=n_jobs, return_as="generator_unordered", batch_size=1, pre_dispatch="3*n_jobs")(
        delayed(fn)(cfg, t, threads) for t in tasks)
    for status, task, info in gen:
        done += 1
        if status == "error":
            errors += 1
            print(f"  [error] {task}: {info}", flush=True)
        now = time.time()
        if now - last > 60 or done == len(tasks):
            el = now - t0
            eta = el / done * (len(tasks) - done)
            print(f"  [{label}] {done}/{len(tasks)} ({100 * done / len(tasks):.1f}%), {errors} errors, "
                  f"{el / 3600:.2f} h elapsed, ETA {eta / 3600:.2f} h", flush=True)
            last = now
    return errors


# ============================================================ reduce / collect

def reduce_tune(cfg, sh):
    """Write the tuning JSON of every (dataset, measure) whose blocks are all done: benchmark.tune_measure's choice."""
    from measures.measures import MEASURES
    n_written = n_missing = 0
    for ds in by_cost(cfg, sh):
        if ds in cfg.pilot_sample:
            continue                                               # pilot: tuning is sampled, never complete
        P = C.prepared(ds, cfg.norm, str(cfg.data_dir))
        idx = C.tuning_indices(cfg, ds, P["ytr"])
        y = P["ytr"][idx]
        for measure in cfg.measures:
            out = C.tune_json(cfg, ds, measure)
            if out.exists():
                continue
            grid = C.tuning_grid(measure, cfg, ds)
            info = {"dataset": ds, "measure": measure, "norm": cfg.norm, "n_train": int(len(P["ytr"])),
                    "tune_n": int(len(idx)), "fallback": "subsample_tuning" if len(idx) < len(P["ytr"]) else "",
                    "grid": grid}
            if len(grid) == 1:
                rec = {**info, "params": grid[0], "loocv_acc": None, "tune_s": 0.0, "n_tied": 1, "accs": None}
            else:
                blocks = C.loocv_blocks(len(idx), P["length"], measure, cfg.work_target)
                pairs = [(bi, bj) for bi in range(len(blocks)) for bj in range(bi, len(blocks))]
                files = [[C.tune_work(cfg, ds, measure, gi, bi, bj, blocks) for bi, bj in pairs] for gi in range(len(grid))]
                if not all(f.exists() for fl in files for f in fl):
                    n_missing += 1
                    continue
                accs, secs = [], 0.0
                for fl in files:
                    parts = []
                    for f in fl:
                        z = np.load(f)
                        parts.append((z["rows"], z["cand"], z["vals"]))
                        secs += float(z["secs"])
                    pred = C.reduce_candidates(len(idx), parts)
                    accs.append(float(np.mean(y[pred] == y)))
                best, best_acc, n_tied = C.select_params(grid, accs, MEASURES[measure].get("tiebreak"))
                rec = {**info, "params": best, "loocv_acc": best_acc, "tune_s": secs, "n_tied": n_tied,
                       "accs": accs}
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(rec, indent=1))
            os.replace(tmp, out)
            n_written += 1
    print(f"[reduce] {n_written} tuning results written, {n_missing} incomplete", flush=True)
    return n_missing


def collect(cfg, sh):
    """One CSV per dataset and contamination configuration, columns as benchmark.py (+ tune_n, fallback, adjusted)."""
    import pandas as pd
    from measures.measures import MEASURES
    n_written = n_incomplete = 0
    fallbacks = {}
    for c in cfg.contaminations:
        tag = C.contam_tag(c, cfg.norm)
        for ds in cfg.datasets:
            if ds in cfg.pilot_sample:
                continue
            out = C.result_csv(cfg, tag, ds)
            fb = [f for f, lst in (("n_seeds_3", cfg.n_seeds_3), ("subsample_tuning", cfg.subsample_tuning))
                  if ds in lst]
            if fb:
                fallbacks[ds] = fb
            if out.exists():
                continue
            P = C.prepared(ds, cfg.norm, str(cfg.data_dir))
            s = sh[ds]
            rows, complete = [], True
            for measure in cfg.measures:
                tj = C.tune_json(cfg, ds, measure)
                if not tj.exists():
                    complete = False
                    break
                t = json.loads(tj.read_text())
                blocks = C.eval_blocks(s["n_test"], s["n_train"], s["length"], measure, cfg.work_target)
                for e, r in C.eps_reps(cfg, ds):
                    files = [C.eval_work(cfg, tag, ds, measure, e, r, k, blocks) for k in range(len(blocks))]
                    if not all(f.exists() for f in files):
                        complete = False
                        break
                    parts, secs = [], 0.0
                    for f in files:
                        z = np.load(f)
                        parts.append((z["rows"], z["cand"], np.zeros(len(z["rows"]))))
                        secs += float(z["secs"])
                    pred = C.reduce_candidates(len(P["yte"]), parts)
                    acc = float(np.mean(P["ytr"][pred] == P["yte"]))
                    rows.append({
                        "dataset": ds, "measure": measure, "family": MEASURES[measure].get("family", ""),
                        "regime": c["regime"], "contam": c["contam"], "mag": c["mag"], "eps": e, "seed_rep": r,
                        "params": json.dumps(t["params"]), "loocv_acc": t["loocv_acc"], "n_tied": t["n_tied"],
                        "test_acc": acc, "tune_s": t["tune_s"], "test_s": secs,
                        "n_train": len(P["ytr"]), "n_test": len(P["yte"]), "length": P["length"],
                        **({"norm": cfg.norm, "scale": P["scale"]} if cfg.norm != "znorm" else {}),
                        "tune_n": t.get("tune_n", len(P["ytr"])), "fallback": "+".join(fb),
                        "adjusted": P["adjusted"],
                    })
                if not complete:
                    break
            if not complete:
                n_incomplete += 1
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".csv.tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            os.replace(tmp, out)
            n_written += 1
    if fallbacks:
        (cfg.out_dir / "fallbacks.json").write_text(json.dumps(fallbacks, indent=1))
    print(f"[collect] {n_written} CSVs written, {n_incomplete} datasets incomplete", flush=True)
    return n_incomplete


# ============================================================ manifest

def _git():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                             text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except Exception as e:
        return {"error": repr(e)}


def _versions():
    out = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "pandas", "numba", "aeon", "joblib"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def write_manifest(cfg, entry, update=False):
    """Append this invocation (at start) or replace it with its final state (update=True, at the end)."""
    f = cfg.out_dir / "manifest.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(f.read_text()) if f.exists() else {"name": cfg.name, "invocations": []}
    if update and data["invocations"] and data["invocations"][-1].get("started") == entry["started"]:
        data["invocations"][-1] = entry
    else:
        data["invocations"].append(entry)
    tmp = f.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str))
    os.replace(tmp, f)


# ============================================================ CLI

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--n-jobs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1, help="numba threads per worker")
    ap.add_argument("--stage", choices=["all", "tune", "eval", "collect"], default="all")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--datasets", nargs="*", default=None, help="restrict to these datasets (testing)")
    a = ap.parse_args()

    max_cores = int(os.environ.get("KAD_MAX_CORES", "20"))
    if a.n_jobs * a.threads > max_cores:
        raise SystemExit(f"n_jobs x threads = {a.n_jobs * a.threads} exceeds KAD_MAX_CORES = {max_cores}")

    cfg = C.load_config(a.config)
    if a.datasets:
        cfg.datasets = [d for d in a.datasets]
    if not Path(cfg.data_dir).is_dir():
        raise SystemExit(f"data folder {cfg.data_dir} not found (see data/README.md)")
    sh = shapes(cfg)

    if a.plan:
        tt = plan_tune(cfg, sh)
        et = plan_eval(cfg, sh, warn=False)
        print(f"{cfg.name}: {len(cfg.datasets)} datasets, {len(cfg.measures)} measures, "
              f"{len(cfg.contaminations)} contamination config(s), norm={cfg.norm}")
        print(f"  tune tasks to run: {len(tt)}")
        print(f"  eval tasks to run: {len(et)} (only for measures already tuned; more appear after the tune stage)")
        print("  largest datasets first:", ", ".join(by_cost(cfg, sh)[:10]))
        return

    entry = {"started": datetime.now(timezone.utc).isoformat(), "command": " ".join(sys.argv),
             "config_file": a.config, "config_text": Path(a.config).read_text(), "host": socket.gethostname(),
             "user": getpass.getuser(), "nproc": os.cpu_count(), "n_jobs": a.n_jobs, "threads": a.threads,
             "git": _git(), "versions": _versions(), "data_dir": str(cfg.data_dir), "finished": None}
    write_manifest(cfg, entry)                     # at start, so the checks at the end find it
    errors = 0
    try:
        if a.stage in ("all", "tune") and "tune" in cfg.stages:
            errors += execute(cfg, plan_tune(cfg, sh), a.n_jobs, a.threads, "tune")
            reduce_tune(cfg, sh)
        if a.stage in ("all", "eval") and "eval" in cfg.stages:
            errors += execute(cfg, plan_eval(cfg, sh), a.n_jobs, a.threads, "eval")
        if a.stage in ("all", "collect", "eval"):
            collect(cfg, sh)
        if a.stage == "all" and not cfg.pilot_sample:
            from experiments.engine import checks
            checks.run_checks(cfg)
    finally:
        entry["finished"] = datetime.now(timezone.utc).isoformat()
        entry["task_errors"] = errors
        write_manifest(cfg, entry, update=True)


if __name__ == "__main__":
    main()
