"""Gate 2c: a run that is killed and relaunched gives exactly the results of an uninterrupted run.

    python -m experiments.engine.resume_test --n-jobs 18          # or: scripts/launch.sh s1-resume 18

Uses S0's settings in runs/S1/resume/ (needs the finished S0 run as the reference). Starts the engine, hard-kills its whole
process group (SIGKILL, like a crash or a kill by the system) once a share of the tune tasks is done, relaunches, kills
again during the eval stage, relaunches to the end, then compares every row with runs/S0/S0_gate. Report:
runs/S1/resume.txt. Exit code 1 on any difference.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time

import yaml

from config import ROOT
from experiments.engine import core as C
from experiments.engine.compare import compare_dirs

S0 = ROOT / "configs" / "S0_gate.yaml"
WORK = ROOT / "runs" / "S1" / "resume"


def count(folder):
    return sum(1 for p in folder.rglob("*.npz") if ".tmp" not in p.name) if folder.exists() else 0


def run_until(cmd, folder, target, timeout):
    """Start cmd in its own process group; SIGKILL the group once `folder` holds `target` result files (or at exit)."""
    p = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True)
    t0 = time.time()
    while p.poll() is None:
        if target is not None and count(folder) >= target:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            print(f"  killed after {count(folder)} files ({time.time() - t0:.0f} s)", flush=True)
            return "killed"
        if time.time() - t0 > timeout:
            os.killpg(p.pid, signal.SIGKILL)
            raise SystemExit("timeout")
        time.sleep(0.5)
    return f"exit {p.returncode}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=18)
    ap.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args()

    ref_cfg = C.load_config(S0)
    tag = C.contam_tag(ref_cfg.contaminations[0], ref_cfg.norm)
    ref_dir = ref_cfg.out_dir / tag
    if not all((ref_dir / f"{d}.csv").exists() for d in ref_cfg.datasets):
        raise SystemExit(f"run configs/S0_gate.yaml first (reference {ref_dir} incomplete)")
    if WORK.exists() and any(WORK.iterdir()):
        raise SystemExit(f"{WORK} is not empty; move it away for a fresh test")

    raw = yaml.safe_load(S0.read_text())
    raw["name"], raw["runs_dir"] = "S0_resume", str(WORK.relative_to(ROOT))
    WORK.mkdir(parents=True, exist_ok=True)
    cfg_path = WORK / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    cfg = C.load_config(cfg_path)
    cmd = [sys.executable, "-m", "experiments.engine.run", str(cfg_path), "--n-jobs", str(a.n_jobs)]

    from experiments.engine import run as R
    sh = R.shapes(cfg)
    n_tune = len(R.plan_tune(cfg, sh))
    print(f"tune tasks planned: {n_tune}", flush=True)
    steps = [("kill during tune", cfg.tuning_dir / "_work", max(1, int(0.4 * n_tune))),
             ("kill during eval", cfg.out_dir / "_work", 2000),
             ("finish", None, None)]
    log = []
    for label, folder, target in steps:
        print(f"[{label}]", flush=True)
        log.append(f"{label}: {run_until(cmd, folder, target, a.timeout)}")

    n, diffs = compare_dirs(ref_dir, cfg.out_dir / tag, cfg.datasets)
    lines = log + [f"\n{n} rows compared with runs/S0/S0_gate, {len(diffs)} differences"] + diffs[:100]
    if not any("killed" in l for l in log[:2]):
        lines.append("WARNING: the run finished before a kill happened; the test did not exercise resuming")
    txt = "\n".join(lines)
    print(txt)
    (ROOT / "runs" / "S1" / "resume.txt").write_text(txt + "\n")
    sys.exit(1 if diffs or n == 0 or "WARNING" in txt else 0)


if __name__ == "__main__":
    main()
