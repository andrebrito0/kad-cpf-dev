"""Gate 2b: the engine against the original experiments/benchmark/benchmark.py (the reference implementation).

    python -m experiments.engine.differential --n-jobs 18          # or: scripts/launch.sh s1-diff 18

Runs configs/S1_diff_znorm.yaml and configs/S1_diff_raw.yaml with the engine (tiny blocks), then benchmark.py with the same
settings for each contamination configuration and normalisation, and compares every row (parameters, LOOCV accuracy, ties,
test accuracy). Covers what gate 2 does not: raw normalisation, regime both, burst, magnitude 3 and adjusted datasets.
Report: runs/S1/differential.txt. Exit code 1 on any difference.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from config import DATA_DIR, ROOT
from experiments.engine import core as C
from experiments.engine.compare import compare_dirs

CONFIGS = ["configs/S1_diff_znorm.yaml", "configs/S1_diff_raw.yaml"]


def sh(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=18)
    ap.add_argument("--skip-runs", action="store_true", help="only compare existing outputs")
    a = ap.parse_args()

    lines, n_total, all_diffs = [], 0, []
    for cfg_path in CONFIGS:
        cfg = C.load_config(ROOT / cfg_path)
        if not a.skip_runs:
            sh([sys.executable, "-m", "experiments.engine.run", cfg_path, "--n-jobs", str(a.n_jobs)])
        for c in cfg.contaminations:
            tag = C.contam_tag(c, cfg.norm)
            ref = cfg.runs_dir / "reference" / tag
            if not a.skip_runs:
                sh([sys.executable, "-m", "experiments.benchmark.benchmark",
                    "--datasets", *cfg.datasets, "--measures", *cfg.measures,
                    "--eps", *[str(e) for e in cfg.eps], "--mag", f"{c['mag']:g}", "--regime", c["regime"],
                    "--contam", c["contam"], "--burst-len", str(cfg.burst_len), "--n-seeds", str(cfg.n_seeds),
                    "--norm", cfg.norm, "--seed", str(cfg.seed), "--data-dir", str(cfg.data_dir or DATA_DIR),
                    "--max-length", "0", "--n-jobs", str(min(a.n_jobs, len(cfg.datasets))), "--out", str(ref)])
            n, diffs = compare_dirs(ref, C.result_csv(cfg, tag, "x").parent, cfg.datasets)
            n_total += n
            all_diffs += [f"[{tag}] {d}" for d in diffs]
            lines.append(f"{tag:24s} {n:5d} rows compared, {len(diffs)} differences")
    lines.append(f"\ntotal: {n_total} rows, {len(all_diffs)} differences")
    lines += all_diffs[:200]
    txt = "\n".join(lines)
    print(txt)
    out = ROOT / "runs" / "S1" / "differential.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt + "\n")
    sys.exit(1 if all_diffs or n_total == 0 else 0)


if __name__ == "__main__":
    main()
