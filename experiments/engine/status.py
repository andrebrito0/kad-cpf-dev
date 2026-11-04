"""Progress of a tier: tasks done and remaining, throughput over the last hour, ETA, errors.

    python -m experiments.engine.status configs/A_main_znorm.yaml
"""
from __future__ import annotations

import sys
import time

from experiments.engine import core as C
from experiments.engine import run as R


def _recent(folder, since):
    n = 0
    if folder.exists():
        for p in folder.rglob("*.npz"):
            if ".tmp" in p.name:
                continue
            try:
                if p.stat().st_mtime >= since:
                    n += 1
            except FileNotFoundError:
                pass
    return n


def main():
    cfg = C.load_config(sys.argv[1])
    sh = R.shapes(cfg)
    t_left = len(R.plan_tune(cfg, sh))
    e_left = len(R.plan_eval(cfg, sh, warn=False))
    tuned = sum(C.tune_json(cfg, d, m).exists() for d in cfg.datasets for m in cfg.measures)
    csvs = sum(C.result_csv(cfg, C.contam_tag(c, cfg.norm), d).exists()
               for c in cfg.contaminations for d in cfg.datasets)
    since = time.time() - 3600
    rate = _recent(cfg.tuning_dir / "_work", since) + _recent(cfg.out_dir / "_work", since)
    err_dir = cfg.out_dir / "_errors"
    n_err = len(list(err_dir.glob("*.log"))) if err_dir.exists() else 0
    n_ds = len(cfg.datasets) * len(cfg.contaminations)
    print(f"{cfg.name}")
    print(f"  tuning results : {tuned}/{len(cfg.datasets) * len(cfg.measures)}")
    print(f"  tune tasks left: {t_left}")
    print(f"  eval tasks left: {e_left} (counts only measures already tuned)")
    print(f"  result CSVs    : {csvs}/{n_ds}")
    print(f"  task errors    : {n_err}")
    print(f"  tasks finished in the last hour: {rate}")
    if rate:
        print(f"  ETA of the planned tasks at that pace: {(t_left + e_left) / rate:.1f} h")


if __name__ == "__main__":
    main()
