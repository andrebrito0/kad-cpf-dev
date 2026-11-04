"""Gate 3: integrity of a finished tier (SAP amendment 01, section 7).

    python -m experiments.engine.checks configs/A_main_znorm.yaml

Per contamination configuration: every dataset has a CSV; every CSV has every measure with every (eps, replicate) row;
no missing accuracies; no task errors; L = 0 sanity (a measure tuned to L = 0 has its lock-step equivalent's accuracy,
mismatches listed as warnings since a 1-NN tie can differ in the last floating-point bit); manifest present.
Writes runs/<name>/checks.txt. Exit code 1 if a hard check fails.
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from experiments.engine import core as C


def run_checks(cfg):
    lines, hard = [], []
    err_dir = cfg.out_dir / "_errors"
    n_err = len(list(err_dir.glob("*.log"))) if err_dir.exists() else 0
    lines.append(f"task error logs: {n_err}")
    if n_err:
        hard.append(f"{n_err} task error logs in {err_dir}")
    if not (cfg.out_dir / "manifest.json").exists():
        hard.append("manifest.json missing")
    for c in cfg.contaminations:
        tag = C.contam_tag(c, cfg.norm)
        missing, bad, l0 = [], [], []
        frames = []
        for ds in cfg.datasets:
            f = C.result_csv(cfg, tag, ds)
            if not f.exists():
                missing.append(ds)
                continue
            df = pd.read_csv(f)
            frames.append(df)
            want = len(C.eps_reps(cfg, ds))
            for m in cfg.measures:
                k = int((df.measure == m).sum())
                if k != want:
                    bad.append(f"{ds}/{m}: {k} rows, expected {want}")
            if df.test_acc.isna().any():
                bad.append(f"{ds}: missing test_acc")
            for m, eq in C.L0_EQUIVALENT.items():
                if m not in set(df.measure) or eq not in set(df.measure):
                    continue
                dm = df[df.measure == m]
                if json.loads(dm.params.iloc[0]).get("L", None) != 0:
                    continue
                a = dm.set_index(["eps", "seed_rep"]).test_acc
                b = df[df.measure == eq].set_index(["eps", "seed_rep"]).test_acc
                diff = (a - b.reindex(a.index)).abs()
                if (diff > 1e-12).any():
                    l0.append(f"{ds}: {m} (L=0) vs {eq}, max |diff| {diff.max():.4f}")
        lines.append(f"\n[{tag}] {len(cfg.datasets) - len(missing)}/{len(cfg.datasets)} datasets with results")
        if missing:
            hard.append(f"{tag}: {len(missing)} datasets without results: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
        if bad:
            hard.append(f"{tag}: {len(bad)} incomplete measure blocks, e.g. {bad[:5]}")
        lines.append(f"  L=0 sanity warnings: {len(l0)}")
        lines += [f"    {x}" for x in l0[:50]]
        if frames:
            allr = pd.concat(frames)
            fb = allr.loc[allr.fallback.fillna("") != "", "dataset"].unique() if "fallback" in allr else []
            lines.append(f"  datasets under a fallback: {len(fb)} {list(fb)}")
            lines.append(f"  adjusted datasets: {int(allr.groupby('dataset').adjusted.first().sum())}"
                         if "adjusted" in allr else "")
    lines.append("\nHARD FAILURES:" if hard else "\nall hard checks passed")
    lines += [f"  - {h}" for h in hard]
    txt = "\n".join(lines)
    print(txt, flush=True)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "checks.txt").write_text(txt + "\n")
    return not hard


def main():
    cfg = C.load_config(sys.argv[1])
    sys.exit(0 if run_checks(cfg) else 1)


if __name__ == "__main__":
    main()
