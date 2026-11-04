"""Turn the timing pilot (S2) into projections and the pre-registered budget decisions (SAP amendment 01, section 8).

    python -m experiments.engine.project --pilot configs/S2_pilot.yaml --config configs/A_main_znorm.yaml
    python -m experiments.engine.project --pilot configs/S2_pilot.yaml --config configs/A_main_znorm.yaml \
        --apply-fallbacks runs/A_fallbacks.json --cap-days 14
    python -m experiments.engine.project --pilot configs/S2_pilot.yaml --config configs/B_variants_znorm.yaml \
        --b-scope runs/B_scope.json --cap-days 7

Rates: for every measure and stage, CPU seconds per work unit (pairs x pair_weight) measured on the pilot's tasks.
Projection: work units of every task the config needs (tuning skipped for measures already tuned under the same
normalisation), times the rates; wall time with --n-jobs workers at 85 % efficiency.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from config import ROOT
from experiments.engine import core as C
from experiments.engine import run as R

EFFICIENCY = 0.85


def rates(pilot):
    acc = defaultdict(lambda: [0.0, 0.0])
    for stage, folder in (("tune", pilot.tuning_dir / "_work"), ("eval", pilot.out_dir / "_work")):
        if not folder.exists():
            continue
        for f in folder.rglob("*.npz"):
            if ".tmp" in f.name:                       # partial file of a killed task
                continue
            measure = f.parent.name
            z = np.load(f)
            acc[(stage, measure)][0] += float(z["secs"])
            acc[(stage, measure)][1] += float(z["units"])
    return {k: s / u for k, (s, u) in acc.items() if u > 0}


def units(cfg, sh, include_tuning=True):
    """{dataset: {(stage, measure): work units}} for the whole config (done or not)."""
    out = {}
    for ds in cfg.datasets:
        s = sh[ds]
        n_tune = min(s["n_train"], cfg.subsample_n) if ds in cfg.subsample_tuning else s["n_train"]
        d = {}
        for m in cfg.measures:
            w = C.pair_weight(m, s["length"])
            if include_tuning and not C.tune_json(cfg, ds, m).exists():
                G = len(C.tuning_grid(m, cfg, ds))
                if G > 1:
                    d[("tune", m)] = G * n_tune * (n_tune - 1) / 2 * w
            d[("eval", m)] = (len(cfg.contaminations) * len(C.eps_reps(cfg, ds)) *
                              s["n_test"] * s["n_train"] * w)
        out[ds] = d
    return out


def cpu_hours(u, r):
    missing = {k for d in u.values() for k in d if k not in r and (("eval", k[1]) not in r)}
    if missing:
        raise SystemExit(f"no pilot timing for {sorted(missing)}: add these measures to the pilot")
    per = {ds: sum(v * r.get(k, r.get(("eval", k[1]))) for k, v in d.items()) / 3600 for ds, d in u.items()}
    return per


def days(cpu_h, n_jobs):
    return cpu_h / (n_jobs * EFFICIENCY) / 24


def report(name, per, n_jobs):
    tot = sum(per.values())
    print(f"\n{name}: {tot:,.0f} CPU-h -> {days(tot, n_jobs):.1f} days on {n_jobs} workers ({EFFICIENCY:.0%} efficiency)")
    print(f"  {'dataset':34s} {'CPU-h':>9s} {'share':>7s}")
    for ds, v in sorted(per.items(), key=lambda kv: -kv[1])[:15]:
        print(f"  {ds:34s} {v:9.1f} {v / tot:7.1%}")
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-jobs", type=int, default=20)
    ap.add_argument("--cap-days", type=float, default=14.0)
    ap.add_argument("--large-share", type=float, default=0.02)
    ap.add_argument("--apply-fallbacks", default=None, help="write the tier-A fallback lists (SAP 8) to this JSON")
    ap.add_argument("--b-scope", default=None, help="write the tier-B exclusion list (SAP 8) to this JSON")
    a = ap.parse_args()

    r = rates(C.load_config(a.pilot))
    print("pilot rates (CPU microseconds per 1e6 work units):")
    for (stage, m), v in sorted(r.items()):
        print(f"  {stage:5s} {m:10s} {v * 1e12:10.3f}")

    cfg = C.load_config(a.config, require_exclude_file=not a.b_scope)
    sh = R.shapes(cfg)
    per = cpu_hours(units(cfg, sh), r)
    tot = report(cfg.name, per, a.n_jobs)

    if a.apply_fallbacks:
        large = [ds for ds, v in sorted(per.items(), key=lambda kv: -kv[1]) if v / tot >= a.large_share]
        print(f"\nlarge datasets (share >= {a.large_share:.0%}): {large}")
        for step in ("n_seeds_3", "subsample_tuning"):
            for ds in large:
                if days(sum(per.values()), a.n_jobs) <= a.cap_days:
                    break
                if step == "subsample_tuning" and sh[ds]["n_train"] <= cfg.subsample_n:
                    continue
                getattr(cfg, step).append(ds)
                per = cpu_hours(units(cfg, sh), r)
                print(f"  {step:17s} {ds:30s} -> {days(sum(per.values()), a.n_jobs):.1f} days")
        out = {"n_seeds_3": cfg.n_seeds_3, "subsample_tuning": cfg.subsample_tuning,
               "projected_days": round(days(sum(per.values()), a.n_jobs), 2), "cap_days": a.cap_days}
        Path(ROOT / a.apply_fallbacks).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.apply_fallbacks).write_text(json.dumps(out, indent=1))
        print(f"written {a.apply_fallbacks}: {out}")
        if out["projected_days"] > a.cap_days:
            print("WARNING: still above the cap after all fallbacks; this is a deviation to log (SAP 9).")

    if a.b_scope:
        exclude = []
        for ds, v in sorted(per.items(), key=lambda kv: -kv[1]):
            if days(sum(per[d] for d in per if d not in exclude), a.n_jobs) <= a.cap_days:
                break
            exclude.append(ds)
        kept = days(sum(per[d] for d in per if d not in exclude), a.n_jobs)
        out = {"exclude": exclude, "n_kept": len(per) - len(exclude), "projected_days": round(kept, 2),
               "cap_days": a.cap_days}
        Path(ROOT / a.b_scope).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.b_scope).write_text(json.dumps(out, indent=1))
        print(f"\nwritten {a.b_scope}: exclude {len(exclude)} datasets, {out['n_kept']} kept, "
              f"{kept:.1f} days projected")


if __name__ == "__main__":
    main()
