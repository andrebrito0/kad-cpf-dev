"""Build every table, figure and quoted number of Section 6 and the supplement, in the right order.

    python -m paper.make_all                 # from the tier outputs in runs/ (or KAD_RUNS, e.g. the unpacked deposit)
    python -m paper.make_all --skip-probes   # without the GunPoint example figure (needs the UCR data, data/README.md)

Steps (each one a module of paper/, run as python -m paper.<module>):
  1. section6_tables     main tables and section6_numbers.md (tiers A and D, z-norm)
  2. section6_figures    fig:scenarios (tier D, z-norm)
  3. section6_figures    fig:probes_example (GunPoint, needs the UCR data)
  4. seed_variation      seed-to-seed variation of the KAD1 drop (tier A)
  5. compare             raw against z-normalised (tiers A, C and D); input of step 6
  6. supplement_tables   supplement tables and figure (tiers A, C and D)
  7. tier_b_tables       supplement tables of the contamination variants (tier B)
Outputs go to paper.paths.OUT (runs/paper by default). Stops at the first failing step.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from config import ROOT

STEPS = [
    ("section6_tables", []),
    ("section6_figures", ["scenarios"]),
    ("section6_figures", ["probes"]),
    ("seed_variation", []),
    ("compare", []),
    ("supplement_tables", []),
    ("tier_b_tables", []),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-probes", action="store_true", help="skip the GunPoint example figure (needs the UCR data)")
    a = ap.parse_args()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])))
    for mod, args in STEPS:
        if a.skip_probes and args == ["probes"]:
            print("== skipped section6_figures probes")
            continue
        print(f"== paper.{mod} {' '.join(args)}", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", f"paper.{mod}", *args], cwd=ROOT, env=env)
        if r.returncode:
            sys.exit(f"paper.{mod} failed (exit {r.returncode})")
        print(f"   done in {time.time() - t0:.0f} s")
    print("all paper outputs built")


if __name__ == "__main__":
    main()
