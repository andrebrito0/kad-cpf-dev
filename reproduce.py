"""Reproduce the revised paper from the repository root (see README, section 4).

    python reproduce.py paper  [--skip-probes]   # every table, figure and quoted number, from runs/ (or KAD_RUNS=<deposit>)
    python reproduce.py check                    # gates 1 and 3: unit tests, and the outputs against the deposit (KAD_DEPOSIT)

The experiments themselves (tiers A-D) are run with the engine on a server: docs/RUNNING.md.
The first submission's reproduce.py (50 datasets) is at the tag v1.0.0-paper.
"""
from __future__ import annotations

import os
import subprocess
import sys

from config import ROOT


def run(args):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])))
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env).returncode


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in {"paper", "check"}:
        sys.exit(__doc__)
    if sys.argv[1] == "paper":
        sys.exit(run(["-m", "paper.make_all", *sys.argv[2:]]))
    code = run(["-m", "pytest", "-m", "not data"])
    if os.environ.get("KAD_DEPOSIT"):
        code = code or run(["-m", "pytest", "-m", "deposit"])
    else:
        print("KAD_DEPOSIT not set: gate 3 (outputs against the deposit) skipped")
    sys.exit(code)


if __name__ == "__main__":
    main()
