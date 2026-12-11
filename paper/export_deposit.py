"""Pack the tier outputs that the paper scripts need into a results deposit (e.g. Zenodo).

    python -m paper.export_deposit --out ../kad-cpf-results     # then zip the folder and upload it

The deposit has the layout of runs/, restricted to what paper/ reads, so that
    KAD_RUNS=<unpacked deposit> python -m paper.make_all --skip-probes
rebuilds every table and number without running the experiments:
  A_main_znorm/test_spike_mag6/<dataset>.csv        tier A: per-dataset 1-NN results (all seeds, tuned parameters)
  B_variants_znorm/<variant>/<dataset>.csv          tier B: the three contamination variants
  C_raw/test_spike_mag6_raw/<dataset>.csv           tier C: raw series
  D_scenarios_{znorm,raw}/compact/*.csv, agg/*.csv    tier D: per-dataset summaries of the scenarios (paper/export_compact.py)
  <tier>/manifest.json, <tier>/checks.txt            provenance and the integrity checks of each run
  paper_reference/                                   the paper outputs built from these files (compared by tests/test_deposit.py)
  SHA256SUMS                                         checksums of every file
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

from paper import paths as P
from paper import section6_stats as S

ONENN = {"A_main_znorm": ["test_spike_mag6"], "C_raw": ["test_spike_mag6_raw"],
         "B_variants_znorm": ["both_spike_mag6", "test_burst_mag6", "test_spike_mag3"]}
SCEN = {"D_scenarios_znorm": "znorm", "D_scenarios_raw": "raw"}
PROVENANCE = ["manifest.json", "checks.txt"]


def copy_tier(src: Path, dst: Path, subdirs):
    for sub in subdirs:
        (dst / sub).mkdir(parents=True, exist_ok=True)
        files = sorted((src / sub).glob("*.csv"))
        if not files:
            raise SystemExit(f"no result CSVs in {src / sub}")
        for f in files:
            shutil.copy2(f, dst / sub / f.name)
        print(f"{src.name}/{sub}: {len(files)} files")
    for f in PROVENANCE:
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="deposit folder (created; must not exist)")
    a = ap.parse_args()
    out = Path(a.out).expanduser().resolve()
    if out.exists():
        raise SystemExit(f"{out} exists: choose a new folder")
    for tier, subs in ONENN.items():
        copy_tier(P.RUNS / tier, out / tier, subs)
    for tier, norm in SCEN.items():
        src, dst = P.RUNS / tier, out / tier
        S.Scenarios(src, "test", norm).save_compact(dst / "compact")
        (dst / "agg").mkdir(parents=True, exist_ok=True)
        for f in sorted((src / "agg").glob("*.csv")):            # meta.csv, u1_obs_vs_pred.csv and the other small summaries
            shutil.copy2(f, dst / "agg" / f.name)
        for f in PROVENANCE:
            if (src / f).exists():
                shutil.copy2(src / f, dst / f)
        print(f"{tier}: compact summaries")
    if P.OUT.exists():
        shutil.copytree(P.OUT, out / "paper_reference")
        print("paper_reference: copied from", P.OUT)
    else:
        print("!! no paper outputs at", P.OUT, "- run python -m paper.make_all first")
    lines = []
    for f in sorted(p for p in out.rglob("*") if p.is_file()):
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(out).as_posix()}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} files -> {out}")


if __name__ == "__main__":
    main()
