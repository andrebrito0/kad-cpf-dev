"""Gate 3: the paper outputs rebuild exactly from the results deposit.

    KAD_DEPOSIT=<unpacked deposit> pytest -m deposit tests/test_deposit.py

Rebuilds every table and number from the deposit (paper/make_all.py, without the GunPoint figure, which needs the UCR data)
into a temporary folder and compares each text output (.tex, .md, .csv) with the copy in <deposit>/paper_reference.
Figures (PDF) are not compared byte for byte: their metadata changes between builds; they are built from the same values.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from config import ROOT

DEPOSIT = os.environ.get("KAD_DEPOSIT")
pytestmark = [pytest.mark.deposit,
              pytest.mark.skipif(not DEPOSIT, reason="set KAD_DEPOSIT to the unpacked results deposit")]


def test_paper_outputs_match_deposit(tmp_path):
    dep = Path(DEPOSIT).expanduser().resolve()
    ref = dep / "paper_reference"
    assert ref.is_dir(), f"{ref} missing"
    env = dict(os.environ, KAD_RUNS=str(dep), KAD_PAPER_OUT=str(tmp_path), PYTHONPATH=str(ROOT))
    subprocess.run([sys.executable, "-m", "paper.make_all", "--skip-probes"], cwd=ROOT, env=env, check=True)
    texts = [p for p in ref.rglob("*") if p.suffix in {".tex", ".md", ".csv"}]
    assert texts, "no text outputs in paper_reference"
    differ = [p.relative_to(ref).as_posix() for p in texts
              if not (tmp_path / p.relative_to(ref)).exists()
              or (tmp_path / p.relative_to(ref)).read_text() != p.read_text()]
    assert not differ, f"outputs differ from the deposit: {differ}"
