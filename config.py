"""Paths shared by all scripts. Everything is relative to the repository root.

KAD_DATA_DIR     folder with the UCR 2018 archive, one sub-folder per dataset (default: data/UCRArchive_2018)
KAD_RESULTS_DIR  folder with the shipped results and where new runs write by default (default: results)

Scripts are run from the repository root as modules, e.g. ``python -m experiments.benchmark.benchmark``
(``reproduce.py`` runs them all from the repository root).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("KAD_DATA_DIR", ROOT / "data" / "UCRArchive_2018"))
RESULTS_DIR = Path(os.environ.get("KAD_RESULTS_DIR", ROOT / "results"))
