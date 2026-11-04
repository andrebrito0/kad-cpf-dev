"""Gate 2 (data part): the official UCR 2018 archive is in place and the adjusted datasets are clean.
Run on turing after unzipping the archive and `python -m data.prepare_ucr`:  pytest -m data"""
import json

import numpy as np
import pytest

from config import DATA_DIR, ROOT
from data.ucr import list_datasets, load_official

pytestmark = pytest.mark.data
if not (DATA_DIR / "Coffee" / "Coffee_TRAIN.tsv").exists():
    pytest.skip("official UCR archive not found in data/UCRArchive_2018", allow_module_level=True)


def test_128_datasets():
    assert len(list_datasets(DATA_DIR)) == 128


def test_lists_written():
    names = (ROOT / "data" / "datasets_ucr128.txt").read_text().split()
    assert names == list_datasets(DATA_DIR)
    shapes = json.loads((ROOT / "data" / "shapes_ucr128.json").read_text())
    assert set(shapes) == set(names)


def test_adjusted_versions_clean():
    shapes = json.loads((ROOT / "data" / "shapes_ucr128.json").read_text())
    adjusted = [n for n, s in shapes.items() if s["adjusted"]]
    assert len(adjusted) >= 10
    for n in adjusted:
        Xtr, ytr, Xte, yte, info = load_official(n, DATA_DIR)
        assert info["adjusted"]
        assert not np.isnan(Xtr).any() and not np.isnan(Xte).any(), n
        assert Xtr.shape[1] == Xte.shape[1]


def test_nothing_dropped():
    shapes = json.loads((ROOT / "data" / "shapes_ucr128.json").read_text())
    assert all(s["n_series_with_nan"] == 0 for s in shapes.values())
