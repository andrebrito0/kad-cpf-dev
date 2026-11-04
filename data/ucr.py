"""Loader for the official UCR 2018 archive (UCRArchive_2018.zip, .tsv files).

Layout expected under the data folder (config.DATA_DIR, default data/UCRArchive_2018):

    <root>/<name>/<name>_TRAIN.tsv, <name>_TEST.tsv
    <root>/Missing_value_and_variable_length_datasets_adjusted/<name>/<name>_TRAIN.tsv, ...

Each row is one series: the class label in the first column, then the values. For datasets
with variable-length series or missing values, the archive's adjusted version is used whenever
it exists (SAP amendment 01, section 2).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ADJUSTED = "Missing_value_and_variable_length_datasets_adjusted"

def adjusted_dir(root):
    """The folder of the adjusted datasets: inside the archive folder (as in the zip) or next to it."""
    root = Path(root)
    for cand in (root / ADJUSTED, root.parent / ADJUSTED):
        if cand.is_dir():
            return cand
    return None


def dataset_dir(name, root):
    """Folder of a dataset: the adjusted version if the archive has one, else the standard one.
    Returns (path, adjusted) or (None, False) when the dataset is not in the official layout."""
    root = Path(root)
    adj = adjusted_dir(root)
    if adj is not None and (adj / name / f"{name}_TRAIN.tsv").exists():
        return adj / name, True
    if (root / name / f"{name}_TRAIN.tsv").exists():
        return root / name, False
    return None, False


def is_official_layout(name, root):
    return dataset_dir(name, root)[0] is not None


def _read_tsv(path):
    df = pd.read_csv(path, sep="\t", header=None, dtype=np.float64)
    y = df.iloc[:, 0].to_numpy()
    X = np.ascontiguousarray(df.iloc[:, 1:].to_numpy(dtype=np.float64))
    # labels are numeric in the archive; keep integers as ints for readable output
    if np.all(np.isfinite(y)) and np.all(y == np.round(y)):
        y = y.astype(np.int64)
    return X, y


def load_official(name, root):
    """(X_train, y_train, X_test, y_test, info) as 2D float64 arrays, or None if the dataset is missing.
    info = {"adjusted": bool, "path": str}."""
    d, adjusted = dataset_dir(name, root)
    if d is None:
        return None
    Xtr, ytr = _read_tsv(d / f"{name}_TRAIN.tsv")
    Xte, yte = _read_tsv(d / f"{name}_TEST.tsv")
    if Xtr.shape[1] != Xte.shape[1]:
        raise ValueError(f"{name}: train length {Xtr.shape[1]} != test length {Xte.shape[1]}")
    return Xtr, ytr, Xte, yte, {"adjusted": adjusted, "path": str(d)}


def list_datasets(root):
    """Names of every dataset in the official layout (standard folders plus adjusted ones), sorted."""
    root = Path(root)
    names = {p.name for p in root.iterdir() if p.is_dir() and (p / f"{p.name}_TRAIN.tsv").exists()}
    adj = adjusted_dir(root)
    if adj is not None:
        names |= {p.name for p in adj.iterdir() if p.is_dir() and (p / f"{p.name}_TRAIN.tsv").exists()}
    return sorted(names)
