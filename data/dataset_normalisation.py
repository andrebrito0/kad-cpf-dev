"""Classify the 50 scope50 datasets as already z-normalised or not.

A dataset is "already normalised" if every series (train and test, NaN series dropped)
has |mean| < 0.01 and |sd - 1| < 0.01, with the sample sd (ddof = 1): the archive's own
normalisation uses n - 1, so the population sd of a normalised length-24 series is 0.979, not 1. Writes data/dataset_normalisation.csv. Run: python -m data.dataset_normalisation
"""
import numpy as np
import pandas as pd

from config import ROOT
from experiments.benchmark import benchmark as bm

names = [l.strip() for l in (ROOT / "data" / "datasets_scope50.txt").read_text().splitlines() if l.strip()]

rows = []
for n in names:
    Xtr, ytr, Xte, yte = bm.load_dataset(n, bm.DATA_DIR_DEFAULT)
    for split, X in (("all", np.vstack([Xtr, Xte])), ("test", Xte)):
        mu, sd = X.mean(1), X.std(1, ddof=1)      # sample sd: the UCR archive normalises with n-1
        ok = (np.abs(mu) < 0.01) & (np.abs(sd - 1) < 0.01)
        if split == "all":
            rows.append(dict(dataset=n, n_series=len(X), length=X.shape[1], share_normalised=ok.mean(),
                             already_normalised=bool(ok.all()),
                             mean_median=np.median(mu), mean_min=mu.min(), mean_max=mu.max(),
                             sd_median=np.median(sd), sd_min=sd.min(), sd_max=sd.max()))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "dataset_normalisation.csv", index=False)
print(df.round(3).to_string(index=False))
print("already normalised:", int(df.already_normalised.sum()), "of", len(df))
