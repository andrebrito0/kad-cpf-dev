"""Download the datasets used in the paper from the UCR archive (timeseriesclassification.com).

    python -m data.download_ucr                    # the 50 datasets of data/datasets_scope50.txt
    python -m data.download_ucr --names GunPoint Coffee

Files are written to data/UCRArchive_2018/<name>/ (or $KAD_DATA_DIR), the layout that
experiments/benchmark/benchmark.py reads. The download is done by aeon's ``load_classification``,
which fetches ``<name>.zip`` of the archive and extracts it there.
"""
import argparse

from aeon.datasets import load_classification

from config import DATA_DIR, ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*", default=None, help="dataset names (default: the 50 of the paper)")
    a = ap.parse_args()
    names = a.names or [l.strip() for l in (ROOT / "data" / "datasets_scope50.txt").read_text().splitlines() if l.strip()]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for n in names:
        for split in ("train", "test"):
            X, y = load_classification(n, split=split, extract_path=str(DATA_DIR))
        print(f"{n}: {len(y)} test series -> {DATA_DIR / n}", flush=True)


if __name__ == "__main__":
    main()
