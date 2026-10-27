"""Reproduce the paper from the repository root.

    python reproduce.py paper     [--out results/paper]
    python reproduce.py benchmark [--out results/rerun] [--datasets Beef Chinatown ...] [--n-jobs 5]
    python reproduce.py scenarios [--bench-root results] [--out results/rerun] [--datasets Beef Chinatown ...]

paper       Tables and figures of Section 6, the seed-variation table, the normalisation results (raw against z-normalised series)
            and the Supplementary Material, from the shipped results. No UCR data needed, except for the GunPoint example figure
            (skipped when GunPoint has not been downloaded). About 30 s. Default output: results/paper (overwrites the shipped copies).
benchmark   Section 6.4, 1-NN classification under contamination, 50 UCR datasets (or --datasets), z-normalised and raw series.
            Needs the UCR data (python -m data.download_ucr). Writes, in the layout of the shipped results:
            <out>/benchmark/scope50_test_spike_mag6, <out>/benchmark/analysis, <out>/benchmark_L7, <out>/benchmark_raw, <out>/benchmark_raw_L7.
            About 28 CPU-hours (z-normalised), 32 (raw), 0.8 for each of the two L = 7 runs.
scenarios   Sections 6.1-6.3, the three outlier scenarios: 40 distinct same-class pairs (first two scenarios) or 40 triplets (third) per
            dataset from the test split, spikes of 6 sd, magnitudes up to 16 sd, eps in {1, 2, 5, 10, 20}%, seed 0
            (experiments/scenarios/common_ucr.py), draw cap 800 for triplets. The tuned parameters of the measures are read from the benchmark
            results of the same regime in <bench-root> (default: the shipped results). Writes <out>/scenarios_znorm and <out>/scenarios_raw,
            each with the compact per-dataset summaries (compact/) that the paper scripts read. About 4 minutes for the 50 datasets.

Settings fixed here (do not change them to reproduce the shipped results): spikes of 6 sd(series) on a fraction eps in {0, 0.05, 0.1, 0.2} of the
points of every test series (training set clean), 5 contamination replicates per eps, seed 0, tuning by leave-one-out 1-NN accuracy on the clean
training split with the grids of measures/measures.py.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = {**os.environ, "PYTHONPATH": str(ROOT)}

# the 23 measures of the benchmark (no Hampel pre-filters); KAD1 and KAD2 are tuned over the window L only (equal kernel, diamond support)
MEASURES = ("ED Manhattan DTW cDTW-L cDTW-2.5% cDTW-5% cDTW-L7 MSM TWE ERP LCSS EDR KAD1 KAD2 KAD1-2.5% KAD1-5% KAD2-2.5% KAD2-5% "
            "KAD1-L0 KAD2-L0 LAD1 LAD1-2.5% LAD1-5%").split()
FIXED_L7 = ["KAD1-L7", "KAD2-L7"]
SETTINGS = ["--regime", "test", "--contam", "spike", "--mag", "6", "--eps", "0", "0.05", "0.1", "0.2", "--n-seeds", "5", "--seed", "0"]


def run(module, *args):
    cmd = [sys.executable, "-m", module, *map(str, args)]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT, env=ENV)


def datasets(names):
    return names or [l.strip() for l in (ROOT / "data" / "datasets_scope50.txt").read_text().splitlines() if l.strip()]


def paper(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run("paper.section6_tables", "--regime", "znorm", "--out", out)
    run("paper.tables_to_csv", "--src", out / "section6_tables.tex", "--out", out)
    run("paper.section6_figures", "scenarios", "--out", out)
    run("paper.seed_variation", "--out", out / "kad1_seed_variation.csv")
    # normalisation: the tables of the paper recomputed on the raw series, and the comparison of the two regimes
    run("paper.section6_tables", "--regime", "raw", "--out", out / "normalisation" / "raw_tables")
    run("paper.tables_to_csv", "--src", out / "normalisation" / "raw_tables" / "section6_tables_raw.tex",
        "--out", out / "normalisation" / "raw_tables")
    run("paper.compare", "--out", out / "normalisation")
    run("paper.supplement_tables", "--out", out / "supplement")
    from config import DATA_DIR
    if (DATA_DIR / "GunPoint").is_dir():
        run("paper.section6_figures", "probes", "--out", out)
    else:
        print(f"GunPoint not found in {DATA_DIR}: skipping the example figure (python -m data.download_ucr --names GunPoint)")


def benchmark(a):
    out, ds = Path(a.out), datasets(a.datasets)
    b = ["--datasets", *ds, *SETTINGS, "--n-jobs", a.n_jobs]
    run("experiments.benchmark.benchmark", *b, "--measures", *MEASURES, "--out", out / "benchmark" / "scope50_test_spike_mag6")
    run("experiments.benchmark.analyse", "--results-dir", out / "benchmark" / "scope50_test_spike_mag6", "--out-dir", out / "benchmark" / "analysis")
    # KAD1 and KAD2 with the fixed window L = 7 (nothing to tune), same data, seeds and contamination
    run("experiments.benchmark.benchmark", *b, "--measures", *FIXED_L7, "--out", out / "benchmark_L7")
    # raw (not normalised) series: the parameters of MSM, TWE, ERP, LCSS and EDR are scaled by the training sd (see README)
    run("experiments.benchmark.benchmark", "--norm", "raw", *b, "--measures", *MEASURES, "--out", out / "benchmark_raw")
    run("experiments.benchmark.benchmark", "--norm", "raw", *b, "--measures", *FIXED_L7, "--out", out / "benchmark_raw_L7")


def scenarios(a):
    root, out = Path(a.bench_root), Path(a.out)
    for norm, scope, jobs in (("znorm", root / "benchmark" / "scope50_test_spike_mag6", 2), ("raw", root / "benchmark_raw", 5)):
        if a.datasets:   # run_all reads every dataset of the scope folder: give it a folder with the wanted datasets only
            sub = out / f"_scope_{norm}"
            shutil.rmtree(sub, ignore_errors=True)
            sub.mkdir(parents=True)
            for d in a.datasets:
                shutil.copy(scope / f"{d}.csv", sub)
            scope = sub
        run("experiments.scenarios.run_all", "--scope", scope, "--sample", "test", "--norm", norm, "--n-jobs", jobs,
            "--out", out / f"scenarios_{norm}")
        # compact per-dataset summaries used by the paper scripts (the per-pair files are not needed afterwards)
        run("paper.export_compact", "--scen-dir", out / f"scenarios_{norm}", "--out", out / f"scenarios_{norm}" / "compact", "--norm", norm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("paper"); p.add_argument("--out", default="results/paper"); p.set_defaults(f=paper)
    p = sub.add_parser("benchmark"); p.add_argument("--out", default="results/rerun"); p.add_argument("--datasets", nargs="*")
    p.add_argument("--n-jobs", type=int, default=5); p.set_defaults(f=benchmark)
    p = sub.add_parser("scenarios"); p.add_argument("--bench-root", default="results"); p.add_argument("--out", default="results/rerun")
    p.add_argument("--datasets", nargs="*"); p.set_defaults(f=scenarios)
    a = ap.parse_args()
    a.f(a)
