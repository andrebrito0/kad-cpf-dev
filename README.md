# Kernel Attraction Distance - An instantiation of the Convolutional Proximity Framework (CPF)

Code, results and paper outputs for **"A Convolutional Framework for Outlier-Resistant Time Series Distance Measures"**
(M. Brito, Kirk, Patrício, Bispo), and the Kernel Attraction Distance (KAD) as a usable distance.

## 1. What this is

The **Convolutional Proximity Framework (CPF)** builds time series dissimilarities by sliding a lag-dependent kernel along the main
diagonal of the cross-comparison matrix of two series, so that each time index is scored by the agreement of its temporal
neighbourhood rather than by a single pointwise comparison or a single optimal alignment. The misalignment mapping, the kernel,
the aggregation and the dampening function are design choices; boundaries and missing observations are handled by the same
admissibility rule, without padding or imputation.

**KAD** is the instance of CPF whose local score dampens the pointwise term by the harmonic mean with its neighbourhood average.
With window `L = 0` it is the Manhattan distance (`p = 1`) or the Euclidean distance (`p = 2`). For an isolated spike of size `M` on the
diamond support with the equal kernel, KAD attenuates it by `c_L = (2L+1)/(L+1)^2` relative to the lock-step measure (the resistance proposition of the paper).
The code in `kad/` is a numba implementation, following the definitions of the paper.
The experiments (Section 6 of the paper) compare four versions of KAD (window `L = 7` and tuned, absolute and squared base; in the tuned versions only the window `L` is tuned, with the equal kernel and the diamond support fixed) with nine baseline measures (ED, Manhattan, DTW, cDTW, MSM, TWE, ERP, LCSS, EDR) on 50 UCR datasets: three scenarios in which outliers are injected into
pairs and triplets of series, and 1-NN classification under contamination.

## 2. Install

Python 3.12, tested with the pinned versions of `requirements.txt` in a fresh virtual environment:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run everything from the repository root, as `python reproduce.py ...` or `python -m <module>`.

## 3. Use KAD

```python
import numpy as np
from kad import kad_distance

t = np.arange(120)
x = np.sin(t / 8)
y = np.sin(t / 8 + 0.2); y[60] += 10            # one additive outlier
print(kad_distance(x, y, L=7, p=1))             # KAD1: absolute base, window 7, equal kernel, diamond support
print(kad_distance(x, y, L=7, p=2))             # KAD2: squared base
print(kad_distance(x, y, L=7, p=1, kernel="linear", support="cross"))   # other kernels ("equal", "linear", "gaussian") and supports
x[5] = np.nan                                   # a missing value is simply inadmissible
print(kad_distance(x, y, L=0, p=1))             # L = 0: Manhattan distance
```


## 4. Reproduce the paper

Three commands, from the repository root (the second and third need the UCR data, 180 MB: `python -m data.download_ucr`).

```bash
# (1) tables and figures of Section 6, the seed-variation table, the normalisation results and the supplementary tables, from the shipped results (no data needed), about 30 s
python reproduce.py paper [--out results/paper]

# (2) the 1-NN benchmark (Section 6.4): 27.8 CPU-hours for the main run, 32.4 for the raw run, 0.8 for each KAD L = 7 run
python -m data.download_ucr && python reproduce.py benchmark [--out results/rerun] [--datasets Beef Chinatown ...]

# (3) the three scenarios (Sections 6.1-6.3): about 4 minutes for the 50 datasets
python reproduce.py scenarios [--bench-root results] [--out results/rerun] [--datasets Beef Chinatown ...]
```

`reproduce.py` is a thin driver: it runs the modules `experiments.benchmark.benchmark`, `experiments.benchmark.analyse`, `experiments.scenarios.run_all`, `paper.*` with the settings below; read it for the exact arguments. `benchmark` writes the shipped layout (`benchmark/`, `benchmark_L7/`, `benchmark_raw/`, `benchmark_raw_L7/`) under `--out`, and `scenarios --bench-root <that folder>` reads the tuned parameters from it. With `--datasets` both commands run on a subset (the scenarios' Friedman step needs at least 3 datasets).

Settings that are fixed in the scripts and must not be changed to reproduce the shipped results: contamination = additive spikes of 6 sd(series), `eps` in {0, 0.05, 0.1, 0.2},
5 contamination replicates, `--seed 0`, test contamination only, z-normalised series, tuning by leave-one-out 1-NN accuracy on the clean training split with the grids of
`measures/measures.py` (tuned KAD: window `L` only, equal kernel, diamond support, ties to the largest window; cDTW-L: the largest window on the same grid; the first grid entry for the other measures), `L = 7` for the fixed KAD versions;
scenarios: 40 distinct pairs or triplets per dataset from the test split, magnitudes up to 16 sd, `eps` in {1, 2, 5, 10, 20}%, seed 0, 800-draw cap for triplets.
The raw (not normalised) runs scale the grids of MSM (`c`), TWE (`nu`, `lmbda`), ERP (`g`) and LCSS/EDR (`epsilon`) by the median per-series sd of the training set.

Re-runs write to `results/rerun/` (git-ignored), not over the shipped results. Re-running the benchmark on 3 datasets and the scenarios on 3 datasets gives the shipped numbers; only the timing columns differ.

## 5. From the manuscript to the files

Section 6 has four experiments; each has its own scenario/experiment script, its own table-and-numbers script, and one table of the paper.

| Section | experiment | experiment code | table and numbers code | table (output in `results/paper/`) |
|---|---|---|---|---|
| 6.1 | single-outlier growth | `experiments/scenarios/s61_single_outlier.py` | `paper/s61_single_outlier.py` | `tab:scenario-single-ratio` |
| 6.2 | multiple point outliers | `experiments/scenarios/s62_multiple_outliers.py` | `paper/s62_multiple_outliers.py` | `tab:scenario-multipoint` |
| 6.3 | nearest-neighbour preservation | `experiments/scenarios/s63_nn_preservation.py` | `paper/s63_nn_preservation.py` | `tab:scenario-nn` |
| 6.4 | 1-NN classification under contamination | `experiments/benchmark/benchmark.py` (+ `analyse.py`) | `paper/s64_classification.py` | `tab:ucr-1nn`, `tab:ucr-kad1-tests` |

Sections 6.1-6.3 are run together, one pass per dataset (`experiments/scenarios/run_all.py`, which calls the three scenario modules and `aggregate.py`), because they share the pairs, the measure battery
and the spike injection of `experiments/scenarios/common_ucr.py`. `paper/section6_tables.py` runs the four table modules and writes `section6_tables.tex`, `tab_*.csv` and `section6_numbers.md`.

| manuscript | file in `results/paper/` | made by |
|---|---|---|
| `tab:scenario-single-ratio`, `tab:scenario-multipoint`, `tab:scenario-nn` | `section6_tables.tex`, `tab_*.csv` | `paper/section6_tables.py` from `results/scenarios_znorm/compact/` |
| `tab:ucr-1nn`, `tab:ucr-kad1-tests` | same files | `paper/section6_tables.py` from `results/benchmark/scope50_test_spike_mag6/` and `results/benchmark_L7/` |
| `fig:scenarios` (Sections 6.1-6.3) | `outlier_scenarios_by_family_v3.pdf` | `paper/fig_scenarios_by_family.py` |
| `fig:probes_example` | `outlier_probes_example_v2.pdf` | `paper/fig_scenario_examples.py` (needs the GunPoint data) |
| numbers quoted in the text of Section 6 | `section6_numbers.md` | `paper/section6_tables.py` (claims of each section in its own module) |
| seed variation of KAD1 (L = 7) | `kad1_seed_variation.csv` | `paper/seed_variation.py` |
| raw (not normalised) against z-normalised series: the five tables recomputed on the raw series, and the comparison of the two regimes (not tables of the paper; they support the remark on normalisation in the Discussion) | `normalisation/` (see its `README.md`) | `paper/section6_tables.py --regime raw` and `python -m paper.compare` |
| Supplementary Material (Online Resource 1): the tables it inputs and the slope figure | `supplement/tables/*.tex`, `supplement/figures/slope_ratio_vs_length.pdf` | `paper/supplement_tables.py` (also reads `results/supplement_inputs/`, see below) |
| `tab:phi_mappings`, `tab:kernels`, `fig:kernel_matrix_*`, `fig:band_mask` | defined in the LaTeX source | no script |

Shared code: `paper/section6_stats.py` (per-dataset values, tests), `paper/latex.py` (table rendering), `paper/figstyle.py` (colours, line styles, fonts of the figures), `paper/export_compact.py`, `paper/tables_to_csv.py`.

`results/supplement_inputs/` holds the one input of the supplement that the repository cannot recompute: the comparison of test-split and pooled sampling of the scenarios (`S_sampling*`). It comes from a run on pairs and triplets drawn from the pooled training and test splits, which is not part of the paper's main results and not shipped; the file is the output of that comparison. Everything else in the supplement is regenerated from `results/`.

The tables in the manuscript are the generated ones, formatted by hand: the manuscript omits the "Theory" column of `tab:scenario-single-ratio`, and prints `0.0` where the generated `tab:ucr-1nn` has `-0.0` (KAD1, L = 7, drop at 20%).

Layout: `kad/` (method), `measures/` (registry of the compared measures: aeon wrappers and KAD; it keeps the full registry because the shipped results contain all 23 measures of the main run),
`experiments/benchmark/` and `experiments/scenarios/` (the experiments), `paper/` (tables and figures), `results/` (shipped outputs: benchmark CSVs and analysis, the scenario aggregates and
their compact per-dataset summaries, the paper outputs), `data/` (dataset list and downloader).

`results/scenarios_*/compact/` holds the per-dataset medians and means that the paper uses (about 1 MB per regime, z-normalised and raw); the per-pair outputs they are computed from (160 MB per regime) are not included.
`python reproduce.py scenarios` regenerates them and rebuilds the compact files (`python -m paper.export_compact`).

## 6. Data

The 50 datasets are from the UCR archive (2018 release; Dau et al. 2019, doi:10.1109/JAS.2019.1911747). They are **not** included; `data/README.md` has the source, the licence note and the downloader.

## 7. Archived outputs (Zenodo)

**Placeholder: DOI to be added (`10.5281/zenodo.XXXXXXX`).** The record will hold the per-pair and per-triplet outputs of the scenarios, which are too large for git
(about 160 MB for the z-normalised run and 160 MB for the raw run: `u1_*`, `u2_*`, `u3_*`, `battery_*` and `meta_*` files per dataset, as written by `experiments/scenarios/run_all.py`).
They are only needed to rebuild `results/scenarios_*/compact/` with `python -m paper.export_compact`; everything the paper uses is already in `results/`.
Until the record exists, `python reproduce.py scenarios` regenerates them (about 4 minutes).

## 8. How to cite

See `CITATION.cff`. Paper: Brito, A. M., Kirk, N., Patrício, P., Bispo, R., *A Convolutional Framework for Outlier-Resistant Time Series Distance Measures*, Data Mining and Knowledge Discovery (preprint; DOI to be added).
Please also cite the UCR archive paper above.

## 9. Licence

MIT, see `LICENSE`. The UCR data keep their own terms.
