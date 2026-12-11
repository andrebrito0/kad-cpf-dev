# Kernel Attraction Distance - An instantiation of the Convolutional Proximity Framework (CPF)

Code, results and paper outputs for **"A Convolutional Framework for Outlier-Resistant Time Series Distance Measures"**
(M. Brito, Kirk, Patrício, Bispo), and the Kernel Attraction Distance (KAD) as a usable distance.

> **Revised version.** Results of the revised manuscript: all 128 UCR datasets (official 2018 archive), 14 distance measures
> (four versions of KAD, eight baselines and two smoothing "strawman" baselines), four contamination configurations and
> both z-normalised and raw series. Protocol as run: [`docs/PROTOCOL.md`](docs/PROTOCOL.md), with the dated history of every
> change (all decided before the results they affect were examined); original amendment and deviations log:
> [`docs/SAP_AMENDMENT_01.md`](docs/SAP_AMENDMENT_01.md).
> The first submission's code and results (50 datasets) are at the tag `v1.0.0-paper`.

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
The experiments (Section 6 of the paper) compare four versions of KAD (window `L = 7` and tuned, absolute and squared base; in the
tuned versions only the window `L` is tuned, with the equal kernel and the diamond support fixed) with eight baseline measures
(ED, Manhattan, DTW, cDTW, MSM, ERP, LCSS, EDR) and two smoothing baselines (StrawMed, StrawMean: ED after a moving median or
mean) on the 128 datasets of the UCR archive: three scenarios in which outliers are injected into pairs and triplets of series,
and 1-NN classification under contamination.

## 2. Install

Python 3.12 in a fresh virtual environment:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

| file | what it is |
|---|---|
| `requirements.txt` | the direct dependencies, pinned: **install this one** |
| `requirements-lock.txt` | full `pip freeze` of the Linux servers that ran the experiments (Python 3.12.3) |
| `requirements-lock-macos.txt` | full `pip freeze` of the macOS machine that built the paper's tables and figures |

Run everything from the repository root, as `python -m <module>`.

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

There are three levels, from minutes to weeks of computing.

**(a) Rebuild every table, figure and quoted number from the results (minutes, no UCR data needed).**
Download and unpack the results deposit, [doi:10.5281/zenodo.25085672](https://doi.org/10.5281/zenodo.25085672) (Zenodo; it has the layout of `runs/`), then:

```bash
KAD_RUNS=/path/to/kad-cpf-results python -m paper.make_all --skip-probes      # outputs in <deposit>/paper
KAD_DEPOSIT=/path/to/kad-cpf-results pytest -m deposit                       # gate 3: identical to the deposited outputs
```

`python reproduce.py paper` does the same. `--skip-probes` leaves out the GunPoint example figure, the only output that needs the UCR data. `paper/make_all.py` lists the
steps, the tables and figures each one writes, and their order.

**(b) Check the code on a laptop (minutes to an hour; needs the UCR data, see section 6).**

```bash
pytest -m "not data"                                              # gate 1: unit tests (KAD, strawman, engine)
python -m experiments.engine.run configs/S0_gate.yaml --n-jobs 4  # 4 small datasets
pytest -m data                                                    # gate 2: data, and reproduction of the first submission's rows
```

**(c) Rerun the experiments (a many-core server; weeks).** The engine in `experiments/engine/` runs the YAML files in `configs/`
(one per tier: A main benchmark, B contamination variants, C raw series; D, the scenarios, is launched by name). It splits the
work into blocks, resumes after an interruption and writes a manifest (machine, commit, package versions) with every run.
Step by step: [`docs/RUNNING.md`](docs/RUNNING.md). How the deposited results were produced (machines, commits, dates):
[`docs/PROVENANCE.md`](docs/PROVENANCE.md).

## 5. Layout

```
kad/, measures/          KAD and the baseline measures
experiments/engine/      block-parallel engine of the tiers (tuning, 1-NN evaluation, checks, projections)
experiments/benchmark/   the reference 1-NN benchmark of the first submission (the engine is tested against it)
experiments/scenarios/   the three outlier scenarios (Sections 6.1-6.3)
configs/                 one YAML file per tier and gate
paper/                   tables, figures and numbers of Section 6 and the supplement (paper/make_all.py runs them all)
data/                    dataset lists and checks of the UCR archive (the archive itself is not included)
tests/                   gates 1-3
docs/                    statistical analysis plan amendment, running guide, provenance
runs/                    outputs (not in git; the results deposit has the same layout)
```

## 6. Data

All 128 datasets of the UCR archive (2018 release; Dau et al. 2019, doi:10.1109/JAS.2019.1911747), from the official
`UCRArchive_2018.zip`. They are **not** included; `data/README.md` has the source, the licence note and the preparation step.

## 7. How to cite

See `CITATION.cff`. Paper: M. Brito, A., Kirk, N., Patrício, P., Bispo, R., *A Convolutional Framework for Outlier-Resistant Time Series Distance Measures*, Data Mining and Knowledge Discovery (preprint; DOI to be added).
Please also cite the UCR archive paper above.

## 8. Licence

MIT, see `LICENSE`. The UCR data keep their own terms.
