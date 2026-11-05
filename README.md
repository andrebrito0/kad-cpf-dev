# Kernel Attraction Distance - An instantiation of the Convolutional Proximity Framework (CPF)

Code, results and paper outputs for **"A Convolutional Framework for Outlier-Resistant Time Series Distance Measures"**
(M. Brito, Kirk, Patrício, Bispo), and the Kernel Attraction Distance (KAD) as a usable distance.

> **Development version (`kad-cpf-dev`), for the revision.** All 128 UCR datasets (official archive, adjusted versions for the
> variable-length / missing-value datasets), the strawman baselines StrawMed / StrawMean, three more contamination
> configurations, and a block-parallel engine for the faculty server. Protocol: [`docs/SAP_AMENDMENT_01.md`](docs/SAP_AMENDMENT_01.md);
> how to run: [`TURING.md`](TURING.md). The paper's v1 results and `reproduce.py` are **not** in this repository: they are at the
> tag `v1.0.0-paper` (and in the public `kad_cpf` repository).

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

Run everything from the repository root, as `python -m <module>` (with `PYTHONPATH` set to the repository root).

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


## 4. Run the experiments

The revision's experiments (scope128, tiers A-D, gates) are run with the engine in `experiments/engine/` from the YAML files
in `configs/`; the full procedure, from data to results, is in [`TURING.md`](TURING.md) and the protocol in
[`docs/SAP_AMENDMENT_01.md`](docs/SAP_AMENDMENT_01.md). Results go to `runs/` (git-ignored, except the budget decision files).

Quick check on a laptop (4 small datasets, minutes):

```bash
pytest -m "not data"                                              # gate 1
python -m experiments.engine.run configs/S0_gate.yaml --n-jobs 4  # needs the data, see data/README.md
pytest -m data tests/test_reproduction.py                         # gate 2: matches the paper's v1 rows
```

## 5. Paper scripts

`paper/` builds the tables, figures and quoted numbers of Section 6 and the supplement from the tier outputs in `runs/`
(sources in `paper/paths.py`; outputs in `runs/paper/`). 14 measures (TWE dropped, StrawMed / StrawMean added). Before the
tiers are done, run them on the gate run with `KAD_PAPER_SOURCE=S0` (outputs in `runs/paper_S0/`). Claims marked "v1" in
`section6_numbers.md` come from the v1 manuscript and are rewritten with the revised text.

## 6. Data

All 128 datasets of the UCR archive (2018 release; Dau et al. 2019, doi:10.1109/JAS.2019.1911747), from the official
`UCRArchive_2018.zip`. They are **not** included; `data/README.md` has the source, the licence note and the preparation step.

## 7. How to cite

See `CITATION.cff`. Paper: M. Brito, A., Kirk, N., Patrício, P., Bispo, R., *A Convolutional Framework for Outlier-Resistant Time Series Distance Measures*, Data Mining and Knowledge Discovery (preprint; DOI to be added).
Please also cite the UCR archive paper above.

## 8. Licence

MIT, see `LICENSE`. The UCR data keep their own terms.
