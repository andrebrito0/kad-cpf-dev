# Statistical Analysis Plan (SAP): experimental evaluation of KAD

> **Note added 2026-12-11 (the text below is unchanged):** this is the plan of the **first submission**, kept as a record. The revised experiments follow amendment 01 ([`SAP_AMENDMENT_01.md`](SAP_AMENDMENT_01.md), fixed before any revised run); the protocol as run, with the dated history of every change, is in [`PROTOCOL.md`](PROTOCOL.md). File names below refer to the project folder of the first submission, not to this repository.

Status: describes what was run as of 2026-10-14; the 50-dataset run is complete. It was written after the
work started, so the "Deviations" section lists every choice that was made along
the way rather than pre-registered.

## 1. Purpose

The DMKD paper proposes the Convolutional Proximity Framework (CPF) and its
instance, the Kernel Attraction Distance (KAD, absolute base = KAD1, squared base
= KAD2), a time-series proximity measure meant to resist transient outliers. The
claim to be tested is that KAD resists outliers better than the usual measures,
without paying too much in clean accuracy. Two studies test it:

| | Study | Question | Code |
|---|---|---|---|
| A | Synthetic scenarios (paper Section 6) | Does KAD's influence of an outlier stay bounded (asymptotic slope c_L = 0.234 for KAD1, sqrt(c_L) = 0.484 for KAD2; lock-step = 1), inflate less under multiple outliers, and preserve nearest-neighbour order? | `resistance_tests_py/` |
| B | 1-NN classification on UCR, clean vs. contaminated | Is KAD's accuracy loss under contamination smaller than that of the other measures, and what does it cost on clean data? | `kad_ucr_benchmark/` |

Only KAD and LAD are implemented from scratch (`kad.py`, a numba port of the R
reference `functions.R`; parity with R is about 3e-15). All baselines come from
libraries (aeon 1.1.0, scipy). DTW is the square root of aeon's squared cost,
so it is on the ED scale.

## 2. Study A: synthetic scenarios

* **Design:** n = 300, window L = 7, sinusoid / AR(1) / random-walk processes, 120 replicates, 6-sd outliers.
* **Measures:** KAD1, KAD2 (L = 7, equal kernel, diamond support), Manhattan, ED, DTW, cDTW (L = 7), MSM, TWE, ERP, LCSS, EDR. MSM/TWE/ERP/LCSS/EDR use the parameters most often chosen in the UCR tuning (`common.ucr_modal_params`).
* **Scenarios and outcomes:**
  1. Single outlier (Table 3, Fig. 3): asymptotic slope of the distance change versus outlier size M.
  2. Multiple outliers (Table 4): relative inflation of the distance versus the fraction eps of outliers.
  3. Order preservation (Table 5): share of nearest-neighbour orderings preserved.
* **Reporting:** mean ± sd over replicates; compared with the numbers in the manuscript. No hypothesis tests.
* **Status:** done. Outputs in `resistance_tests_py/outputs/`.

## 3. Study B: UCR 1-NN benchmark

### 3.1 Data
UCR archive datasets. Selected by size: n_train <= 500, n_test <= 2000, series length <= 500, which gives 50 datasets (the full archive has about 90 within length <= 1000). Series with missing values are dropped individually; nothing is interpolated.

### 3.2 Measures (23 in the current run)
* **Lock-step:** ED, Manhattan.
* **Elastic:** DTW (window tuned over 0-20 % of m), cDTW-L (L tuned on KAD's grid), cDTW-2.5 %, cDTW-5 %, cDTW-L7 (fixed), MSM, TWE, ERP.
* **Edit-based:** LCSS, EDR.
* **Proposed:** KAD1, KAD2 (tuned over L x kernel x support), KAD1/KAD2 at fixed 2.5 % and 5 %, LAD1 (tuned), LAD1 at 2.5 % and 5 %.
* **Sanity checks, excluded from all comparisons:** KAD1-L0 must equal Manhattan and KAD2-L0 must equal ED.

Fixed windows: L = max(7, round(f * m)), f in {2.5 %, 5 %}, capped at 50 and at m / 4.

### 3.3 Tuning
Leave-one-out 1-NN accuracy on the **clean** training split only. Ties: KAD, LAD and cDTW-L take the largest L, then the equal kernel, then the diamond support; the other measures take the first grid entry. The number of tied grid entries is recorded (`n_tied`). Grids: L in {0, 1, 2, 3, 5, 7} plus round({2, 5, 10} % of m), capped at 15 and at m / 4; kernels equal / linear / gaussian; supports diamond / cross; the grids of MSM, TWE, ERP, LCSS and EDR are in `measures.py`.

### 3.4 Contamination
Only the test split is contaminated (`--regime test`). Spike contamination: round(eps * m) points per series, each shifted by ±6 times that series' own standard deviation, random positions and signs. eps in {0, 0.05, 0.1, 0.2}; 5 seeds. Every measure sees the identical contaminated set. Tuning never sees contaminated data.

### 3.5 Outcomes
* **Primary: relative accuracy drop** (acc_0 - acc_eps) / acc_0 per dataset and eps, averaged over the 5 seeds. This is the quantity the resistance claim is about. Lower is better.
* **Secondary:** accuracy at eps = 0 (cost on clean data); accuracy at each eps; run time (`tune_s`, `test_s`); how often tuning was decided by a tie.

### 3.6 Statistical analysis (`analyse.py`)
* Datasets are the unit of analysis; seeds are averaged within a dataset.
* Mean ranks per eps (on accuracy, and on minus the relative drop).
* Reference measure: KAD1. Pairwise Wilcoxon signed-rank test (zero_method = zsplit) of KAD1 against each other measure, **Holm correction** across the comparisons, alpha = 0.05; win/tie/loss counts.
* Critical-difference diagrams (Wilcoxon-Holm).
* Degradation versus eps; run time versus accuracy.
* Complete-case rule: a dataset enters a table only if every measure has a value.
* Checks before reading results: L0 sanity agreement (no mismatches), no files in `errors/`, KAD parity with R.

### 3.7 Missing data and failures
Per-dataset errors are written to `errors/` and do not stop the run. Runs resume per dataset; settings must stay identical for a resume to be valid.

## 3b. Study C: the Section 6 scenarios on UCR series (`resistance_tests_ucr/`)
Same three scenarios as Study A on real series (class = process): U1 slope of Delta-D, U2 relative inflation at eps = 5 / 10 / 20 %, U3 order preservation (joint and per-measure triplet filters). 19 measures: tuned ones with the benchmark's per-dataset parameters, plus fixed variants (KAD-L7 = Proposition 2 setting). 40 same-class pairs / triplets per dataset, spikes of 6 sd at interior indices (margin B). Statistics as in 3.6: mean ranks, Friedman, Wilcoxon-Holm of KAD1 (and KAD1-L7) against each measure. First pass on the 25-dataset subset; the 50-dataset pass follows.

## 4. Run plan and current status

| Step | Scope | Status |
|---|---|---|
| Review of all code, parity checks | both studies | done (`VALIDATION_REPORT.md`) |
| Study A | all scenarios | done |
| Study B, subset 1 | 25 datasets, with GAK | done, reported in `VALIDATION_REPORT.md` section 3 |
| Study B, 25 small datasets | n_train <= 300, length <= 300 | done (`analysis_v2/scope25b_test_spike_mag6`) |
| Study B, main run | 50 datasets, same settings | done (about 8 h wall, 27.6 CPU-h, no errors) |
| Final analysis and report update | 50 datasets | done (`analysis_v2/scope50_test_spike_mag6`, `VALIDATION_REPORT.md` section 5) |
| Study C (Task 3), 25-dataset subset | 25 datasets | done (`resistance_tests_ucr/outputs/agg_subset25`, section 6 of the report) |
| Study C, 50 datasets | 50 datasets | pending |

Results: `kad_ucr_benchmark/results_v2/scope_small_test_spike_mag6/`; analysis: `analysis_v2/`. Old results (`results/`, `analysis/`, `resistance_tests/`), the figures and the manuscript are untouched.

## 5. Deviations and post-hoc choices (to be disclosed in the paper)

1. **GAK dropped.** tslearn's implementation returns NaN for series of length about 470 and up (it left four of the 25 first-subset datasets without GAK), and its relative inflation is meaningless because the clean distance is near 0. Decision by the author.
2. **Hampel+ED and Hampel+Manhattan dropped** to save compute. Decision by the author.
3. **Size-capped dataset scope** (50 of about 90) because the full run would take about 170 days. This biases the sample toward small and short datasets; the paper must say so.
4. **Only one configuration run** so far (test contamination, spike, magnitude 6). Burst contamination and contamination of both splits are not run.
5. **Tie-break rule decides most tuning.** KAD1/KAD2 were tuned by a tie in 80-88 % of the datasets, so the "tuned KAD" result is partly a prior (largest window, equal kernel, diamond).
6. **cDTW band bug fixed** (aeon's band was one cell short for some (length, L)); it did not affect the lengths in the first subset.
7. **DTW cost:** the paper's R code used an L1-type local cost; the Python version uses aeon's squared cost on the ED scale. The author chose to keep the aeon version, so Table 3's DTW row changes.
8. **Study A parameters:** MSM, TWE, ERP, LCSS and EDR use the modal parameters of the 50-dataset UCR run (`results_v2/scope50_test_spike_mag6`); Study A was re-run with them on 2026-10-15. The MSM and TWE modes are narrow (17 vs 16 and 11 vs 10 datasets).

## 6. Interpretation rules
* Claims about "better resistance" rest on the Holm-adjusted Wilcoxon tests of the relative drop, not on rank differences alone.
* A measure is called indistinguishable from KAD1 when p_holm >= 0.05; this is absence of evidence, not equivalence.
* Results from different dataset samples (subset 1, small 25, final 50) are reported separately and are not pooled.
