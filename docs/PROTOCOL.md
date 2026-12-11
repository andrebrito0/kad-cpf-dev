# Analysis protocol (final, as run)

This document is the protocol of the revised experiments as they were actually run, in one place. It consolidates the
statistical analysis plan of the first submission ([`SAP.md`](SAP.md), 2026-10-14: a description of that analysis, written after
the work had started, with its own list of post-hoc choices), amendment 01 for the revision (2026-11-04, written before any of
the revised experiments ran; [`SAP_AMENDMENT_01.md`](SAP_AMENDMENT_01.md)) and the changes made during the revised runs.
**Section 10 lists every change with its date and reason. Every change made for the revision was decided before the results it
affects were examined.** Where this document and
the dated records disagree, the dated records describe what was decided when.

## 1. Question

Is the Kernel Attraction Distance (KAD) more resistant to outliers than established time-series distance measures, at what cost
in clean accuracy, and is its resistance more than "smooth, then compare"?

## 2. Data

All 128 univariate datasets of the UCR Time Series Classification Archive, 2018 release (Dau et al. 2019), from the official
`UCRArchive_2018.zip`, with the original train/test splits. For the 15 datasets with variable-length series or missing values the
archive's adjusted versions are used (shorter series padded at the end with low-amplitude noise, missing values filled); for these,
normalisation, contamination positions and scenario sampling also cover the padding. Dataset list, shapes and adjusted flags:
`data/datasets_ucr128.txt`, `data/shapes_ucr128.json`, written and checked by `data/prepare_ucr.py`.

## 3. Measures (14)

| group | measures | parameters |
|---|---|---|
| KAD | KAD1, KAD2 (absolute / squared base) with L = 7 fixed; KAD1, KAD2 tuned | tuned versions: window L only; equal kernel and diamond support fixed |
| lock-step | ED, Manhattan | none |
| elastic | DTW, cDTW, MSM, ERP | tuned |
| threshold-based | LCSS, EDR | tuned |
| smoothing ("strawman") | StrawMed, StrawMean | tuned half-width L |

StrawMed and StrawMean are the Euclidean distance after a centred moving median or mean over 2L + 1 points, shrinking at the ends
as MATLAB's `movmedian` / `movmean`; L = 0 gives ED. They test whether KAD's resistance is more than smoothing. Grids and tie
rules: `measures/measures.py` (L grid of KAD and the strawman: {0, 1, 2, 3, 5, 7} plus 2, 5 and 10 % of the length, capped at
min(15, m // 4); ties to the largest L). TWE, a baseline of the first submission, is not included (section 10).

Tuning: leave-one-out 1-NN accuracy on the clean training split only, per dataset, measure and normalisation. Tuned parameters are
cached and reused by every contamination configuration (tuning never sees contaminated data).

## 4. Contamination and tiers

Contamination: spikes of magnitude `mag` x sd(series) on round(ε m) points of each contaminated series, ε in {0, 5, 10, 20} %.

| tier | content | datasets | seeds |
|---|---|---|---|
| A (main) | 1-NN, z-normalised, test split contaminated, spikes of magnitude 6 | 128 | 5 |
| B (variants) | as A, three configurations: both splits contaminated (spikes, 6); test split, bursts of 5 points (6); test split, spikes of magnitude 3. Evaluation only, A's tuning | 128 | 3 |
| C (raw) | as A on raw (not z-normalised) series, own tuning on raw data | 38 (those not distributed z-normalised) | 5 |
| D (scenarios) | U1 single outlier (magnitudes up to 16 sd), U2 multiple outliers (ε in {1, 2, 5, 10, 20} %), U3 nearest-neighbour preservation; 40 same-class pairs or triplets per dataset from the test split; tuned parameters from A (z-norm) or C (raw) | 128 z-norm; 38 raw | seed 0 |

Tier A is the primary analysis. B and C are sensitivity analyses, reported in separate tables and never pooled with A.

## 5. Outcomes

* 1-NN: clean accuracy and the **relative accuracy drop** (acc_0 - acc_ε) / acc_0, seeds averaged within a dataset (primary).
* Scenarios: slope of the single-outlier response (U1), relative inflation (U2), preservation rate and its area under the curve (U3).

## 6. Analysis

Datasets are the unit of analysis. For every outcome: median [IQR] and mean across datasets, mean ranks over the 14 measures,
Friedman tests, and paired Wilcoxon signed-rank tests of KAD1 (L = 7) against each of the other 13 measures with Holm's correction
over those 13, reported as wins-ties-losses and p_Holm. Pre-specified: KAD1 against StrawMed and StrawMean within that family.
Complete-case rule: a dataset enters a comparison only if both measures have the outcome. Code: `paper/` (`python -m paper.make_all`).

## 7. Validation gates

1. Correctness (`pytest -m "not data"`): KAD with L = 0 equals Manhattan / ED; symmetry and identity; the strawman's limits;
   block-wise tuning and evaluation identical to the full-matrix code for every measure.
2. Reproduction (`pytest -m data`): the data load as specified; four datasets of the first submission reproduce its parameters and
   accuracies; the engine equals the reference benchmark code on every configuration (2b); an interrupted and resumed run equals an
   uninterrupted one (2c); the scenarios reproduce the first submission's (2d).
3. Integrity (`python -m experiments.engine.checks`, after each tier): every dataset x measure x ε x seed present, no task errors,
   L = 0 sanity, complete manifests. Results deposit: `pytest -m deposit` rebuilds every paper output identically.

## 8. Budget rule (pre-specified) and its outcome

Before tier A, a timing pilot projected the cost of each tier. Pre-specified fallbacks, applied only to the largest datasets and only
until a tier fitted its budget: 3 contamination seeds instead of 5, then tuning on a stratified subsample of at most 1000 training
series; for tier B, an exclusion of the most expensive datasets. Test sets are never subsampled and no dataset is dropped for being
slow. **Outcome: no fallback was applied in any tier, and no dataset was excluded** (`runs/A_fallbacks.json`; section 10).

## 9. Machines

Linux servers (Python 3.12.3; package versions in `requirements-lock.txt` and every run's manifest). Tiers A, C and D ran on one
server, tier B on a second one with A's tuning cache copied at the same commit. Details: [`PROVENANCE.md`](PROVENANCE.md).

## 10. History of the protocol

| date | stage | decision | reason | before which results |
|---|---|---|---|---|
| 2026-10-14 | first submission | SAP ([`SAP.md`](SAP.md)): 50 size-capped UCR datasets, test-split spike contamination only, z-normalised, raw as a supplement; 13 measures reported (incl. TWE) | describes the first submission's analysis; written after that work had started, its post-hoc choices listed in its section 5 | after the first submission's runs (post hoc) |
| 2026-11-04 | revision, before any run | amendment 01: all 128 datasets from the official archive; StrawMed / StrawMean added; three more contamination configurations (tier B); raw series as a sensitivity analysis (tier C); budget rule and gates | the editor's pre-review (full archive, the smoothing strawman) | before any revised run |
| 2026-11-05 | before tier A | TWE dropped; length cap m <= 1000 introduced | timing pilot: TWE about 71 % of the cost, tier A projected at 83 days | before any tier A result |
| 2026-11-05 | tier A, first hour (tuning only) | strawman end handling: nearest-value padding replaced by a shrinking window (MATLAB default) | match the editor's definition exactly | strawman tuning redone; no other result affected |
| 2026-11-08 | tier A, running | 4 evaluation blocks of one dataset and measure recomputed after two host reboots; engine made crash-safe | hardware incident, detected by the integrity checks | identical parameters and seeds; no other result affected |
| 2026-11-10 | tier A, running | length cap lifted: tiers A-D cover all 128 datasets | the editor's request for the full archive; more cores became available | no result had been examined |
| 2026-11-28 | before tier B | tier B on all 128 datasets (exclusion rule not applied); tier B on a second server | a second server removed the budget constraint | before any tier B result |

Full wording of each entry: [`SAP_AMENDMENT_01.md`](SAP_AMENDMENT_01.md), section 9. Code changes: the git history.
