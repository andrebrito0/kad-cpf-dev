# SAP amendment 01: full UCR archive, strawman baseline, turing runs

Date: 2026-11-04. Amends `SAP.md` (status 2026-10-14) of the project folder. Written **before** any of the runs below,
so every choice here is pre-specified; anything decided later goes to section 9 (deviations log).

## 1. What changes

| | SAP (paper v1) | This amendment |
|---|---|---|
| Datasets | scope50 (size-capped, 50 datasets) | **scope128**: all 128 univariate datasets of the UCR 2018 archive (a length cap m <= 1000 was introduced and then lifted, section 9) |
| Data source | aeon `load_classification` (`.ts`, timeseriesclassification.com) | **official UCR 2018 archive** (`UCRArchive_2018.zip`, `.tsv`), adjusted versions for the 15 problem datasets |
| Measures | 11 tuned + KAD1-L7, KAD2-L7 | + **StrawMed**, **StrawMean** (strawman baselines, section 3); **TWE dropped** (section 9) |
| Contamination configurations | test / spike / mag 6 only | + both / spike / 6, test / burst / 6, test / spike / 3 |
| Normalisation | z-normalised; raw as a supplement | z-normalised primary; **raw as a sensitivity analysis** (section 5) |
| Machine | MacBook | turing (FCT-UNL, DM), **20 cores per user** |

scope50 is no longer an analysis sample. It is used only as the reproduction check of section 7 (gate 2).

## 2. Data

Source: `UCRArchive_2018.zip` from <https://www.cs.ucr.edu/~eamonn/time_series_data_2018/> (Dau et al. 2019), one
`<name>_TRAIN.tsv` / `<name>_TEST.tsv` pair per dataset, label in the first column, original train/test splits.

For the datasets with variable-length series or missing values (about 15: AllGestureWiimoteX/Y/Z, GestureMidAirD1-D3,
GesturePebbleZ1/Z2, PickupGestureWiimoteZ, PLAID, ShakeGestureWiimoteZ; DodgerLoopDay/Game/Weekend, MelbournePedestrian), the
archive ships adjusted versions in `Missing_value_and_variable_length_datasets_adjusted/`: shorter series padded at the end with
low-amplitude noise to the length of the longest series, missing values filled (method as stated in the archive's README, quoted
in the data documentation once checked). **The adjusted version is used for every dataset that has one; the standard version
for all others.** The exact list is written by `data/prepare_ucr.py` to `data/datasets_ucr128.txt` with an `adjusted` flag.

Consequences, to be stated in the paper: on padded datasets the z-normalisation, the contamination positions and the
scenario sampling also cover the noise suffix.

The rule "series with any missing value are dropped" stays in the code as a guard; with the adjusted data it must drop nothing
(checked by gate 1).

## 3. Strawman baselines

`Straw(A, B) = ED(smooth(A), smooth(B))`, with a centred moving window of 2L + 1 points (the same +/-L neighbourhood as KAD)
that shrinks at the ends, exactly as MATLAB's `movmedian` / `movmean` by default (the editor's strawman):

* **StrawMed**: rolling median (a Hampel-type pre-filter, robust to isolated spikes);
* **StrawMean**: rolling mean.

Tuning exactly as KAD: L on `l_grid(m)` (L in {0, 1, 2, 3, 5, 7} plus round({2, 5, 10} % of m), capped at min(15, m // 4)),
leave-one-out 1-NN accuracy on the clean training split, ties to the **largest L** (`_tiebreak_window`). L = 0 gives ED exactly.
Smoothing is applied inside the distance, i.e. after normalisation and contamination, identically for train and test series.

Purpose: to test whether KAD's resistance is more than "smooth, then compare". Pre-specified comparison: KAD1 vs StrawMed and
KAD1 vs StrawMean on the relative accuracy drop, inside the Wilcoxon-Holm family of section 6.

## 4. Measures and protocol (unchanged except as listed)

14 measures (TWE dropped, section 9): ED, Manhattan, DTW, cDTW-L, MSM, ERP, LCSS, EDR, KAD1, KAD2, StrawMed, StrawMean (tuned) and KAD1-L7,
KAD2-L7 (fixed). Grids, tie rules, z-normalisation, contamination (spikes of mag x sd(series) on round(eps m) points),
eps in {0, 0.05, 0.1, 0.2}, 5 seeds per eps, seed 0, tuning on the clean training split only: as in SAP sections 3.2-3.4.

Implementation change with no effect on the numbers: tuning (LOOCV) and evaluation are split into row blocks of the distance
matrices so that one large dataset uses all cores; the blocks reproduce the full-matrix argmin exactly (same orientation of every
pair, `np.argmin` tie and NaN rules). Tuned parameters are cached per (dataset, measure, normalisation) and reused by every
contamination configuration, which is what the protocol already prescribes (tuning never sees contaminated data).
Verified by gate 1 (chunked = unchunked on every measure) and gate 2 (scope50 rows reproduced).

## 5. Tiers, order and budget (20 cores)

| Tier | Content | Cap (wall) |
|---|---|---|
| S0 | gates 1-2 (section 7) | 1 day |
| S2 | timing pilot: 10 datasets spanning the cost range, incl. one of the largest | 1 day |
| **A** | scope128 x 15 measures, z-norm, test / spike / 6 (tuning cache + evaluation) | **14 days** |
| D | scenarios U1-U3 (Study C) on scope128, test split, tuned parameters from A | 1 day |
| B | both / spike / 6; test / burst / 6; test / spike / 3; z-norm, evaluation only (A's tuning), **3 seeds**, on the B scope (section 8) | 7 days |
| C | raw, test / spike / 6, on the datasets not already z-normalised in every series (`data/normalisation_ucr128.csv`, share < 1); own raw tuning; + raw scenarios on the same datasets | 5 days |
| reserve | reruns, failures | 3 days |

Order: S0 -> S2 -> A -> D -> B -> C. Tiers run one after another (they share the 20 cores). Within a tier, tasks are ordered
by decreasing dataset cost so the largest datasets start first.

## 6. Analysis

As SAP 3.5-3.6 and 6, on scope128: primary outcome the relative accuracy drop (seeds averaged within a dataset), mean ranks,
Wilcoxon signed-rank KAD1 vs every other measure with Holm correction (now 13 comparisons), CD diagrams, win/tie/loss, degradation
curves, run time. Tier B and C results are reported as separate tables, never pooled with A. Complete-case rule unchanged.
Datasets run under a fallback (section 8) stay in the analysis and are marked in every table.

## 7. Gates (must pass before tier A starts; gate 3 after every tier)

1. **Correctness** (`pytest -m "not data"`, a few minutes): KAD L0 = Manhattan / ED, symmetry, identity, Proposition 2 limit;
   Straw L0 = ED, spike removal by StrawMed, StrawMean attenuation 1/sqrt(2L+1); chunked LOOCV and evaluation identical to the
   original full-matrix code for every measure; argmin merge identical to `np.argmin` (ties, inf, NaN).
2. **Reproduction** (`pytest -m data`): the 128 datasets load, adjusted ones are equal-length with no NaN, nothing dropped;
   Chinatown, ItalyPowerDemand, Coffee and ECG200 rerun on turing (with deliberately small blocks) give the shipped scope50 parameters and accuracies. Any mismatch is
   investigated before tier A; differences caused only by the data source (`.tsv` vs `.ts` rounding) are documented in section 9.
2b. **Differential** (`scripts/launch.sh s1-diff`): the engine against the original `benchmark.py` (the reference
   implementation) on Coffee and two adjusted datasets (DodgerLoopDay, ShakeGestureWiimoteZ), tiny blocks, for every
   configuration the tiers use: z-norm test / both / burst / mag 3, and raw. Every row identical (`runs/S1/differential.txt`).
2c. **Resume** (`scripts/launch.sh s1-resume`): S0 hard-killed once during tuning and once during evaluation, relaunched to
   the end; every row identical to the uninterrupted S0 run (`runs/S1/resume.txt`).
2d. **Scenarios** (`pytest -m data tests/test_scenarios_v1.py`): with v1's battery (v1 parameters) U1-U3 reproduce v1
   exactly on the S0 datasets; with the new battery U1 and U2 are identical for the shared measures. U3 depends on the battery
   by design (triplets filtered jointly over all measures; the margin B covers every measure's window), so adding the strawman
   measures and dropping TWE changes U3's draws for every measure; U3 is recomputed for all measures in tier D.
3. **Run integrity** (`python -m experiments.engine.checks`, after each tier): every dataset x measure x eps x seed present,
   no task errors, L = 0 sanity (a measure tuned to L = 0 has the accuracy of its lock-step equivalent; mismatches listed),
   manifest complete (commit, config, host, versions).

## 8. Budget rule and fallbacks (pre-registered)

Cost structure: per dataset, tuning costs about n_train^2 / 2 x (grid size) distances and evaluation n_test x n_train x 16
(eps = 0 once, three eps x 5 seeds). Evaluation dominates for most datasets, and the largest ones (StarLightCurves, HandOutlines,
UWaveGestureLibraryAll, NonInvasiveFetalECGThorax1/2, FordA/B, ...) are driven by length and test-set size, not by n_train.
Tier B repeats evaluation three times, so it is the tier most at risk.

After S2, `experiments.engine.project` projects the CPU-hours of every tier from the measured task times (20 workers, assumed
85 % efficiency). "Large" datasets are those with a projected share >= 2 % of tier A's cost.

**Tier A.** Projection <= 14 days: run as specified. Otherwise apply, in this order and only until the projection is <= 14 days,
to the large datasets (largest first):
  1. 3 contamination seeds instead of 5;
  2. tuning by LOOCV on a stratified training subsample of at most 1000 series (fixed seed; only affects n_train > 1000).

**Tier B scope.** Datasets are sorted by projected tier-B cost; the most expensive are excluded one at a time until the projection
is <= 7 days. The excluded list is fixed and written to `runs/B_scope.json` **before** tier B starts, and reported in the paper
(B is then a size-capped sample, like the old scope50, and its results are not pooled with A).

Test sets are never subsampled (they carry the primary outcome). Every fallback is recorded per dataset (`fallback` column and
`runs/<tier>/fallbacks.json`) and disclosed in the paper. No per-task time-out is used, so no dataset leaves tier A because it
was slow.

## 9. Deviations log (filled during the runs)

| date | tier | what | why | effect |
|---|---|---|---|---|
| 2026-11-05 | before A | **TWE dropped; tiers A-D limited to m <= 1000** (longer datasets -> tier A-long) | timing pilot S2 projected tier A at 30,579 CPU-h = 83 days on 18 workers; after every section-8 fallback still 57 days (cap 14). TWE alone is ~71 % of the cost (about 10x slower per unit than the other elastic measures; without TWE: 24 days); m <= 1000 alone: 37 days; both: 10.5 days. Decided on cost only, before any tier-A result | one elastic baseline fewer (MSM, ERP, LCSS, EDR, DTW, cDTW-L remain); scope = UCR datasets with m <= 1000; the cap matches the 1000-point default of the original benchmark |
| 2026-11-05 | A (first hour, tuning only) | StrawMed / StrawMean end handling: nearest-value padding -> shrinking window (MATLAB `movmedian` / `movmean` default) | the editor's pre-review defines the strawman with MATLAB's `movmedian`; with padding an outlier in the first or last L points is counted up to L + 1 times and can survive the median (Coffee replication: 94 % vs 100 % recovery) | the strawman is exactly the editor's; interior unchanged; strawman tuning in tier A redone, all other results unaffected |
| 2026-11-10 | A (running; no result looked at) | **length cap lifted: tiers A-D cover all 128 datasets** (A-long merged into A; TWE stays dropped) | the editor's pre-review asks for the full archive; tier A runs at 38 workers (machine otherwise idle), so the 22 long datasets fit: full archive without TWE projected at ~24 days on 18 workers, i.e. about 11 days at 38 | scope = all 128 UCR datasets; tier B keeps its pre-registered B-scope rule; tier C covers every dataset not distributed z-normalised |
| 2026-11-08 | A (running) | **two unplanned reboots of turing** (08:52, 09:21) left 4 tier A evaluation blocks (NonInvasiveFetalECGThorax2 / ERP, r1, b34-37) empty or truncated | host reboots, not the engine; detected at reduce time | the 4 blocks recomputed on 28 Nov with identical parameters and seeds; engine made crash-safe (`fsync` before rename, commit e7cb5b1); no other result affected |
| 2026-11-28 | B (before any B result) | **tier B on all 128 datasets; run on a second server** | the pilot-cost exclusion rule was set for a 7-day cap on one machine; a second server became available | B scope = all 128 datasets, as A; tuning cache copied from A at the same commit; run times not compared across machines |

## Amendment: tier B scope and machine (2026-11-28)
Tier B scope extended to all 128 UCR datasets (matching tier A); the pilot-cost exclusion
rule is not applied. Tier B runs on a second server (taylor), using A's tuning cache copied
from turing at the same commit; tiers A, C and D stay on turing. Run times are not compared
across machines. Decided before any tier B results existed.
Incident: unplanned host reboots on turing (8 Nov 08:52, 09:21) left 4 tier A eval blocks
(NonInvasiveFetalECGThorax2/ERP, r1, b34-37) empty or truncated; detected at reduce time and
recomputed on 28 Nov with identical parameters and seeds. Engine fixed (e7cb5b1: fsync before rename).
