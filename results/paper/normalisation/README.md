# Raw (not normalised) against z-normalised series

The paper analyses z-normalised series. 42 of the 50 datasets are distributed already z-normalised (`data/dataset_normalisation.csv`); the
other 8 (BME, Chinatown, GunPointAgeSpan, GunPointMaleVersusFemale, GunPointOldVersusYoung, PowerCons, SmoothSubspace, UMD) are not.
Everything was therefore also run on the series as distributed, with outliers still scaled by the standard deviation of each series, the parameters of
MSM, TWE, ERP, LCSS and EDR tuned on the raw training series and their grids scaled by the standard deviation of the training set.

| file | content |
|---|---|
| `raw_tables/section6_tables_raw.tex`, `raw_tables/tab_*.csv` | the five tables of Section 6 recomputed on the raw series (same layout and measures as `../section6_tables.tex`) |
| `B_raw_vs_znorm_all50.md`, `B_raw_vs_znorm_notnormalised.md` | the comparison of the two regimes on all 50 datasets and on the 8 not-normalised ones: Spearman correlation of the orderings of the measures, paired Wilcoxon tests of the two regimes (Holm over measures), and KAD1 (L = 7) against Manhattan, LCSS, EDR, MSM and DTW in each regime |
| `B_raw_vs_znorm_*_measures.csv`, `B_raw_vs_znorm_*_kad1_position.csv`, `*_scatter.pdf` | the per-measure medians behind the comparison, the KAD1 comparisons, and scatter plots of the medians |

Regenerate with `python reproduce.py paper` (shipped results only) or `python -m paper.compare`.
