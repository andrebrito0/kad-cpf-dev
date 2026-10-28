# B_raw_vs_znorm_notnormalised

Raw against z-normalised series, pairs / triplets from the test split. The 8 datasets that are not already z-normalised: BME, Chinatown, GunPointAgeSpan, GunPointMaleVersusFemale, GunPointOldVersusYoung, PowerCons, SmoothSubspace, UMD.

## scenarios (13 measures)

Spearman correlation of the measure rankings (median across datasets), and the number of measures whose znorm vs raw values differ (paired Wilcoxon, Holm over measures, p < 0.05):

| outcome | n datasets | Spearman | measures that differ |
|---|---|---|---|
| U1 slope | 8 | 0.967 | 0 of 13 |
| U1 rel. dD at M=16 | 8 | 0.928 | 0 of 13 |
| U2 inflation 5% | 8 | 0.956 | 0 of 13 |
| U2 inflation 10% | 8 | 0.956 | 0 of 13 |
| U2 inflation 20% | 8 | 0.945 | 0 of 13 |
| U3 preservation 5% | 8 | 0.985 | 0 of 13 |
| U3 preservation 10% | 8 | 0.927 | 0 of 13 |
| U3 preservation 20% | 8 | 0.820 | 0 of 13 |
| U3 AUC | 8 | 0.982 | 0 of 13 |

KAD1 against Manhattan, LCSS, EDR, MSM, DTW (wins-ties-losses of KAD1, p_Holm), znorm | raw; a verdict is 'better', 'worse' or 'not different' at p_Holm < 0.05:

| outcome | versus | znorm | raw | verdict changes |
|---|---|---|---|---|
| U1 slope | Manhattan | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U1 slope | LCSS | 0-0-8 (p=0.094) | 0-0-8 (p=0.094) | no |
| U1 slope | EDR | 0-0-8 (p=0.094) | 0-0-8 (p=0.094) | no |
| U1 slope | MSM | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U1 slope | DTW | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U1 rel. dD at M=16 | Manhattan | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U1 rel. dD at M=16 | LCSS | 0-0-8 (p=0.094) | 0-0-8 (p=0.094) | no |
| U1 rel. dD at M=16 | EDR | 0-0-8 (p=0.094) | 0-0-8 (p=0.094) | no |
| U1 rel. dD at M=16 | MSM | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U1 rel. dD at M=16 | DTW | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U2 inflation 5% | Manhattan | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U2 inflation 5% | LCSS | 0-0-8 (p=0.094) | 0-0-8 (p=0.094) | no |
| U2 inflation 5% | EDR | 1-0-7 (p=0.3) | 0-0-8 (p=0.094) | no |
| U2 inflation 5% | MSM | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U2 inflation 5% | DTW | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U2 inflation 10% | Manhattan | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U2 inflation 10% | LCSS | 0-0-8 (p=0.094) | 0-0-8 (p=0.094) | no |
| U2 inflation 10% | EDR | 1-0-7 (p=0.3) | 0-0-8 (p=0.094) | no |
| U2 inflation 10% | MSM | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U2 inflation 10% | DTW | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U2 inflation 20% | Manhattan | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U2 inflation 20% | LCSS | 0-0-8 (p=0.094) | 0-0-8 (p=0.094) | no |
| U2 inflation 20% | EDR | 1-0-7 (p=0.22) | 0-0-8 (p=0.094) | no |
| U2 inflation 20% | MSM | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U2 inflation 20% | DTW | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U3 preservation 5% | Manhattan | 8-0-0 (p=0.094) | 5-3-0 (p=0.25) | no |
| U3 preservation 5% | LCSS | 0-0-8 (p=0.094) | 1-1-6 (p=0.25) | no |
| U3 preservation 5% | EDR | 0-1-7 (p=0.094) | 0-2-6 (p=0.16) | no |
| U3 preservation 5% | MSM | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U3 preservation 5% | DTW | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U3 preservation 10% | Manhattan | 6-2-0 (p=0.16) | 8-0-0 (p=0.094) | no |
| U3 preservation 10% | LCSS | 0-0-8 (p=0.094) | 0-1-7 (p=0.094) | no |
| U3 preservation 10% | EDR | 0-0-8 (p=0.094) | 0-1-7 (p=0.094) | no |
| U3 preservation 10% | MSM | 6-2-0 (p=0.16) | 8-0-0 (p=0.094) | no |
| U3 preservation 10% | DTW | 7-1-0 (p=0.16) | 8-0-0 (p=0.094) | no |
| U3 preservation 20% | Manhattan | 4-3-1 (p=0.62) | 7-1-0 (p=0.16) | no |
| U3 preservation 20% | LCSS | 0-0-8 (p=0.094) | 0-0-8 (p=0.094) | no |
| U3 preservation 20% | EDR | 0-0-8 (p=0.094) | 0-0-8 (p=0.094) | no |
| U3 preservation 20% | MSM | 5-2-1 (p=0.62) | 6-1-1 (p=0.16) | no |
| U3 preservation 20% | DTW | 5-3-0 (p=0.62) | 7-1-0 (p=0.16) | no |
| U3 AUC | Manhattan | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U3 AUC | LCSS | 0-0-8 (p=0.094) | 0-0-8 (p=0.094) | no |
| U3 AUC | EDR | 0-0-8 (p=0.094) | 0-0-8 (p=0.094) | no |
| U3 AUC | MSM | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| U3 AUC | DTW | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |

## 1-NN benchmark (13 measures)

Spearman correlation of the measure rankings (median across datasets), and the number of measures whose znorm vs raw values differ (paired Wilcoxon, Holm over measures, p < 0.05):

| outcome | n datasets | Spearman | measures that differ |
|---|---|---|---|
| 1-NN clean accuracy | 8 | 0.615 | 0 of 13 |
| 1-NN rel. drop 5% | 8 | 0.396 | 0 of 13 |
| 1-NN rel. drop 10% | 8 | 0.786 | 0 of 13 |
| 1-NN rel. drop 20% | 8 | 0.795 | 0 of 13 |

KAD1 against Manhattan, LCSS, EDR, MSM, DTW (wins-ties-losses of KAD1, p_Holm), znorm | raw; a verdict is 'better', 'worse' or 'not different' at p_Holm < 0.05:

| outcome | versus | znorm | raw | verdict changes |
|---|---|---|---|---|
| 1-NN clean accuracy | Manhattan | 0-3-5 (p=0.56) | 3-1-4 (p=1) | no |
| 1-NN clean accuracy | LCSS | 4-0-4 (p=1) | 2-2-4 (p=1) | no |
| 1-NN clean accuracy | EDR | 3-0-5 (p=1) | 3-3-2 (p=1) | no |
| 1-NN clean accuracy | MSM | 1-1-6 (p=0.62) | 3-2-3 (p=1) | no |
| 1-NN clean accuracy | DTW | 4-0-4 (p=1) | 2-1-5 (p=1) | no |
| 1-NN rel. drop 5% | Manhattan | 5-0-3 (p=0.88) | 3-1-4 (p=1) | no |
| 1-NN rel. drop 5% | LCSS | 4-0-4 (p=1) | 3-1-4 (p=1) | no |
| 1-NN rel. drop 5% | EDR | 5-0-3 (p=1) | 2-1-5 (p=1) | no |
| 1-NN rel. drop 5% | MSM | 6-0-2 (p=0.49) | 3-1-4 (p=1) | no |
| 1-NN rel. drop 5% | DTW | 8-0-0 (p=0.094) | 7-1-0 (p=0.19) | no |
| 1-NN rel. drop 10% | Manhattan | 6-0-2 (p=0.55) | 4-1-3 (p=1) | no |
| 1-NN rel. drop 10% | LCSS | 3-0-5 (p=1) | 5-1-2 (p=1) | no |
| 1-NN rel. drop 10% | EDR | 3-0-5 (p=1) | 2-1-5 (p=1) | no |
| 1-NN rel. drop 10% | MSM | 6-0-2 (p=0.44) | 5-1-2 (p=0.88) | no |
| 1-NN rel. drop 10% | DTW | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
| 1-NN rel. drop 20% | Manhattan | 5-1-2 (p=0.33) | 4-1-3 (p=1) | no |
| 1-NN rel. drop 20% | LCSS | 6-0-2 (p=1) | 6-1-1 (p=0.94) | no |
| 1-NN rel. drop 20% | EDR | 4-0-4 (p=1) | 2-2-4 (p=1) | no |
| 1-NN rel. drop 20% | MSM | 6-0-2 (p=0.33) | 6-0-2 (p=0.35) | no |
| 1-NN rel. drop 20% | DTW | 8-0-0 (p=0.094) | 8-0-0 (p=0.094) | no |
