# B_raw_vs_znorm_all50

Raw against z-normalised series, pairs / triplets from the test split. All 50 datasets.

## scenarios (13 measures)

Spearman correlation of the measure rankings (median across datasets), and the number of measures whose znorm vs raw values differ (paired Wilcoxon, Holm over measures, p < 0.05):

| outcome | n datasets | Spearman | measures that differ |
|---|---|---|---|
| U1 slope | 50 | 0.993 | 0 of 13 |
| U1 rel. dD at M=16 | 50 | 0.984 | 0 of 13 |
| U2 inflation 5% | 50 | 0.989 | 0 of 13 |
| U2 inflation 10% | 50 | 0.995 | 0 of 13 |
| U2 inflation 20% | 50 | 0.984 | 0 of 13 |
| U3 preservation 5% | 50 | 0.996 | 0 of 13 |
| U3 preservation 10% | 50 | 0.978 | 0 of 13 |
| U3 preservation 20% | 50 | 1.000 | 0 of 13 |
| U3 AUC | 50 | 0.984 | 0 of 13 |

KAD1 against Manhattan, LCSS, EDR, MSM, DTW (wins-ties-losses of KAD1, p_Holm), znorm | raw; a verdict is 'better', 'worse' or 'not different' at p_Holm < 0.05:

| outcome | versus | znorm | raw | verdict changes |
|---|---|---|---|---|
| U1 slope | Manhattan | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U1 slope | LCSS | 0-0-50 (p=2.1e-14) | 0-0-50 (p=2.1e-14) | no |
| U1 slope | EDR | 0-0-50 (p=2.1e-14) | 0-0-50 (p=2.1e-14) | no |
| U1 slope | MSM | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U1 slope | DTW | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U1 rel. dD at M=16 | Manhattan | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U1 rel. dD at M=16 | LCSS | 1-0-49 (p=6e-13) | 1-0-49 (p=7.4e-13) | no |
| U1 rel. dD at M=16 | EDR | 0-0-50 (p=2.1e-14) | 0-0-50 (p=2.1e-14) | no |
| U1 rel. dD at M=16 | MSM | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U1 rel. dD at M=16 | DTW | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U2 inflation 5% | Manhattan | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U2 inflation 5% | LCSS | 9-0-41 (p=0.0073) | 9-0-41 (p=0.0078) | no |
| U2 inflation 5% | EDR | 10-0-40 (p=0.012) | 9-0-41 (p=0.0078) | no |
| U2 inflation 5% | MSM | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U2 inflation 5% | DTW | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U2 inflation 10% | Manhattan | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U2 inflation 10% | LCSS | 9-0-41 (p=0.0066) | 9-0-41 (p=0.0084) | no |
| U2 inflation 10% | EDR | 10-0-40 (p=0.012) | 9-0-41 (p=0.0084) | no |
| U2 inflation 10% | MSM | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U2 inflation 10% | DTW | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U2 inflation 20% | Manhattan | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U2 inflation 20% | LCSS | 9-0-41 (p=0.0031) | 9-0-41 (p=0.0024) | no |
| U2 inflation 20% | EDR | 10-0-40 (p=0.0031) | 9-0-41 (p=0.0024) | no |
| U2 inflation 20% | MSM | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U2 inflation 20% | DTW | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U3 preservation 5% | Manhattan | 47-3-0 (p=2.4e-08) | 44-6-0 (p=2.8e-08) | no |
| U3 preservation 5% | LCSS | 0-2-48 (p=1.9e-08) | 1-3-46 (p=2.8e-08) | no |
| U3 preservation 5% | EDR | 0-2-48 (p=1.9e-08) | 0-3-47 (p=2.8e-08) | no |
| U3 preservation 5% | MSM | 47-3-0 (p=2.4e-08) | 47-3-0 (p=2.8e-08) | no |
| U3 preservation 5% | DTW | 47-3-0 (p=2.4e-08) | 47-3-0 (p=2.8e-08) | no |
| U3 preservation 10% | Manhattan | 40-10-0 (p=1.6e-07) | 42-8-0 (p=1.1e-07) | no |
| U3 preservation 10% | LCSS | 0-2-48 (p=1.9e-08) | 0-3-47 (p=2.9e-08) | no |
| U3 preservation 10% | EDR | 0-2-48 (p=1.9e-08) | 0-3-47 (p=2.9e-08) | no |
| U3 preservation 10% | MSM | 41-9-0 (p=1.6e-07) | 43-7-0 (p=1.1e-07) | no |
| U3 preservation 10% | DTW | 42-8-0 (p=1.6e-07) | 43-7-0 (p=1.1e-07) | no |
| U3 preservation 20% | Manhattan | 24-25-1 (p=0.00012) | 27-23-0 (p=5.3e-05) | no |
| U3 preservation 20% | LCSS | 0-4-46 (p=3.8e-08) | 0-4-46 (p=3.8e-08) | no |
| U3 preservation 20% | EDR | 0-3-47 (p=2.8e-08) | 0-3-47 (p=2.9e-08) | no |
| U3 preservation 20% | MSM | 25-24-1 (p=0.00012) | 26-23-1 (p=5.3e-05) | no |
| U3 preservation 20% | DTW | 25-25-0 (p=0.00012) | 27-23-0 (p=5.3e-05) | no |
| U3 AUC | Manhattan | 49-0-1 (p=4.5e-09) | 49-0-1 (p=3.8e-09) | no |
| U3 AUC | LCSS | 1-0-49 (p=4.5e-09) | 1-0-49 (p=3.2e-14) | no |
| U3 AUC | EDR | 0-0-50 (p=2.1e-14) | 0-0-50 (p=2.1e-14) | no |
| U3 AUC | MSM | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| U3 AUC | DTW | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |

## 1-NN benchmark (13 measures)

Spearman correlation of the measure rankings (median across datasets), and the number of measures whose znorm vs raw values differ (paired Wilcoxon, Holm over measures, p < 0.05):

| outcome | n datasets | Spearman | measures that differ |
|---|---|---|---|
| 1-NN clean accuracy | 50 | 0.912 | 0 of 13 |
| 1-NN rel. drop 5% | 50 | 0.978 | 0 of 13 |
| 1-NN rel. drop 10% | 50 | 0.974 | 0 of 13 |
| 1-NN rel. drop 20% | 50 | 0.995 | 0 of 13 |

KAD1 against Manhattan, LCSS, EDR, MSM, DTW (wins-ties-losses of KAD1, p_Holm), znorm | raw; a verdict is 'better', 'worse' or 'not different' at p_Holm < 0.05:

| outcome | versus | znorm | raw | verdict changes |
|---|---|---|---|---|
| 1-NN clean accuracy | Manhattan | 14-13-23 (p=0.19) | 17-11-22 (p=0.44) | no |
| 1-NN clean accuracy | LCSS | 18-1-31 (p=0.074) | 16-3-31 (p=0.093) | no |
| 1-NN clean accuracy | EDR | 17-2-31 (p=0.039) | 17-5-28 (p=0.06) | **yes** |
| 1-NN clean accuracy | MSM | 10-5-35 (p=0.00042) | 12-6-32 (p=0.0011) | no |
| 1-NN clean accuracy | DTW | 10-1-39 (p=1.2e-05) | 8-2-40 (p=1.1e-05) | no |
| 1-NN rel. drop 5% | Manhattan | 25-7-18 (p=0.16) | 23-8-19 (p=0.89) | no |
| 1-NN rel. drop 5% | LCSS | 26-0-24 (p=0.43) | 25-1-24 (p=1) | no |
| 1-NN rel. drop 5% | EDR | 27-2-21 (p=0.43) | 24-3-23 (p=1) | no |
| 1-NN rel. drop 5% | MSM | 33-1-16 (p=0.048) | 30-2-18 (p=0.23) | **yes** |
| 1-NN rel. drop 5% | DTW | 50-0-0 (p=2.1e-14) | 49-1-0 (p=4.3e-14) | no |
| 1-NN rel. drop 10% | Manhattan | 32-3-15 (p=0.025) | 30-4-16 (p=0.069) | **yes** |
| 1-NN rel. drop 10% | LCSS | 27-1-22 (p=0.55) | 29-2-19 (p=0.7) | no |
| 1-NN rel. drop 10% | EDR | 23-2-25 (p=0.76) | 22-3-25 (p=0.88) | no |
| 1-NN rel. drop 10% | MSM | 32-1-17 (p=0.021) | 31-2-17 (p=0.041) | no |
| 1-NN rel. drop 10% | DTW | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
| 1-NN rel. drop 20% | Manhattan | 36-1-13 (p=0.00084) | 35-1-14 (p=0.0024) | no |
| 1-NN rel. drop 20% | LCSS | 34-1-15 (p=0.005) | 34-2-14 (p=0.0024) | no |
| 1-NN rel. drop 20% | EDR | 28-2-20 (p=0.31) | 26-4-20 (p=0.36) | no |
| 1-NN rel. drop 20% | MSM | 38-0-12 (p=0.00016) | 38-0-12 (p=9.4e-05) | no |
| 1-NN rel. drop 20% | DTW | 50-0-0 (p=2.1e-14) | 50-0-0 (p=2.1e-14) | no |
