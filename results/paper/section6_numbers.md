# Section 6: numbers quoted in the text

Primary regime: z-normalised series, pairs and triplets from the test split, 50 datasets. Ranks and Holm corrections are over the 13 measures (ED, Manhattan, DTW, cDTW, MSM, TWE, ERP, LCSS, EDR and KAD1 and KAD2 in both versions, L = 7 and tuned), in the scenarios and in the 1-NN benchmark; the Holm corrections of the comparisons with KAD1 (L = 7) are over 12 measures. KAD1 and KAD2 in the scenario claims are the L = 7 versions; the tuned versions (window L only, equal kernel, diamond support) are marked "tuned".

| Section | Claim | Value |
|---|---|---|
| Data | length range / median of the 50 datasets | 15-500, median 150 |
| Data | datasets shorter than 30 points (L capped) | 3 (Chinatown, ItalyPowerDemand, SmoothSubspace) |
| 6.1 | median slope KAD1 (L7), KAD2 (L7) | 0.32, 0.30 |
| 6.1 | median slope KAD1 / KAD2 (tuned), extra | 0.37, 0.34 |
| 6.1 | KAD1 slope smaller than ED on N of 50 | 46 |
| 6.1 | KAD1 slope smaller than every other lock-step/elastic baseline: min wins, max p_Holm | 49, p=2.1e-14 |
| 6.1 | KAD2 slope smaller than ED and the baselines: min wins over ED+baselines, max p_Holm | 50, p=2.1e-14 |
| 6.1 | KAD1 vs KAD2 slope, p_Holm | 0.65 (wins 21, losses 29) |
| 6.1 | median relative inflation at M=16: KAD1, Manhattan, ERP | 0.10, 0.24, 0.33 |
| 6.1 | median relative inflation at M=16: TWE, MSM | TWE 0.68, MSM 0.70 |
| 6.1 | median relative inflation at M=16: ED, DTW, cDTW | ED 1.23, DTW 2.07, cDTW 2.40 |
| 6.1 | observed/predicted slope KAD1: median, range | median 1.37, range 1.00-1.98; nearest to 1: Meat (1.00), furthest: ShapeletSim (1.98) |
| 6.1 | observed/predicted slope KAD2: median, range | median 0.61, range 0.22-1.00; nearest to 1: Meat (1.00), furthest: ToeSegmentation2 (0.22) |
| 6.1 | KAD1 observed >= predicted in every dataset / KAD2 observed <= predicted in every dataset | 50 of 50 / 50 of 50 |
| 6.1 | smooth datasets Wine, Meat, Adiac: ratios KAD1 / KAD2 | Wine 1.00, Meat 1.00, Adiac 1.02 / Wine 0.99, Meat 1.00, Adiac 0.98 |
| 6.1 | rough datasets ShapeletSim, WordSynonyms, ToeSegmentation2: ratios KAD1 / KAD2 | ShapeletSim 1.98, WordSynonyms 1.56, ToeSegmentation2 1.80 / ShapeletSim 0.25, WordSynonyms 0.28, ToeSegmentation2 0.22 |
| 6.1 | slope of MSM equals 1 in every dataset: max |slope - 1| | 2e-14 |
| 6.1 | slope of ERP equals 1 in every dataset: max |slope - 1| | 2.7e-15 |
| 6.1 | slope of TWE equals 2 in every dataset: max |slope - 2| | 1.1e-14 |
| 6.1 | slope of LCSS equals 0 in every dataset: max |slope - 0| | 6.7e-21 |
| 6.1 | slope of EDR equals 0 in every dataset: max |slope - 0| | 2e-20 |
| 6.2 | Friedman p at eps = 5/10/20 % (inflation) | 2.7e-103, 5.6e-102, 3.5e-100 |
| 6.2 | KAD1 inflates less than Manhattan, ERP, MSM, TWE, ED, DTW, cDTW, KAD2 (L7): min wins over eps, max p_Holm | 50, p=2.1e-14 |
| 6.2 | median inflation at 10 %: KAD1, Manhattan, ERP | 0.75, 1.54, 1.98 |
| 6.2 | ratio of Manhattan / ERP to KAD1 (about half) | 2.0, 2.6 |
| 6.2 | ratio MSM, TWE to KAD1 (a quarter) | 4.3, 4.7 |
| 6.2 | ratio DTW, cDTW to KAD1 (a seventh to a ninth) | 5.6, 9.0 |
| 6.2 | KAD2 inflation lower than Manhattan's on N datasets at eps 5/10/20 % | 19, 30, 40 |
| 6.2 | EDR inflates less than KAD1 at 10 % on N datasets, p_Holm | 40, p=0.012 |
| 6.2 | LCSS inflates less than KAD1 at 10 % on N datasets, p_Holm | 41, p=0.0066 |
| 6.3 | all datasets reached 40 joint triplets; median draws | 50 of 50, median 76 |
| 6.3 | per-measure filter: median AUC KAD1 / EDR (joint -> per-measure) | KAD1 0.49 -> 0.40; EDR 0.92 -> 0.86 |
| 6.3 | median preservation of KAD1 at 5 % and 10 % | 0.78, 0.40 |
| 6.3 | median preservation at 10 %: Manhattan, ERP, KAD2 (L7) | 0.09, 0.04, 0.03 |
| 6.3 | median preservation at 10 %: MSM, TWE, ED, DTW, cDTW (none) | MSM 0.00, TWE 0.00, ED 0.00, DTW 0.00, cDTW-L7 0.00 |
| 6.3 | KAD1 AUC higher than every accumulating measure: min wins, max p_Holm | 49, p=6e-09 |
| 6.3 | median AUC EDR, LCSS | 0.92, 0.91 |
| 6.3 | EDR AUC higher than KAD1's on N datasets, p_Holm | 50, p=2.1e-14 |
| 6.3 | LCSS AUC higher than KAD1's on N datasets, p_Holm | 49, p=6e-09 |
| 6.3 | (extra) KAD1 tuned AUC median and KAD2 tuned | 0.45, 0.19 |
| 6.4 | KAD1 best mean rank on the drop at every eps | 0.05: best=KAD1-L7 (4.4), 0.1: best=KAD1-L7 (4.4), 0.2: best=KAD1-L7 (3.3) |
| 6.4 | KAD1 mean drop (%) at 5/10/20 | 0.1, 0.1, 0.4 |
| 6.4 | vs ED, DTW, cDTW, KAD2: significantly smaller drop at every eps, max p_Holm | 0.023 |
| 6.4 | vs Manhattan, MSM, TWE, ERP, LCSS: not significant at eps<=10 % (min p_Holm over 5/10 %) | 0.12 |
| 6.4 | same, at eps = 20 %: max p_Holm | 0.03 |
| 6.4 | vs EDR: min p_Holm over eps | 0.67 |
| 6.4 | clean accuracy KAD1 / Manhattan, p_Holm | 0.775 / 0.774, p=0.89 |
| 6.4 | KAD1 more accurate than ED and KAD2: max p_Holm | 0.0097 |
| 6.4 | elastic mean clean accuracy range; max p_Holm | 0.815-0.829, p<=0.001 |
| 6.4 | EDR mean clean accuracy, p_Holm | 0.808, p=0.05 |
| 6.4 | LCSS vs KAD1 clean accuracy, p_Holm | 0.081 |
| 6.4 | KAD1 tuning ended in a tie in N of 50 datasets | 33 of 50 |
| 6.4 | fixed windows (2.5 %, 5 %): mean drop at eps=20 % | KAD1-2.5% 0.0 %, KAD1-5% 0.0 % |
| 6.4+ | KAD1 (L=7) and KAD2 (L=7): mean clean accuracy | 0.771, 0.757 (tuned: 0.775, 0.760) |
| 6.4+ | KAD1 (L=7): mean drop (%) at 5/10/20 and best mean rank of the drop at every eps | -0.3, -0.2, 0.0 | best=KAD1-L7, KAD1-L7, KAD1-L7 |
| 6.4+ | KAD1 (L=7) against Manhattan: drop at 5/10/20 (wins-ties-losses, p_Holm) | 25-7-18 (p=0.16); 32-3-15 (p=0.025); 36-1-13 (p=0.00084) |
| 6.4+ | KAD1 (L=7) against LCSS: drop at 5/10/20 (wins-ties-losses, p_Holm) | 26-0-24 (p=0.43); 27-1-22 (p=0.55); 34-1-15 (p=0.005) |
| 6.4+ | KAD1 (L=7) against EDR: drop at 5/10/20 (wins-ties-losses, p_Holm) | 27-2-21 (p=0.43); 23-2-25 (p=0.76); 28-2-20 (p=0.31) |
| 6.4+ | KAD1 (L=7) against MSM: drop at 5/10/20 (wins-ties-losses, p_Holm) | 33-1-16 (p=0.048); 32-1-17 (p=0.021); 38-0-12 (p=0.00016) |
| 6.4+ | KAD1 (L=7) against DTW: drop at 5/10/20 (wins-ties-losses, p_Holm) | 50-0-0 (p=2.1e-14); 50-0-0 (p=2.1e-14); 50-0-0 (p=2.1e-14) |
| 6.4+ | KAD1 (L=7) against KAD1: drop at 5/10/20 (wins-ties-losses, p_Holm) | 23-11-16 (p=0.34); 21-13-16 (p=0.55); 22-12-16 (p=0.31) |
| 6.4+ | clean accuracy: KAD1 (L=7) against Manhattan (wins-ties-losses, p_Holm) | 14-13-23 (p=0.19) |
| 6.4+ | clean accuracy: KAD1 (L=7) against EDR (wins-ties-losses, p_Holm) | 17-2-31 (p=0.039) |
| 6.4+ | clean accuracy: KAD1 (L=7) against LCSS (wins-ties-losses, p_Holm) | 18-1-31 (p=0.074) |
| 6.4+ | clean accuracy: KAD1 (L=7) against KAD1 (wins-ties-losses, p_Holm) | 11-18-21 (p=0.14) |
| Summary | ED -> Manhattan: median inflation at M=16 | 1.23 -> 0.24 |
| Summary | ED -> KAD2 (L7) and Manhattan -> KAD1 (L7), M=16 | 1.23 -> 0.45; 0.24 -> 0.10 |
| Summary | slopes Manhattan -> KAD1 (L7), ED -> KAD2 (L7) | 1.00 -> 0.32; 0.83 -> 0.30 |
