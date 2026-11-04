# Data

The experiments use all 128 univariate datasets of the **UCR Time Series Classification Archive** (2018 release):

- H. A. Dau, A. Bagnall, K. Kamgar, C.-C. M. Yeh, Y. Zhu, S. Gharghabi, C. A. Ratanamahatana, E. Keogh,
  "The UCR Time Series Archive", *IEEE/CAA Journal of Automatica Sinica* 6(6):1293-1305, 2019 (doi:10.1109/JAS.2019.1911747).
- Archive page: <https://www.cs.ucr.edu/~eamonn/time_series_data_2018/> (download `UCRArchive_2018.zip`; the password is on that page).

**The data are not included in this repository.** They are distributed by the archive's authors under their own terms (research use,
please cite the paper above); each dataset also has its own original source, listed in the archive's documentation.

| file | content |
|---|---|
| `ucr.py` | loader of the official archive (adjusted version used whenever the archive has one) |
| `prepare_ucr.py` | checks the archive and writes the four files below |
| `datasets_ucr128.txt` | the 128 dataset names (scope128) |
| `shapes_ucr128.json` | n_train, n_test, length, number of classes, adjusted flag per dataset |
| `normalisation_ucr128.csv` | share of series already z-normalised (mean within 0.01 of 0, sample sd within 0.01 of 1) |
| `datasets_ucr128_raw.txt` | datasets not z-normalised in every series: the scope of the raw tier (C) |

## Official archive (scope128, SAP amendment 01)

For the turing runs the data come from the official `UCRArchive_2018.zip` (`.tsv` files), unzipped into `data/` so that
`data/UCRArchive_2018/<name>/<name>_TRAIN.tsv` exists. `data/ucr.py` reads it and uses the archive's adjusted version
(`Missing_value_and_variable_length_datasets_adjusted/`) for every dataset that has one. When that layout is present,
`experiments/benchmark/benchmark.py`, the engine and the scenarios read it; otherwise they fall back to aeon `.ts` files in
the same folder (useful to rerun gate 2 on the data the paper's v1 results came from). `python -m data.prepare_ucr`
checks the archive and writes `datasets_ucr128.txt`, `shapes_ucr128.json`, `normalisation_ucr128.csv` and
`datasets_ucr128_raw.txt` (the raw-tier scope).
