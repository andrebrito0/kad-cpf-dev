# Data

The experiments use 50 univariate datasets of the **UCR Time Series Classification Archive** (2018 release):

- H. A. Dau, A. Bagnall, K. Kamgar, C.-C. M. Yeh, Y. Zhu, S. Gharghabi, C. A. Ratanamahatana, E. Keogh,
  "The UCR Time Series Archive", *IEEE/CAA Journal of Automatica Sinica* 6(6):1293-1305, 2019 (doi:10.1109/JAS.2019.1911747).
- Archive page: <https://www.cs.ucr.edu/~eamonn/time_series_data_2018/>; the same data are hosted for download at <https://timeseriesclassification.com>.

**The data are not included in this repository.** They are distributed by the archive's authors under their own terms (research use,
please cite the paper above); each dataset also has its own original source, listed in the archive's documentation. Download them with

```bash
python -m data.download_ucr                      # the 50 datasets of the paper, about 180 MB on disk
python -m data.download_ucr --names GunPoint     # or a subset
```

Files go to `data/UCRArchive_2018/<name>/` (git-ignored), or to `$KAD_DATA_DIR`. The download uses `aeon.datasets.load_classification`.

| file | content |
|---|---|
| `datasets_scope50.txt` | the 50 dataset names: all equal-length, complete univariate datasets of the archive (as listed in aeon) with at most 500 training series, at most 2000 test series and length at most 500 |
| `dataset_normalisation.csv` | for each of the 50 datasets, the share of series that are already z-normalised (mean within 0.01 of 0 and sample sd within 0.01 of 1); 42 of the 50 are normalised in every series. Produced by `python -m data.dataset_normalisation` |
| `shapes.json` | for each of the 50 datasets, the numbers of training and test series and the series length (used by the supplementary tables) |
| `download_ucr.py` | downloader |
