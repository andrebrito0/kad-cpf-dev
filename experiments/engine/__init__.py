"""Task engine for the turing runs (SAP amendment 01).

Same protocol and numbers as experiments/benchmark/benchmark.py, with three changes in how the work is scheduled:
  * the LOOCV and train-vs-test distance matrices are split into row blocks, so one large dataset uses every core;
  * tuned parameters are cached per (dataset, measure, normalisation) and reused by every contamination configuration;
  * every task writes a small result file, so a run resumes at task level.

    python -m experiments.engine.run configs/A_main_znorm.yaml --n-jobs 20
"""
