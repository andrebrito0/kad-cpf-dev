"""Gate 1: the block engine reproduces the full-matrix code of benchmark.py exactly, for every measure."""
import numpy as np
import pytest

from experiments.benchmark import benchmark as bm
from experiments.engine import core as C
from measures.measures import MEASURES, resolve_grid

rng = np.random.default_rng(2)
N_TR, N_TE, M = 140, 37, 24


def _data():
    y = rng.integers(0, 3, size=N_TR + N_TE)
    X = rng.normal(size=(N_TR + N_TE, M)) + y[:, None] * 0.3
    X = bm.znorm(X)
    return X[:N_TR], y[:N_TR], X[N_TR:], y[N_TR:]


XTR, YTR, XTE, YTE = _data()


def test_merge_matches_np_argmin():
    for _ in range(200):
        n, k = 7, int(rng.integers(5, 40))
        D = rng.integers(0, 4, size=(n, k)).astype(float)          # many ties
        D[rng.random((n, k)) < 0.05] = np.inf
        D[rng.random((n, k)) < 0.03] = np.nan
        cuts = np.sort(rng.choice(np.arange(1, k), size=min(3, k - 1), replace=False))
        parts = []
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, k]):
            i, v = C.argmin_rows(D[:, a:b])
            parts.append((np.arange(n), i + a, v))
        rng.shuffle(parts)                                         # order must not matter
        assert np.array_equal(C.reduce_candidates(n, parts), np.argmin(D, axis=1))


@pytest.mark.parametrize("measure", C.DEFAULT_MEASURES)
def test_chunked_loocv_and_eval_equal_full(measure):
    spec = MEASURES[measure]
    pw = spec["pairwise"]
    grid = resolve_grid(spec, XTR, M)
    blocks = C.row_blocks(N_TR, 50)                                 # 3 blocks: diagonal and off-diagonal cases
    pairs = [(bi, bj) for bi in range(len(blocks)) for bj in range(bi, len(blocks))]
    accs = []
    for params in grid:
        full = bm.loocv_accuracy(pw(XTR, None, params, M), YTR)
        parts = [C.loocv_block(pw, XTR, params, M, blocks, bi, bj)[:3] for bi, bj in pairs]
        pred = C.reduce_candidates(N_TR, parts)
        acc = float(np.mean(YTR[pred] == YTR))
        assert acc == full, (measure, params)
        accs.append(acc)
    if len(grid) > 1:
        ref = bm.tune_measure(measure, spec, XTR, YTR, M)
        best, best_acc, n_tied = C.select_params(grid, accs, spec.get("tiebreak"))
        assert (best, best_acc, n_tied) == (ref[0], ref[1], ref[3])
        params = best
    else:
        params = grid[0]
    te = bm.contaminate(XTE, 0.1, bm.seeded_rng(0, "unit", 0.1, 0, "test"))
    full_pred = np.argmin(pw(te, XTR, params, M), axis=1)
    eb = C.row_blocks(N_TE, 6)
    parts = []
    for k in range(len(eb)):
        rows, cand = C.eval_block(pw, te, XTR, params, M, eb, k)
        parts.append((rows, cand, np.zeros(len(rows))))
    assert np.array_equal(C.reduce_candidates(N_TE, parts), full_pred)


def test_stratified_subsample():
    cfg = C.Config(name="t", subsample_tuning=["D"], subsample_n=100)
    y = np.repeat([0, 1, 2], [500, 300, 7])
    i1, i2 = C.tuning_indices(cfg, "D", y), C.tuning_indices(cfg, "D", y)
    assert np.array_equal(i1, i2) and len(i1) == 100 and len(np.unique(i1)) == 100
    assert set(np.unique(y[i1])) == {0, 1, 2}
    assert len(C.tuning_indices(cfg, "other", y)) == len(y)


def test_eps_reps_order_matches_benchmark():
    cfg = C.Config(name="t", n_seeds=5, n_seeds_3=["S"])
    assert C.eps_reps(cfg, "X")[:2] == [(0.0, 0), (0.05, 0)]
    assert len(C.eps_reps(cfg, "X")) == 16 and len(C.eps_reps(cfg, "S")) == 10
