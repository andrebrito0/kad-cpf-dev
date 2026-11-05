"""LaTeX tables (and, for the primary regime, the numbers file) for Section 6 of the paper.

    python -m paper.section6_tables --regime znorm [--out runs/paper]      # section6_tables.tex + section6_numbers.md
    python -m paper.section6_tables --regime raw                            # section6_tables_raw.tex (needs the per-pair raw outputs)

Tables (labels of the manuscript): tab:scenario-single-ratio, tab:scenario-multipoint, tab:scenario-nn (scenarios, test split),
tab:ucr-1nn and tab:ucr-kad1-tests (1-NN accuracy and relative drop under contamination). Median [IQR] across datasets.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paper import paths as P
from paper import section6_stats as S
from paper import s61_single_outlier, s62_multiple_outliers, s63_nn_preservation, s64_classification

OUT = P.OUT
REGIME = {"znorm": dict(P.ZN, extra=None, tex="section6_tables.tex")}
if P.RAW is not None:
    REGIME["raw"] = dict(P.RAW, extra=None, tex="section6_tables_raw.tex")


def tables(sc: S.Scenarios, nn: S.OneNN, regime):
    n = len(sc.names)
    pre = "z-normalised" if regime == "znorm" else "raw (not normalised)"
    t3 = s61_single_outlier.table(sc, n, pre)
    t4 = s62_multiple_outliers.table(sc, n, pre)
    t5 = s63_nn_preservation.table(sc, n, pre)
    t6, t7 = s64_classification.tables(nn, pre)
    return "\n".join([t3, t4, t5, t6, t7])


# ------------------------------------------------------------------------ numbers

def numbers(sc: S.Scenarios, nn: S.OneNN):
    L = []                                       # (section, claim, value)

    def add(sec, claim, value):
        L.append((sec, claim, value))

    def p_fmt(p):
        return f"{p:.2g}"

    fmt = lambda x, d=2: S.nz(f"{x:.{d}f}")
    meta = sc.meta
    lens = meta.length
    add("Data", f"length range / median of the {len(meta)} datasets", f"{lens.min()}-{lens.max()}, median {lens.median():.0f}")
    add("Data", "datasets shorter than 30 points (L capped)", f"{(lens < 30).sum()} ({', '.join(meta.dataset[lens < 30])})")
    k1, k2 = "KAD1-L7", "KAD2-L7"
    acc_set = ["Manhattan", "ERP", k2, "MSM", "ED", "DTW", "cDTW-L7"]     # accumulating measures (TWE dropped)

    # ---- 6.1 to 6.4: one module per experiment
    args = (add, sc, nn, fmt, p_fmt, k1, k2, acc_set)
    s61_single_outlier.claims(*args)
    s62_multiple_outliers.claims(*args)
    s63_nn_preservation.claims(*args)
    s64_classification.claims(*args)

    # ---- 6.5 summary
    i16 = sc.rel[16].median()
    add("Summary", "ED -> Manhattan: median inflation at M=16", f"{fmt(i16['ED'])} -> {fmt(i16['Manhattan'])}")
    add("Summary", "ED -> KAD2 (L7) and Manhattan -> KAD1 (L7), M=16", f"{fmt(i16['ED'])} -> {fmt(i16[k2])}; {fmt(i16['Manhattan'])} -> {fmt(i16['KAD1-L7'])}")
    sm = sc.slope.median()
    add("Summary", "slopes Manhattan -> KAD1 (L7), ED -> KAD2 (L7)", f"{fmt(sm['Manhattan'])} -> {fmt(sm['KAD1-L7'])}; {fmt(sm['ED'])} -> {fmt(sm[k2])}")
    # ---- strawman baselines (pre-specified comparison, SAP amendment 01, section 3): KAD1 against StrawMed / StrawMean
    for name, t, hb in (("U1 slope", sc.slope, False), ("U2 inflation 10 %", sc.infl[0.10], False),
                        ("U3 AUC (joint)", sc.auc["joint"], True)):
        p = S.paired(t, k1, hb)
        add("Strawman", f"KAD1 (L7) vs StrawMed / StrawMean, {name} (wins-ties-losses, p_Holm)",
            "; ".join(f"{m} {int(p.loc[m, 'wins'])}-{int(p.loc[m, 'ties'])}-{int(p.loc[m, 'losses'])} (p={p_fmt(p.loc[m, 'p_holm'])})" for m in S.STRAW))
    return L


def numbers_md(L, n):
    k = len(S.SCEN)
    lines = ["# Section 6: numbers quoted in the text", "",
             "Claims marked v1 come from the v1 manuscript and are to be rewritten with the revised text (SAP amendment 01).", "",
             f"Primary regime: z-normalised series, pairs and triplets from the test split, {n} datasets. Ranks and Holm "
             f"corrections are over the {k} measures (ED, Manhattan, DTW, cDTW, MSM, ERP, LCSS, EDR, StrawMed, StrawMean and KAD1 and KAD2 in both versions, "
             f"L = 7 and tuned), in the scenarios and in the 1-NN benchmark; the Holm corrections of the comparisons with KAD1 (L = 7) are over {k - 1} measures. "
             "KAD1 and KAD2 in the scenario claims are the L = 7 versions; the tuned versions (window L only, equal kernel, diamond support) are marked \"tuned\".", "",
             "| Section | Claim | Value |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in L]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=list(REGIME), default="znorm")
    ap.add_argument("--out", default=str(OUT), help="output folder (default runs/paper)")
    a = ap.parse_args()
    cfg = REGIME[a.regime]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sc = S.Scenarios(cfg["scen"], "test", cfg["norm"])
    nn = S.OneNN(cfg["bench"], cfg["extra"])
    (out / cfg["tex"]).write_text(tables(sc, nn, a.regime))
    print("wrote", out / cfg["tex"])
    if a.regime == "znorm":
        L = numbers(sc, nn)
        (out / "section6_numbers.md").write_text(numbers_md(L, len(sc.names)))
        print("wrote", out / "section6_numbers.md", f"({len(L)} claims)")


if __name__ == "__main__":
    main()
