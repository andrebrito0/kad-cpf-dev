"""Write each table of section6_tables.tex as a CSV file (cell text with the LaTeX markup removed).

    python -m paper.tables_to_csv [--src results/paper/section6_tables.tex] [--out results/paper]
"""
import argparse
import csv
import re
from pathlib import Path

from config import RESULTS_DIR


def strip_texttt(s):
    while "\\texttt{" in s:
        i = s.index("\\texttt{")
        j, depth = i + len("\\texttt{"), 1
        while depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        s = s[:i] + s[i + len("\\texttt{"):j - 1] + s[j:]
    return s


def clean(c):
    c = strip_texttt(c.strip())
    for a, b in (("\\%", "%"), ("\\varepsilon", "eps"), ("$", ""), ("{=}", "="), ("\\_", "_"), ("{", ""), ("}", "")):
        c = c.replace(a, b)
    return re.sub(r"\s+", " ", c).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(RESULTS_DIR / "paper" / "section6_tables.tex"))
    ap.add_argument("--out", default=str(RESULTS_DIR / "paper"))
    a = ap.parse_args()
    text = Path(a.src).read_text()
    for m in re.finditer(r"\\begin\{(table\*?)\}.*?\\end\{\1\}", text, re.S):
        env = m.group(0)
        label = re.search(r"\\label\{([^}]*)\}", env).group(1)
        header = env[env.index("\\toprule") + 8:env.index("\\midrule")]
        body = env[env.index("\\midrule") + 8:env.index("\\bottomrule")]
        rows = [[clean(c) for c in line.strip().rstrip("\\").split("&")] for line in (header + body).splitlines() if "&" in line]
        path = Path(a.out) / (label.replace(":", "_") + ".csv")
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows(rows)
        print("wrote", path)


if __name__ == "__main__":
    main()
