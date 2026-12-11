"""LaTeX helpers shared by the table modules of Section 6."""


def render(env, caption, label, fmt, header, rows, group=None):
    """group = (first column, number of columns, title): a spanning header above those columns, with a rule below it."""
    out = [rf"\begin{{{env}}}[!ht]", r"\centering", rf"\caption{{{caption}\label{{{label}}}}}", r"\small",
           rf"\begin{{tabular}}{{{fmt}}}", r"\toprule"]
    if group is not None:
        first, span, title = group
        cells = [""] * first + [rf"\multicolumn{{{span}}}{{c}}{{{title}}}"] + [""] * (len(header) - first - span)
        out += [" & ".join(cells) + r" \\", rf"\cmidrule{{{first + 1}-{first + span}}}"]
    out += [" & ".join(header) + r" \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}", ""]
    return "\n".join(out)


def tight(t, size, pad):
    """Smaller font and column spacing, so that the wide tables fit the page."""
    return t.replace(r"\small", size + r"\setlength{\tabcolsep}{" + pad + "}", 1)
