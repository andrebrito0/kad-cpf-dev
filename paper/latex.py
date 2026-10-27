"""LaTeX helpers shared by the table modules of Section 6."""


def render(env, caption, label, fmt, header, rows):
    out = [rf"\begin{{{env}}}[!ht]", r"\centering", rf"\caption{{{caption}\label{{{label}}}}}", r"\small",
           rf"\begin{{tabular}}{{{fmt}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}", ""]
    return "\n".join(out)


def tight(t, size, pad):
    """Smaller font and column spacing, so that the wide tables fit the page."""
    return t.replace(r"\small", size + r"\setlength{\tabcolsep}{" + pad + "}", 1)
