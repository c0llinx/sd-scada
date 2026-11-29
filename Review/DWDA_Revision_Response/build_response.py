#!/usr/bin/env python3
"""Build Response_to_reviews.tex.

Every reviewer comment is copied verbatim from Review/review-comments.txt (via comments.json),
and every revised excerpt is cut directly from ../DWDA_Revision/main.tex between two marker
strings, so quoted passages are identical to the manuscript.  Citations and cross-references
inside excerpts are resolved with the manuscript's own .bbl/.aux numbering.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MS = HERE.parent / "DWDA_Revision"
TEX = (MS / "main.tex").read_text()
AUX = (MS / "main.aux").read_text()
BBL = (MS / "main.bbl").read_text()
COMMENTS = json.loads((HERE / "comments.json").read_text())

CITE_NUM = {k: i + 1 for i, k in enumerate(re.findall(r"\\bibitem\{([^}]*)\}", BBL))}
REF_NUM = {}
for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{(.*?)\}\{", AUX):
    REF_NUM[m.group(1)] = m.group(2).replace("\\mbox  {", "").replace("}", "").strip()
EXCERPTS_USED = []


def cites(keys: str) -> str:
    nums = []
    for k in keys.split(","):
        k = k.strip()
        if k not in CITE_NUM:
            sys.exit(f"unknown citation {k}")
        nums.append(CITE_NUM[k])
    return ", ".join(f"[{n}]" for n in sorted(nums))


def resolve(s: str) -> str:
    s = re.sub(r"\\cite\{([^}]*)\}", lambda m: cites(m.group(1)), s)
    s = re.sub(r"\\label\{(eq:[^}]*)\}", lambda m: f"\\tag{{{REF_NUM[m.group(1)]}}}", s)
    s = re.sub(r"\\label\{[^}]*\}[ \t]*\n?", "", s)

    def ref(m):
        k = m.group(1)
        if k not in REF_NUM:
            sys.exit(f"unknown ref {k}")
        return REF_NUM[k]
    s = re.sub(r"\\ref\{([^}]*)\}", ref, s)
    return s


def balance(s: str) -> str:
    s = s.replace("{\\color{blue}", "{").replace("\\color{blue}", "")
    out, depth = [], 0
    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            out.append(s[i:i + 2])
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            if depth == 0:
                i += 1
                continue
            depth -= 1
        out.append(c)
        i += 1
    return "".join(out) + "}" * depth


def ex(start: str, end: str) -> str:
    """Verbatim manuscript span from `start` up to and including `end`."""
    i = TEX.find(start)
    if i < 0:
        sys.exit(f"excerpt start not found: {start[:70]}")
    j = TEX.find(end, i)
    if j < 0:
        sys.exit(f"excerpt end not found: {end[:70]}")
    span = TEX[i:j + len(end)]
    EXCERPTS_USED.append(span)
    return "\\begin{excerpt}\n" + resolve(balance(span)) + "\n\\end{excerpt}\n"


def table(label_caption_start: str, n_after: int = 0) -> str:
    """Copy a whole table environment of the manuscript (blue), identified by a caption prefix."""
    i = TEX.find(label_caption_start)
    if i < 0:
        sys.exit(f"table not found {label_caption_start}")
    b = TEX.rfind("\\begin{table}", 0, i)
    e = TEX.find("\\end{table}", i) + len("\\end{table}")
    span = TEX[b:e]
    EXCERPTS_USED.append(span)
    num = None
    lab = re.search(r"\\label\{([^}]*)\}", span)
    if lab:
        num = REF_NUM[lab.group(1)]
    span = span.replace("\\begin{table}[htbp]", "\\begin{table}[H]")
    span = span.replace("\\caption{", f"\\caption*{{\\textbf{{Manuscript Table {num}.}} ", 1)
    return resolve(span) + "\n"


def esc(s: str) -> str:
    """Escape a verbatim reviewer comment for LaTeX."""
    rep = {"\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_",
           "{": "\\{", "}": "\\}", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}"}
    s = "".join(rep.get(c, c) for c in s)
    s = s.replace("μ", "$\\mu$").replace("×", "$\\times$").replace("≈", "$\\approx$").replace("Δ", "$\\Delta$")
    s = s.replace("\n", "\\\\\n")
    return s


def point(pid: str, label: str, reply: str, action: str, location: str, excerpts: str = "") -> str:
    return (f"\n%% ---------------- {pid}\n\\point{{{label}}}{{{esc(COMMENTS[pid])}}}\n"
            f"\\reply {reply.strip()}\n\n\\action {action.strip()}\n\\location{{{location.strip()}}}\n{excerpts}")


if __name__ == "__main__":
    from response_content import build  # noqa: E402
    body = build(ex, table, point, resolve, CITE_NUM, REF_NUM)
    pre = (HERE / "preamble.tex").read_text()
    (HERE / "Response_to_reviews.tex").write_text(pre + body)
    (HERE / "excerpts_used.json").write_text(json.dumps(EXCERPTS_USED))
    print("written; excerpts:", len(EXCERPTS_USED))
