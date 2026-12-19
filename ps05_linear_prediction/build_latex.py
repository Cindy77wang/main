"""LaTeX version of the answers to questions 1-6 (Part I).

Fills the same template as build_report.py, converts it to a standalone LaTeX document with
pandoc, compiles it with pdflatex, and zips the .tex source with its figures (ready for
Overleaf). Output goes to report/latex/.

Run:  .venv/bin/python build_latex.py
"""
from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from datetime import date

import pslib as L
from build_report import REPORT, context, render

OUT = REPORT / "latex"
STEM = "ps05_part1_answers"

PREAMBLE = r"""
\usepackage{newunicodechar}
\newunicodechar{λ}{\ensuremath{\lambda}}
\newunicodechar{Δ}{\ensuremath{\Delta}}
\newunicodechar{−}{\ensuremath{-}}
\newunicodechar{±}{\ensuremath{\pm}}
\newunicodechar{≈}{\ensuremath{\approx}}
\newunicodechar{·}{\ensuremath{\cdot}}
\newunicodechar{²}{\ensuremath{^{2}}}
\usepackage{etoolbox}
\AtBeginEnvironment{longtable}{\footnotesize}
\usepackage{caption}
\captionsetup{font=small,labelfont=bf}
\setlength{\LTpre}{6pt}
\setlength{\LTpost}{10pt}
\renewcommand{\arraystretch}{1.12}
"""


def size_pipe_tables(md: str) -> str:
    """Set each pipe table's separator dashes in proportion to its longest cell per column.

    Pandoc uses those dashes as relative column widths when a table is wider than a line, so
    text-heavy columns get the room they need instead of an equal share.
    """
    lines = md.split("\n")
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and re.match(r"^\|(\s*:?-+:?\s*\|)+\s*$", lines[i + 1]):
            j = i
            block = []
            while j < len(lines) and lines[j].startswith("|"):
                block.append(lines[j])
                j += 1
            rows = [[c.strip() for c in row.strip().strip("|").split("|")] for row in block]
            seps = rows[1]
            body = [r for k, r in enumerate(rows) if k != 1]
            width = [max(len(r[c]) if c < len(r) else 0 for r in body) for c in range(len(seps))]
            new = []
            for c, s in enumerate(seps):
                n = max(3, min(60, width[c]))
                left, right = s.startswith(":"), s.endswith(":")
                new.append((":" if left else "") + "-" * n + (":" if right else ""))
            block[1] = "|" + "|".join(new) + "|"
            out.extend(block)
            i = j
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def to_latex_markdown(md: str) -> str:
    md = md.replace("10<sup>−4</sup>·λ<sub>max</sub>", r"$10^{-4}\lambda_{\max}$")
    md = md.replace("λ<sub>max</sub>", r"$\lambda_{\max}$")
    md = md.replace("Δ(x/x₋₁−1)", r"$\Delta(x_t/x_{t-1}-1)$")
    md = md.replace("](part1/", "](figures/")
    assert "<sub>" not in md and "<sup>" not in md, "HTML left in the LaTeX source"
    return size_pipe_tables(md)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    tpl = (REPORT / "report_template.md").read_text()
    tpl = tpl.split("<!-- PART II -->")[0].replace('<div class="pagebreak"></div>', "").rstrip() + "\n"
    tpl = tpl.replace('subtitle: "Linear prediction, shrinkage, factor models and model selection"',
                      f'subtitle: "Part I: questions 1--6"\ndate: "{date.today():%B %Y}"')
    md = to_latex_markdown(render(tpl, context()))
    src = OUT / f"{STEM}.md"
    src.write_text(md)
    for png in re.findall(r"\]\(figures/([\w.]+)\)", md):
        shutil.copy(L.OUT / "part1" / png, OUT / "figures" / png)
    head = OUT / "preamble.tex"
    head.write_text(PREAMBLE)
    tex = OUT / f"{STEM}.tex"
    subprocess.run(["pandoc", str(src), "-s", "-o", str(tex), "--include-in-header", str(head),
                    "-V", "geometry:margin=1in", "-V", "fontsize=11pt", "-V", "colorlinks=true",
                    "-V", "linkcolor=blue", "-V", "urlcolor=blue"], check=True)
    # The .tex is self-contained: inline the preamble so the zip needs no extra file.
    text = tex.read_text()
    if r"\input{" in text or "preamble.tex" in text:
        raise RuntimeError("unexpected include in generated LaTeX")
    for _ in range(2):  # second pass settles longtable widths and references
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=OUT,
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise SystemExit("pdflatex failed")
    for ext in ["aux", "log", "out", "toc"]:
        (OUT / f"{STEM}.{ext}").unlink(missing_ok=True)
    head.unlink()
    src.unlink()
    with zipfile.ZipFile(OUT / f"{STEM}_latex.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(tex, tex.name)
        for f in sorted((OUT / "figures").iterdir()):
            z.write(f, f"figures/{f.name}")
    print("wrote", tex, OUT / f"{STEM}.pdf", OUT / f"{STEM}_latex.zip")


if __name__ == "__main__":
    main()
