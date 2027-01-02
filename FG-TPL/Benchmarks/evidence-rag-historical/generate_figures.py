"""Shared colors and the TikZ compiler of the figure programs.

Figures go to paper/Figures of the workspace that holds this repository as implementations/fg-tpl, or to
paper/Figures of this repository when it is cloned alone."""
import pathlib
import subprocess
import sys
import tempfile

B = pathlib.Path(__file__).resolve().parents[1]
REPO = B.parents[1]
ROOT = REPO.parents[1] if REPO.parent.name == "implementations" else REPO
OUT = ROOT / "paper/Figures"


def compile_tikz(stem: str, tex_body: str) -> pathlib.Path:
    doc = r"""\documentclass[tikz,border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb}
\usetikzlibrary{arrows.meta,positioning,shapes.geometric,calc,fit,backgrounds}
\definecolor{cBlue}{HTML}{0072B2}
\definecolor{cOrange}{HTML}{D55E00}
\definecolor{cGreen}{HTML}{009E73}
\definecolor{cPurple}{HTML}{CC79A7}
\definecolor{cSky}{HTML}{56B4E9}
\definecolor{cGold}{HTML}{E69F00}
\definecolor{cDark}{HTML}{2B2B2B}
\definecolor{cGray}{HTML}{7A7A7A}
\definecolor{cLight}{HTML}{F2F4F7}
\begin{document}
""" + tex_body + "\n\\end{document}\n"
    OUT.mkdir(parents=True, exist_ok=True)
    tex_path = OUT / f"{stem}.tex"
    tex_path.write_text(doc, encoding="utf-8")
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={td}", str(tex_path)],
            capture_output=True, text=True
        )
        if r.returncode != 0:
            print(f"ERROR compiling {stem}:\n{r.stdout[-1500:]}\n{r.stderr[-500:]}")
            sys.exit(1)
        pdf_src = pathlib.Path(td) / f"{stem}.pdf"
        pdf_dst = OUT / f"{stem}.pdf"
        pdf_dst.write_bytes(pdf_src.read_bytes())
    print(f"Compiled {pdf_dst.relative_to(ROOT)} ({pdf_dst.stat().st_size} bytes)")
    return OUT / f"{stem}.pdf"
