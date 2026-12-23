"""Two linked local biplots of the coupled explanation, with the reports as a second point of each economy, and the contrast of two economies.

PYTHONPATH=../../../src:../../../../../paper/scripts python coupled_figure.py     Exploratory figure of L52; it is not in the paper."""
import json

import common as cm
import explain as ex
import methods_figure as mf
import numpy as np
import pieces_read as pr

SIX, YEAR, H4, SIDE, HERE = mf.SIX, 2024, 3, mf.SIDE, mf.HERE
COLOUR = {"level": "cBlue", "last year": "cOrange", "older": "cGray"}


def data():
    d, q = cm.load(), pr.load()
    idx = q.pop("idx")
    c = pr.couplings(q)
    phi = ((c["trees"]["shapley with path"] + c["timexer"]["shapley with both"]) / 2)[..., H4]
    e = ex.load(("trees", "timexer"))
    m = np.isin(e["idx"], idx)
    e = {k: v[m] for k, v in e.items()}
    i, said = ex.with_reports(e, e["phi"][..., H4], "recent", "both")[:2]
    now = e["year"][i] == YEAR
    i, said = i[now], np.array(said)[now]
    doc = np.array([ex.eb.report_vector(s, ex.effects(e, phi[:, :, 1], YEAR)) for s in said])
    return phi[i], e["base"][i][:, H4], e["forecast"][i][:, H4], doc, said, e["country"][i], e["word"][i]


def plane(letter, title, clouds, unit, corner, x):
    P, b, _, short = mf.panel(0, f"({letter}) {title}", clouds, "shapley", SIX, NAMES, mf.width(clouds, "shapley"), corner, unit)
    kept = mf.eb.fidelity(b, clouds["shapley"])["contributions"]
    T = [rf"\begin{{scope}}[shift={{({x},0)}}]", *P]
    if len(clouds) > 1:
        T += [rf"\fill[{c}] ({.15 + s:.2f},-1.0) circle (.085);\node[anchor=west] at ({.25 + s:.2f},-1.0) {{{t}}};" for (c, t), s in zip(mf.READ.values(), (0, 2.6))]
    return [*T, rf"\node[anchor=west] at (0,-1.4) {{Parts kept by the plane: {100*kept:.0f}\%.{' Too short to read: ' + ', '.join(short) + '.' if short else ''}}};", r"\end{scope}"]


def contrast(x):
    part, rows = phi[a] - phi[b], [("Forecast", f[a] - f[b], "cDark"), ("Base", base[a] - base[b], "cDark!45")]
    both = lambda j: all(said[k, j] in ("rise", "fall") and said[k, j] == word[k, j] for k in (a, b))
    lo, hi = min(0, part.min(), f[a] - f[b], base[a] - base[b]), max(0, part.max(), f[a] - f[b], base[a] - base[b])
    px = lambda v: x + 3.3 + (v - lo) / (hi - lo) * 5.4  # noqa: E731
    T, y = [rf"\node[anchor=south west,font=\footnotesize\bfseries,inner sep=0pt] at ({x},{SIDE+.14}) {{(c) {NAMES[a]} minus {NAMES[b]}, part by part}};"], SIDE - .4
    bar = lambda v, c, y, h: rf"\fill[{c}] ({min(px(0), px(v)):.2f},{y-h:.2f}) rectangle ({max(px(0), px(v)):.2f},{y+h:.2f});\node[anchor={'west' if v >= 0 else 'east'},inner sep=2pt] at ({px(v):.2f},{y:.2f}) {{{v:+.2f}}};"  # noqa: E731
    for t, v, c in rows:
        T += [rf"\node[anchor=east,font=\scriptsize\bfseries] at ({x+2.2:.2f},{y:.2f}) {{{t}}};", bar(v, c, y, .13)]
        y -= .62
    for j, t in enumerate(SIX):
        T.append(rf"\node[anchor=east] at ({x+2.2:.2f},{y-.36:.2f}) {{{t}{'$^{*}$' if both(j) else ''}}};")
        for k, p in enumerate(COLOUR):
            T.append(bar(part[j, k], COLOUR[p], y - .36 * k, .11))
        y -= 1.42
    T.append(rf"\draw[cGray!70,line width=0.4pt] ({px(0):.2f},{SIDE-.1}) -- ({px(0):.2f},{y+.15:.2f});")
    T += [rf"\fill[{c}] ({x+.1+s:.2f},-1.0) circle (.085);\node[anchor=west] at ({x+.2+s:.2f},-1.0) {{{t}}};" for (t, c), s in zip((("level", "cBlue"), ("changes of the last year", "cOrange"), ("older changes", "cGray")), (0, 1.5, 5.0))]
    T.append(rf"\node[anchor=west] at ({x},-1.4) {{Points, four quarters ahead, origin {YEAR}Q3. $^{{*}}$ Reports of both state the direction seen in the data.}};")
    return T


if __name__ == "__main__":
    phi, base, f, doc, said, NAMES, word = data()
    NAMES = list(NAMES)
    assert np.allclose(base + phi.sum((1, 2)), f)
    ok = (np.isin(said, ("rise", "fall")) & (said == word)).sum(1) >= 2
    a, b = max(((i, j) for i in np.flatnonzero(ok) for j in np.flatnonzero(ok)), key=lambda p: f[p[0]] - f[p[1]])
    mf.gf.OUT = mf.gf.ROOT = HERE
    mf.READ = {"shapley": ("cOrange", "forecaster"), "reports": ("cGreen", "what the reports state")}
    one = plane("a", "What moved in the last year", {"shapley": phi[:, :, 1], "reports": doc}, "Parts of the last-year changes, sum (points)", (2.2, 9.4), 0)
    mf.READ = {"shapley": ("cBlue", "forecaster")}
    two = plane("b", "Where each economy stands", {"shapley": phi[:, :, 0]}, "Parts of the levels, sum (points)", (2.2, 9.4), SIDE + 1)
    mf.gf.compile_tikz("fig_coupled_biplots", "\n".join([r"\begin{tikzpicture}[font=\scriptsize,>=Stealth]", *one, *two, *contrast(2 * SIDE + 2), r"\end{tikzpicture}"]))
    (HERE / "fig_coupled_biplots.tex").unlink(missing_ok=True)
    A = {m: {r["id"]: r["answer"] for r in map(json.loads, (HERE.parent / f"evidence-rag-recent/{m}.jsonl").read_text().splitlines())} for m in ("claude-opus-5-6",)}["claude-opus-5-6"]
    for k in (a, b):
        print(NAMES[k], "forecast", f[k].round(2), "base", base[k].round(2), "sums by piece", phi[k].sum(0).round(2), dict(zip(SIX, map(str, said[k]))), "data", dict(zip(SIX, map(str, word[k]))))
        print(phi[k].round(2).tolist())
        for v, r in A[f"{NAMES[k]}-{YEAR}"]["variables"].items():
            print("   ", v, r["direction"], "|", r["document"], "|", r["quote"][:260])
