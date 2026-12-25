"""Two linked local biplots of the explanation, with the reasons that reports dated before the forecast document, and the contrast of two economies.

A document is a sentence about an observed movement (L82); an estimate for the year or a row of a table has its own mark.  The last-year bars carry the
part of each forecaster, and a frame around the mark of the report means that both methods give one sign in both forecasters (L136).  The forecaster reads the 11 inputs of `inputs.py`, arm D (L144).
PYTHONPATH=../../../src:../../../../../paper/scripts python documented_figure.py"""
import json

import inputs as ip
import methods_figure as mf
import numpy as np
import wide as wd

YEAR, H4, SIDE, HERE = 2024, 3, mf.SIDE, mf.HERE
SHOWN = {"total": "Total", "youth": "Youth", "adult": "Adult", "education": "By education", "participation": "Participation", "employment": "Employment", "long_term": "Long-term",
         "composition": "Composition", "job loss": "Job loss", "job finding": "Job finding", "inactivity": "Inactivity"}
INPUTS, STEP = list(SHOWN.values()), .86
COLOUR = {"level": "cBlue", "last year": "cOrange", "older": "cGray"}


def data():
    d, p, names = ip.data("D"), wd.load("D"), wd.layout("D")[0]
    value, sure, _ = wd.marks(p)
    i, order = np.flatnonzero(d["end"][p["idx"]] // 4 == YEAR), [names.index(v) for v in SHOWN]
    who = [str(d["names"][c]) for c in d["country"][p["idx"][i]]]
    rows = {(r["case"], r["input"]): r for f in ("observed.json", "asked.json") for r in json.loads((HERE / f).read_text())["rows"]}
    record = [[rows[f"{c}-{YEAR}", v] for v in SHOWN] for c in who]
    kind = {"documented": "documented", "only an estimate for the year": "expected", "only a row of a table": "expected", "states another movement": "contradicted", "estimate or table that states another": "contradicted"}
    of = lambda r: kind.get(r["class"], "silent") if r["issued"] <= f"{YEAR}-12" else "silent"  # noqa: E731
    take = lambda v: v[i][:, order]  # noqa: E731
    mean = lambda k: (p["trees"][k][i][:, H4] + p["timexer"][k][i][:, H4]) / 2  # noqa: E731
    return take(value)[..., H4], mean("base"), mean("forecast"), np.array([[of(r) for r in c] for c in record]), who, record, {m: take(p[m]["stored"])[:, :, 1, H4] for m in ("trees", "timexer")}, take(sure)[:, :, 1, H4]


def plane(title, cloud, unit, corner, x, share=None):
    mf.READ = {"shapley": ("cOrange" if share is not None else "cBlue", "forecaster")}
    span = mf.width({"shapley": cloud}, "shapley")
    P, b, z, short = mf.panel(0, title, {"shapley": cloud}, "shapley", INPUTS, NAMES, span, corner, unit)
    T, z = [rf"\begin{{scope}}[shift={{({x},0)}}]", *P, rf"\node[rotate=90,anchor=south] at (-.05,{SIDE/2}) {{What sets apart economies with the same sum (points)}};"], z["shapley"]
    if share is not None:
        at = (z - (z.min(0) + z.max(0)) / 2) * (SIDE - 1.2) / span + SIDE / 2
        T += [rf"\filldraw[fill=white,draw=cOrange,line width=0.8pt] ({p:.2f},{r:.2f}) circle (.085);" for (p, r), s in zip(at, share) if not s]
        T += [r"\filldraw[fill=cOrange,draw=cOrange,line width=0.8pt] (.15,-1.0) circle (.085);\node[anchor=west] at (.25,-1.0) {a report saw at least one of the movements};",
              r"\filldraw[fill=white,draw=cOrange,line width=0.8pt] (7.0,-1.0) circle (.085);\node[anchor=west] at (7.1,-1.0) {none};"]
    kept = mf.eb.fidelity(b, cloud)["contributions"]
    return [*T, rf"\node[anchor=north west,text width={SIDE-.2}cm] at (0,-1.2) {{Parts kept by the plane: {100*kept:.0f}\%.{' Too short to read: ' + ', '.join(short) + '.' if short else ''}}};", r"\end{scope}"]


def mark(x, y, m):
    """A triangle for the trees and a square for the transformer."""
    return rf"\fill[cDark] ({x-.06:.2f},{y-.05:.2f}) -- ({x+.06:.2f},{y-.05:.2f}) -- ({x:.2f},{y+.06:.2f}) -- cycle;" if m == "trees" else rf"\filldraw[fill=white,draw=cDark,line width=.5pt] ({x-.05:.2f},{y-.05:.2f}) rectangle ({x+.05:.2f},{y+.05:.2f});"


def contrast(x):
    part = phi[a] - phi[b]
    each = {m: v[a] - v[b] for m, v in member.items()}
    ends = [0, part.min(), part.max(), f[a] - f[b], base[a] - base[b], *(e for v in each.values() for e in v)]
    lo, hi = min(ends), max(ends)
    px = lambda v: x + 3.1 + (v - lo) / (hi - lo) * 4.6  # noqa: E731
    T, y = [rf"\node[anchor=south west,font=\footnotesize\bfseries,inner sep=0pt] at ({x},{SIDE+.14}) {{(c) {NAMES[a]} minus {NAMES[b]}, part by part}};"], SIDE - .4
    bar = lambda v, c, y, h: rf"\fill[{c}] ({min(px(0), px(v)):.2f},{y-h:.2f}) rectangle ({max(px(0), px(v)):.2f},{y+h:.2f});" + (rf"\node[anchor={'west' if v >= 0 else 'east'},inner sep=2pt] at ({px(v):.2f},{y:.2f}) {{{v:+.2f}}};" if abs(v) >= .035 else "")  # noqa: E731
    for k, s in ((a, 9.2), (b, 10.2)):
        T.append(rf"\node[font=\scriptsize\bfseries] at ({x+s},{y:.2f}) {{{NAMES[k]}}};")
    for t, v, c in (("Forecast", f[a] - f[b], "cDark"), ("Base", base[a] - base[b], "cDark!45")):
        T += [rf"\node[anchor=east,font=\scriptsize\bfseries] at ({x+2.0:.2f},{y:.2f}) {{{t}}};", bar(v, c, y, .13)]
        y -= .5
    for j, t in enumerate(INPUTS):
        T.append(rf"\node[anchor=east] at ({x+2.0:.2f},{y-.22:.2f}) {{{t}}};")
        T += [bar(part[j, k], COLOUR[p], y - .22 * k, .085) for k, p in enumerate(COLOUR)]
        T.append(rf"\draw[cDark,line width=.4pt] ({px(each['trees'][j]):.2f},{y-.36:.2f}) -- ({px(each['timexer'][j]):.2f},{y-.36:.2f});")
        T += [mark(px(each[m][j]), y - .36, m) for m in each]
        for k, s in ((a, 9.2), (b, 10.2)):
            c = rf"({x+s},{y-.22:.2f}) circle (.11)"
            T.append({"documented": rf"\filldraw[fill=cGreen,draw=cGreen] {c};", "expected": rf"\filldraw[fill=white,draw=cGreen,line width=1pt] {c};", "contradicted": rf"\filldraw[fill=white,draw=cDark,line width=.8pt] {c};\draw[cDark,line width=.8pt] ({x+s-.08:.2f},{y-.3:.2f}) -- ({x+s+.08:.2f},{y-.14:.2f});",
                      "silent": rf"\draw[cGray,line width=.8pt] ({x+s-.1:.2f},{y-.22:.2f}) -- ({x+s+.1:.2f},{y-.22:.2f});"}[status[k, j]])
            if sure[k, j]:
                T.append(rf"\draw[cOrange,line width=.9pt] ({x+s-.19:.2f},{y-.41:.2f}) rectangle ({x+s+.19:.2f},{y-.03:.2f});")
        y -= STEP
    T.append(rf"\draw[cGray!70,line width=0.4pt] ({px(0):.2f},{SIDE-.1}) -- ({px(0):.2f},{y+.15:.2f});")
    T += [rf"\fill[{c}] ({x+.1+s:.2f},-1.0) circle (.085);\node[anchor=west] at ({x+.2+s:.2f},-1.0) {{{t}}};" for (t, c), s in zip((("level", "cBlue"), ("last year", "cOrange"), ("older changes", "cGray")), (0, 1.4, 3.3))]
    T += [mark(x + 6.2, -1.0, "trees"), rf"\node[anchor=west] at ({x+6.3},-1.0) {{last year, trees}};", mark(x + 9.0, -1.0, "timexer"), rf"\node[anchor=west] at ({x+9.1},-1.0) {{transformer}};"]
    T.append(rf"\filldraw[fill=cGreen,draw=cGreen] ({x+.1},-1.4) circle (.1);\node[anchor=west] at ({x+.2},-1.4) {{a report saw it}};")
    T.append(rf"\filldraw[fill=white,draw=cGreen,line width=1pt] ({x+3.0},-1.4) circle (.1);\node[anchor=west] at ({x+3.1},-1.4) {{estimate or table}};")
    T.append(rf"\filldraw[fill=white,draw=cDark,line width=.8pt] ({x+6.2},-1.4) circle (.1);\draw[cDark,line width=.8pt] ({x+6.12},-1.48) -- ({x+6.28},-1.32);\node[anchor=west] at ({x+6.3},-1.4) {{states another}};")
    T.append(rf"\draw[cGray,line width=.8pt] ({x+8.9},-1.4) -- ({x+9.1},-1.4);\node[anchor=west] at ({x+9.1},-1.4) {{none}};")
    T.append(rf"\draw[cOrange,line width=.9pt] ({x},-1.95) rectangle ({x+.2},-1.75);\node[anchor=west] at ({x+.2},-1.85) {{frame: last-year reason confirmed by both methods in both members}};")
    return T


if __name__ == "__main__":
    phi, base, f, status, NAMES, record, member, sure = data()
    assert np.allclose(base + phi.sum((1, 2)), f)
    size = np.abs(phi[:, :, 1])
    share = (size * (status == "documented")).sum(1) / size.sum(1)
    ok = [k for k in range(len(f)) if status[k, 0] == "documented" and sure[k, 0]]  # total unemployment: a movement that had already happened, and a confirmed sign
    a, b = max(((i, j) for i in ok for j in ok), key=lambda p: f[p[0]] - f[p[1]])
    mf.gf.OUT = mf.gf.ROOT = HERE
    one = plane("(a) What moved in the last year", phi[:, :, 1], "Parts of the last-year changes, sum (points)", (2.2, 9.4), 0, (status == "documented").any(1))
    two = plane("(b) Where each economy stands", phi[:, :, 0], "Parts of the levels, sum (points)", (2.2, 2.2), SIDE + 1.2)
    mf.gf.compile_tikz("fig_documented_biplots", "\n".join([r"\begin{tikzpicture}[font=\scriptsize,>=Stealth]", *one, *two, *contrast(2 * SIDE + 2.2), r"\end{tikzpicture}"]))
    (HERE / "fig_documented_biplots.tex").unlink(missing_ok=True)
    print("economies with a documented reason", int((status == "documented").any(1).sum()), "of", len(share), "| reasons", {k: int((status == k).sum()) for k in ("documented", "expected", "contradicted", "silent")})
    for k in (a, b):
        print(NAMES[k], "forecast", f[k].round(2), "base", base[k].round(2), "documented", share[k].round(2), "\n", phi[k].round(2).tolist())
        for r in record[k]:
            print("   ", {x: r.get(x) for x in ("input", "class", "stated", "quarters", "kind", "change", "part", "document", "issued", "quote")})
