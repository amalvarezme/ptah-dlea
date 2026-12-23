"""Two linked local biplots of the explanation, with the reasons that reports dated before the forecast document, and the contrast of two economies.

PYTHONPATH=../../../src:../../../../../paper/scripts python documented_figure.py     Exploratory figure of L59; it is not in the paper."""
import json

import common as cm
import explain as ex
import methods_figure as mf
import numpy as np
import pieces_read as pr
import quarters_read as qr

SIX, YEAR, H4, SIDE, HERE = mf.SIX, 2024, 3, mf.SIDE, mf.HERE
COLOUR = {"level": "cBlue", "last year": "cOrange", "older": "cGray"}


def data():
    d, q = cm.load(), qr.load()
    phi, e = qr.value(q)[..., H4], ex.load(("trees", "timexer"))
    m = np.isin(e["idx"], q["idx"])
    e = {k: v[m] for k, v in e.items()}
    rows = json.loads((HERE / "autumn_record.json").read_text())["rows"]
    i = np.flatnonzero(e["year"] == YEAR)
    record = [[r for r in rows if r["case"] == f"{e['country'][k]}-{YEAR}"] for k in i]
    of = lambda r: {"documented": "documented", "opposite": "contradicted", "stable or not": "contradicted"}.get(r["status"], "silent") if r["issued"] <= f"{YEAR}-12" else "silent"  # noqa: E731
    return phi[i], e["base"][i][:, H4], e["forecast"][i][:, H4], np.array([[of(r) for r in c] for c in record]), list(e["country"][i]), record


def plane(title, cloud, unit, corner, x, share=None):
    mf.READ = {"shapley": ("cOrange" if share is not None else "cBlue", "forecaster")}
    span = mf.width({"shapley": cloud}, "shapley")
    P, b, z, short = mf.panel(0, title, {"shapley": cloud}, "shapley", SIX, NAMES, span, corner, unit)
    T, z = [rf"\begin{{scope}}[shift={{({x},0)}}]", *P], z["shapley"]
    if share is not None:
        at = (z - (z.min(0) + z.max(0)) / 2) * (SIDE - 1.2) / span + SIDE / 2
        T += [rf"\filldraw[fill=white,draw=cOrange,line width=0.8pt] ({p:.2f},{r:.2f}) circle (.085);" for (p, r), s in zip(at, share) if not s]
        T += [r"\filldraw[fill=cOrange,draw=cOrange,line width=0.8pt] (.15,-1.0) circle (.085);\node[anchor=west] at (.25,-1.0) {a report documents at least one reason};",
              r"\filldraw[fill=white,draw=cOrange,line width=0.8pt] (7.0,-1.0) circle (.085);\node[anchor=west] at (7.1,-1.0) {none};"]
    kept = mf.eb.fidelity(b, cloud)["contributions"]
    return [*T, rf"\node[anchor=west] at (0,-1.4) {{Parts kept by the plane: {100*kept:.0f}\%.{' Too short to read: ' + ', '.join(short) + '.' if short else ''}}};", r"\end{scope}"]


def contrast(x):
    part = phi[a] - phi[b]
    ends = [0, part.min(), part.max(), f[a] - f[b], base[a] - base[b]]
    lo, hi = min(ends), max(ends)
    px = lambda v: x + 3.1 + (v - lo) / (hi - lo) * 4.6  # noqa: E731
    T, y = [rf"\node[anchor=south west,font=\footnotesize\bfseries,inner sep=0pt] at ({x},{SIDE+.14}) {{(c) {NAMES[a]} minus {NAMES[b]}, part by part}};"], SIDE - .4
    bar = lambda v, c, y, h: rf"\fill[{c}] ({min(px(0), px(v)):.2f},{y-h:.2f}) rectangle ({max(px(0), px(v)):.2f},{y+h:.2f});\node[anchor={'west' if v >= 0 else 'east'},inner sep=2pt] at ({px(v):.2f},{y:.2f}) {{{v:+.2f}}};"  # noqa: E731
    for k, s in ((a, 9.2), (b, 10.2)):
        T.append(rf"\node[font=\scriptsize\bfseries] at ({x+s},{y:.2f}) {{{NAMES[k]}}};")
    for t, v, c in (("Forecast", f[a] - f[b], "cDark"), ("Base", base[a] - base[b], "cDark!45")):
        T += [rf"\node[anchor=east,font=\scriptsize\bfseries] at ({x+2.0:.2f},{y:.2f}) {{{t}}};", bar(v, c, y, .13)]
        y -= .62
    for j, t in enumerate(SIX):
        T.append(rf"\node[anchor=east] at ({x+2.0:.2f},{y-.36:.2f}) {{{t}}};")
        T += [bar(part[j, k], COLOUR[p], y - .36 * k, .11) for k, p in enumerate(COLOUR)]
        for k, s in ((a, 9.2), (b, 10.2)):
            c = rf"({x+s},{y-.36:.2f}) circle (.11)"
            T.append({"documented": rf"\filldraw[fill=cGreen,draw=cGreen] {c};", "contradicted": rf"\filldraw[fill=white,draw=cDark,line width=.8pt] {c};\draw[cDark,line width=.8pt] ({x+s-.08:.2f},{y-.44:.2f}) -- ({x+s+.08:.2f},{y-.28:.2f});",
                      "silent": rf"\draw[cGray,line width=.8pt] ({x+s-.1:.2f},{y-.36:.2f}) -- ({x+s+.1:.2f},{y-.36:.2f});"}[status[k, j]])
        y -= 1.42
    T.append(rf"\draw[cGray!70,line width=0.4pt] ({px(0):.2f},{SIDE-.1}) -- ({px(0):.2f},{y+.15:.2f});")
    T += [rf"\fill[{c}] ({x+.1+s:.2f},-1.0) circle (.085);\node[anchor=west] at ({x+.2+s:.2f},-1.0) {{{t}}};" for (t, c), s in zip((("level", "cBlue"), ("changes of the last year", "cOrange"), ("older changes", "cGray")), (0, 1.5, 5.0))]
    T.append(rf"\filldraw[fill=cGreen,draw=cGreen] ({x+.1},-1.4) circle (.1);\node[anchor=west] at ({x+.2},-1.4) {{a report documents the movement}};")
    T.append(rf"\filldraw[fill=white,draw=cDark,line width=.8pt] ({x+5.1},-1.4) circle (.1);\draw[cDark,line width=.8pt] ({x+5.02},-1.48) -- ({x+5.18},-1.32);\node[anchor=west] at ({x+5.2},-1.4) {{states another}};")
    T.append(rf"\draw[cGray,line width=.8pt] ({x+8.0},-1.4) -- ({x+8.2},-1.4);\node[anchor=west] at ({x+8.2},-1.4) {{none on the period}};")
    return T


if __name__ == "__main__":
    phi, base, f, status, NAMES, record = data()
    assert np.allclose(base + phi.sum((1, 2)), f)
    size = np.abs(phi[:, :, 1])
    share = (size * (status == "documented")).sum(1) / size.sum(1)
    ok = [k for k in range(len(f)) if status[k, 0] == "documented" and record[k][0]["kind"] == "observed"]  # total unemployment, with a movement that had already happened
    a, b = max(((i, j) for i in ok for j in ok), key=lambda p: f[p[0]] - f[p[1]])
    mf.gf.OUT = mf.gf.ROOT = HERE
    one = plane("(a) What moved in the last year", phi[:, :, 1], "Parts of the last-year changes, sum (points)", (2.2, 9.4), 0, (status == "documented").any(1))
    two = plane("(b) Where each economy stands", phi[:, :, 0], "Parts of the levels, sum (points)", (2.2, 2.2), SIDE + 1)
    mf.gf.compile_tikz("fig_documented_biplots", "\n".join([r"\begin{tikzpicture}[font=\scriptsize,>=Stealth]", *one, *two, *contrast(2 * SIDE + 2), r"\end{tikzpicture}"]))
    (HERE / "fig_documented_biplots.tex").unlink(missing_ok=True)
    print("economies with a documented reason", int((status == "documented").any(1).sum()), "of", len(share), "| reasons", {k: int((status == k).sum()) for k in ("documented", "contradicted", "silent")})
    for k in (a, b):
        print(NAMES[k], "forecast", f[k].round(2), "base", base[k].round(2), "documented", share[k].round(2), "\n", phi[k].round(2).tolist())
        for r in record[k]:
            print("   ", {x: r[x] for x in ("input", "status", "stated", "quarters", "kind", "change", "part", "document", "issued", "quote")})
