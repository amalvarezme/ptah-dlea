"""One local biplot with SHAP, forecast and reports for the smaller neighbourhood of recent forecasts, chosen because its labels can be read.

PYTHONPATH=../../../src:../evidence-rag-historical python figure_joint.py"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evidence-rag-historical")]
import figure_evidence as fe  # noqa: E402
import generate_figures as gf  # noqa: E402
import study as st  # noqa: E402

from FG_TPL_Benchmark import evidence_biplot as eb  # noqa: E402

W, H, INPUTS = 9.4, 8.2, ["Total", "Youth", "Education", "Participation", "Employment", "Long-term"]


def hollow(group, x, y, s=.07):
    c = fe.GROUPS[group]
    return fe.mark(group, x, y, s).replace(f"fill={c},draw=white,line width=0.25pt", f"fill=white,draw={c},line width=0.8pt")


def main(load=st.load, out=HERE):
    P, said, doc, _ = load("recent", "both")
    phi = np.array([c["shap"] for c in P])
    lab = eb.neighbourhoods(phi, 3).labels_
    g = min((k for k in range(3) if (lab == k).sum() > 5), key=lambda k: (lab == k).sum())
    at = np.flatnonzero(lab == g)
    b = eb.fit(phi[at], doc[at])
    a, r = eb.place(b, phi[at]), eb.place(b, doc[at])
    keep = st.planes(phi[at], doc[at])["joint"]
    every = np.vstack([a, r])
    lo, hi = every.min(0), every.max(0)
    u = min((W - 1.3) / (hi - lo)[0], (H - 1.3) / (hi - lo)[1])  # one scale for both axes: distances stay comparable
    pos = lambda z: (np.asarray(z) - (lo + hi) / 2) * u + [W / 2 - 1.3, H / 2]  # noqa: E731
    T = [r"\begin{tikzpicture}[font=\scriptsize,>=Stealth]", rf"\draw[cGray!60,line width=0.4pt] (0,0) rectangle ({W},{H});"]
    T.append(rf"\node[anchor=south west,font=\footnotesize\bfseries,inner sep=0pt] at (0,{H+.14}) {{(a) Data and reports of each economy in one local biplot}};")
    k6 = len(INPUTS) ** .5
    for t in np.arange(-4, 5, .5):  # calibrated in points of the forecast
        x = pos([(t - b["centre"].sum()) / k6, 0])[0]
        if .1 < x < W - .1:
            T.append(rf"\draw[cGray!25,line width=0.35pt] ({x:.2f},0) -- ({x:.2f},{H});\node[anchor=north] at ({x:.2f},-.03) {{{f'{t:+.1f}' if abs(t) > 1e-9 else 0}}};")
    T.append(rf"\node[anchor=north] at ({W/2},-.38) {{Forecast change in unemployment, sum of the contributions (points)}};")
    boxes = [(*pos(z), .1, .1) for z in every]
    boxes += [(*(pos(p) * (1 - f) + pos(q) * f), .02, .02) for p, q in zip(a, r) for f in np.arange(.1, 1, .1)]
    clash = lambda x, y, w: sum(abs(x - p) < w + q and abs(y - s) < .13 + h for p, s, q, h in boxes) + 9 * (not (w < x < W - w and .15 < y < H - .15))  # noqa: E731

    def label(x, y, t, style, gap=.17):
        w = .068 * len(t) + .04
        spots = [(x + dx * (w + gap * f), y + dy * f) for f in (1, 1.8, 2.8) for dx, dy in ((1, 0), (-1, 0), (0, .26), (0, -.26), (1, .2), (-1, .2), (1, -.2), (-1, -.2))]
        x, y = min(spots, key=lambda q: clash(*q, w))
        boxes.append((x, y, w, .11))
        return rf"\node[{style},inner sep=0.5pt] at ({x:.2f},{y:.2f}) {{{t}}};"

    # only the direction and the relative length of an axis matter, so the axes are drawn beside the points
    late, o, L = [], np.array([W - 2.9, 2.1]), 1.75 / np.linalg.norm(b["axes"], axis=1).max()
    T.append(rf"\node[anchor=south,align=center] at ({W-2.05:.2f},{o[1]+1.75:.2f}) {{Input axes}};")
    tips, y = o + b["axes"] * L, np.inf
    size = np.linalg.norm(b["axes"], axis=1) / np.linalg.norm(b["axes"], axis=1).max()
    for k in (k for k in np.argsort(-tips[:, 1]) if size[k] >= .3):  # names in one column, in the order of the tips
        (s, t), y = tips[k], min(y - .29, tips[k, 1])
        T.append(rf"\draw[->,cDark!75,line width=0.8pt] ({o[0]:.2f},{o[1]:.2f}) -- ({s:.2f},{t:.2f});\node[anchor={'west' if s > o[0] else 'east'},font=\scriptsize\bfseries,inner sep=1pt] at ({s + (.08 if s > o[0] else -.08):.2f},{y:.2f}) {{{INPUTS[k]}}};")
    tiny = ", ".join(INPUTS[k].lower() for k in range(len(INPUTS)) if size[k] < .3)
    for i, p, q in zip(at, a, r):
        (x, y), (s, t) = pos(p), pos(q)
        T.append(rf"\draw[{fe.GROUPS[P[i]['group']]}!55,line width=0.5pt] ({x:.2f},{y:.2f}) -- ({s:.2f},{t:.2f});")
    for i, p, q in zip(at, a, r):
        T += [hollow(P[i]["group"], *pos(q)), fe.mark(P[i]["group"], *pos(p), .085)]
        late.append(label(*pos(p), f"{P[i]['country']} {P[i]['end'] // 4 - 2000}", "text=cDark"))
    T += late
    y = -1.0
    for n, gr in enumerate(dict.fromkeys(P[i]["group"] for i in at)):
        T.append(fe.mark(gr, .15 + 2.6 * n, y, .085) + rf"\node[anchor=west] at ({.25+2.6*n:.2f},{y}) {{{gr}}};")
    T.append(rf"\fill[cDark] (.15,{y-.4}) circle (.09);\node[anchor=west] at (.25,{y-.4}) {{data (SHAP)}};\filldraw[fill=white,draw=cDark,line width=.8pt] (2.75,{y-.4}) circle (.075);\node[anchor=west] at (2.85,{y-.4}) {{what its reports state}};\draw[->,cDark!75,line width=.8pt] (6.0,{y-.4}) -- +(.4,0);\node[anchor=west] at (6.42,{y-.4}) {{input axis}};")
    T.append(rf"\node[anchor=west] at (0,{y-.8}) {{Kept by the plane: forecast 100\%, SHAP {100*keep['shap']:.0f}\%, reports {100*keep['reports']:.0f}\%. Label: economy and origin year.}};")
    T.append(rf"\node[anchor=west] at (0,{y-1.18:.2f}) {{Axes too short to read on the plane: {tiny}.}};")
    # (b) contrast of the two economies of the last origin whose forecasts differ most; the rule was fixed before looking at the pair
    last = [i for i in at if P[i]["end"] == max(P[j]["end"] for j in at)]
    i, j = max(last, key=lambda q: phi[q].sum()), min(last, key=lambda q: phi[q].sum())
    c, X, S, R = eb.contrast(phi, doc, i, j), W + 2.5, 4.2, .82
    A, B = P[i]["country"], P[j]["country"]
    T.append(rf"\node[anchor=south west,font=\footnotesize\bfseries,inner sep=0pt] at ({X-1.7},{H+.14}) {{(b) {A} minus {B}, origin {P[i]['end'] // 4}}};")
    rows = [("Forecast", c["forecast"], c["forecast_from_reports"], "")] + [(v, c["shap"][k], c["reports"][k], f"{said[i, k]} / {said[j, k]}".replace("not_stated", "--")) for k, v in enumerate(INPUTS)]
    top = max(0, *(max(q[1:3]) for q in rows))
    low = min(0, *(min(q[1:3]) for q in rows))
    dx = lambda v: X + .1 + (v - low) / (top - low) * (S - .2)  # noqa: E731
    base = H - .55 - R * (len(rows) - 1) - .55
    step = .5 if top - low > 1 else .2
    for t in np.arange(np.ceil(low / step) * step, top + 1e-9, step):
        T.append(rf"\draw[cGray!{'70' if abs(t) < 1e-9 else '25'},line width=0.4pt] ({dx(t):.2f},{base:.2f}) -- ({dx(t):.2f},{H-.1:.2f});\node[anchor=north] at ({dx(t):.2f},{base:.2f}) {{{f'{t:+.1f}' if abs(t) > 1e-9 else 0}}};")
    T.append(rf"\node[anchor=south] at ({X+S+.95:.2f},{H-.3:.2f}) {{Stated ({A} / {B})}};")
    for n, (v, p, q, words) in enumerate(rows):
        y = H - .55 - R * n
        T.append(rf"\node[anchor=east{',font=' + chr(92) + 'scriptsize' + chr(92) + 'bfseries' if not n else ''}] at ({X-.05:.2f},{y:.2f}) {{{v}}};")
        T.append(rf"\draw[cGray!60,line width=0.7pt] ({dx(p):.2f},{y:.2f}) -- ({dx(q):.2f},{y:.2f});\filldraw[fill=white,draw=cDark,line width=.8pt] ({dx(q):.2f},{y:.2f}) circle (.08);\fill[cDark] ({dx(p):.2f},{y:.2f}) circle (.085);\node at ({X+S+.95:.2f},{y:.2f}) {{{words}}};")
    T.append(rf"\node[anchor=north] at ({X+S/2:.2f},{base-.38:.2f}) {{Difference between economies (points)}};")
    T.append(r"\end{tikzpicture}")
    gf.OUT = gf.ROOT = out
    gf.compile_tikz("fig_joint_biplot", "\n".join(T))
    (out / "fig_joint_biplot.tex").unlink(missing_ok=True)
    print(A, B, {k: np.round(v, 2).tolist() for k, v in c.items()}, P[i]["target"], P[j]["target"], len(at), keep)


if __name__ == "__main__":
    main()
