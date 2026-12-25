"""An unrestricted forecaster read by three methods, and the exact sum in two linked local biplots: its own history opened, and the five inputs.

PYTHONPATH=../../../src:../../../../../paper/scripts python methods_figure.py     Exploratory figure of L42; it is not in the paper."""
import sys
from pathlib import Path

import common as cm
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "evidence-rag-historical")]
import exact  # noqa: E402
import figure_evidence as fe  # noqa: E402
import generate_figures as gf  # noqa: E402
import methods_read as mr  # noqa: E402

from FG_TPL_Benchmark import evidence_biplot as eb  # noqa: E402

H, SIDE, YEAR = 3, 11, 2024
SIX = ["Total", "Youth", "Education", "Participation", "Employment", "Long-term"]
EIGHT = ["Level of the total", "Total, last year", "Total, older", *SIX[1:]]
READ = {"shapley": ("cBlue", "Shapley"), "path": ("cOrange", "path (integrated gradients)"), "occlusion": ("cGreen", "occlusion")}


def frame(x0, title):
    return [rf"\draw[cGray!60,line width=0.4pt] ({x0},0) rectangle ({x0+SIDE},{SIDE});", rf"\node[anchor=south west,font=\footnotesize\bfseries,inner sep=0pt] at ({x0},{SIDE+.14}) {{{title}}};"]


def panel(x0, title, clouds, main, names, labels, span, corner, unit, step=None, column=False):
    """`clouds`: vectors of parts by reading; the plane is joint, with the forecast change on the horizontal."""
    b = eb.fit(clouds[main], np.vstack(list(clouds.values())))
    z = {k: eb.place(b, v) for k, v in clouds.items()}
    every = np.vstack(list(z.values()))
    mid, u = (every.min(0) + every.max(0)) / 2, (SIDE - 1.2) / span
    pos = lambda p: (np.asarray(p) - mid) * u + [x0 + SIDE / 2, SIDE / 2]  # noqa: E731
    T, k = frame(x0, title), len(names) ** .5
    along = span * k / 6 ** .5  # the axis is a sum, so its length grows with the number of inputs
    step = step or (.5 if along > 1.5 else .2 if along > .7 else .1)
    for t in np.arange(-30, 31) * step:
        x = pos([(t - b["centre"].sum()) / k, 0])[0]
        if x0 + .1 < x < x0 + SIDE - .1:
            T.append(rf"\draw[cGray!25,line width=0.35pt] ({x:.2f},0) -- ({x:.2f},{SIDE});\node[anchor=north] at ({x:.2f},-.03) {{{f'{t:+.1f}' if abs(t) > 1e-9 else 0}}};")
    T.append(rf"\node[anchor=north] at ({x0+SIDE/2},-.38) {{{unit}}};")
    boxes = [(*pos(p), .12, .12) for p in every] + [(x0 + corner[0], corner[1] + .3 * q, 1.9, .16) for q in range(-5, 6)]
    order, labelled = [m for m in z if m != main] + [main], []
    for i in range(len(labels)):
        q = [pos(z[m][i]) for m in z]
        if len(q) > 1:
            T.append(r"\draw[cGray!80,line width=0.5pt] " + " -- ".join(f"({x:.2f},{y:.2f})" for x, y in q) + " -- cycle;")
    for i, t in enumerate(labels):
        (x, y), w = pos(z[main][i]), .095 * len(t) + .05
        spots = [(x + dx * (w + .16 * f), y + dy * f) for f in (1, 1.7, 2.6, 3.6) for dx, dy in ((1, 0), (-1, 0), (0, .26), (0, -.26), (1, .2), (-1, .2), (1, -.2), (-1, -.2))]
        cost = lambda s: sum(abs(s[0] - p) < w + a and abs(s[1] - q) < .15 + c for p, q, a, c in boxes) + 9 * (not (x0 + w < s[0] < x0 + SIDE - w and .15 < s[1] < SIDE - .15))  # noqa: E731
        if column:  # crowded planes: farther spots all around, never over a point or a name, the nearest first
            away = [(x + np.cos(a) * (w + r), y + np.sin(a) * r) for r in np.arange(.2, 2.6, .12) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
            spots = [*spots[:2], *away]
            free = cost
            cost = lambda s: 10 * free(s) + np.hypot(max(abs(s[0] - x) - w, 0), s[1] - y)  # noqa: E731, B023
        s = min(spots, key=cost)
        boxes.append((*s, w, .11))
        if np.hypot(max(abs(s[0] - x) - w, 0), abs(s[1] - y)) > .3:
            labelled.append(rf"\draw[cGray!60,line width=0.3pt] ({x:.2f},{y:.2f}) -- ({s[0]:.2f},{s[1]:.2f});")
        labelled.append(rf"\node[text=cDark,fill=white,inner sep=0.5pt] at ({s[0]:.2f},{s[1]:.2f}) {{{t}}};")
    T += sorted(labelled, key=lambda q: "node" in q)
    for m in order:
        T += [rf"\filldraw[fill={READ[m][0]},draw=white,line width=0.4pt] ({x:.2f},{y:.2f}) circle (.085);" for x, y in (pos(p) for p in z[m])]
    size = np.linalg.norm(b["axes"], axis=1)
    o, L = np.array([x0 + corner[0], corner[1]]), 1.35 / size.max()
    seen, y = [j for j in np.argsort(-b["axes"][:, 1]) if size[j] > .25 * size.max()], np.inf
    far = o[0] + .35 + max(0, (b["axes"][seen, 0] * L).max())  # one column for the names of the arrows to the right
    for j in seen:
        s, t = o + b["axes"][j] * L
        y = min(y - .27, t)
        side = 1 if s >= o[0] else -1
        if column and side > 0:
            T.append(rf"\draw[cGray!80,line width=0.3pt,densely dotted] ({s:.2f},{t:.2f}) -- ({far+.05:.2f},{y:.2f});")
        T.append(rf"\draw[->,cDark!75,line width=0.8pt] ({o[0]:.2f},{o[1]:.2f}) -- ({s:.2f},{t:.2f});\node[anchor={'west' if side > 0 else 'east'},font=\scriptsize\bfseries,inner sep=1pt] at ({(far if column and side > 0 else s)+side*.07:.2f},{y:.2f}) {{{names[j]}}};")
    short = [names[j].lower() for j in range(len(names)) if j not in seen]
    return T, b, z, short


def width(clouds, main):
    every = np.vstack(list(clouds.values()))
    return 1.08 * np.ptp(eb.place(eb.fit(clouds[main], every), every), axis=0).max()


if __name__ == "__main__":
    d = cm.load()
    idx = mr.stack("trees", "idx")
    tr, tx = mr.unrestricted("trees"), mr.unrestricted("timexer")
    e = exact.load()
    at = {i: k for k, i in enumerate(e["idx"])}
    own = e["phi"][[at[i] for i in idx]][..., H]
    inner = np.mean([mr.stack(f"inside-{n}", "phi") for n in ("tabicl", "timexer", "additive")], 0)[..., H]
    parts = np.column_stack([inner, own[:, 1:]])
    m = np.flatnonzero(d["end"][idx] // 4 == YEAR)
    names = [d["names"][c] for c in d["country"][idx[m]]]
    free = {k: ((tr[k] + tx[k])[..., H] / 2)[m] for k in READ}
    i, j = parts[m].sum(1).argmax(), parts[m].sum(1).argmin()
    X = SIDE + 1
    shown = (("Unrestricted forecaster: three methods, three readings", free, SIX, "Forecast change, sum of the parts (points)", (2.7, 9.2)),
             ("Exact sum: what its own history says", {"shapley": parts[m, :3]}, EIGHT[:3], "Part of the own history (points)", (7.4, 9.2)),
             ("Exact sum: what the five inputs add", {"shapley": parts[m, 3:]}, EIGHT[3:], "Part of the five inputs together (points)", (1.6, 9.2)))

    def draw(letter, title, clouds, axes, unit, corner, x, y):
        P, b, _, short = panel(0, f"({letter}) {title}", clouds, "shapley", axes, names, width(clouds, "shapley"), corner, unit)
        kept = eb.fidelity(b, clouds["shapley"])["contributions"]
        T = [rf"\begin{{scope}}[shift={{({x},{y})}}]", *P, rf"\node[anchor=west] at (0,-1.4) {{Parts kept by the plane: {100*kept:.0f}\%.{' Too short to read: ' + ', '.join(short) + '.' if short else ''}}};"]
        if len(clouds) > 1:
            T += [rf"\fill[{c}] ({.15 + q:.2f},-1.0) circle (.085);\node[anchor=west] at ({.25 + q:.2f},-1.0) {{{t}}};" for (c, t), q in zip(READ.values(), (0, 1.6, 5.9))]
        return [*T, r"\end{scope}"]

    def bars(letter, X, D):
        diff = parts[m][i] - parts[m][j]
        rows = [("Forecast", diff.sum()), *zip(EIGHT, diff)]
        lo, hi = min(0, *(v for _, v in rows)), max(0, *(v for _, v in rows))
        px = lambda v: X + 3.2 + (v - lo) / (hi - lo) * 4.2  # noqa: E731
        T = [rf"\begin{{scope}}[shift={{(0,{D})}}]", rf"\node[anchor=south west,font=\footnotesize\bfseries,inner sep=0pt] at ({X},{SIDE+.14}) {{({letter}) Exact sum: {names[i]} minus {names[j]}, part by part}};"]
        T.append(rf"\draw[cGray!70,line width=0.4pt] ({px(0):.2f},{SIDE-.1}) -- ({px(0):.2f},{SIDE-.1-.8*len(rows):.2f});")
        for n, (t, v) in enumerate(rows):
            y, bold = SIDE - .45 - .8 * n, "" if n else r",font=\scriptsize\bfseries"
            T.append(rf"\node[anchor=east{bold}] at ({X+2.3:.2f},{y:.2f}) {{{t}}};\fill[{'cBlue' if n else 'cDark'}] ({min(px(0),px(v)):.2f},{y-.13:.2f}) rectangle ({max(px(0),px(v)):.2f},{y+.13:.2f});\node[anchor={'west' if v >= 0 else 'east'}] at ({px(v):.2f},{y:.2f}) {{{v:+.2f}}};")
        return [*T, rf"\node[anchor=west] at ({X},{SIDE-.45-.8*len(rows):.2f}) {{Difference between economies, four quarters ahead, origin {YEAR}Q3 (points)}};", r"\end{scope}"]

    gf.OUT = gf.ROOT = HERE
    A, B, C = shown
    down = -SIDE - 3
    for stem, T in (("fig_methods_biplot", [*draw("a", *A, 0, 0), *bars("d", X, 0), *draw("b", *B, 0, down), *draw("c", *C, X, down)]),
                    ("fig_linked_biplots", [*draw("a", *B, 0, 0), *draw("b", *C, X, 0), *bars("c", 2 * X, 0)])):
        gf.compile_tikz(stem, "\n".join([r"\begin{tikzpicture}[font=\scriptsize,>=Stealth]", *T, r"\end{tikzpicture}"]))
        (HERE / f"{stem}.tex").unlink(missing_ok=True)
    print(names[i], names[j], len(m))
