"""The economies of one origin in four groups, by the sign of their level parts and of their last-year parts (L186), followed through two local biplots, and every part in a heat map,
and the contrast of two pairs of economies: a favourable one and an ordinary one, chosen by the rule of L171.

A document is a sentence about an observed movement (L82); an estimate for the year or a row of a table has its own mark.  The last-year bars carry the
part of each forecaster, and a frame around the mark of the report means that both methods give one sign in both forecasters (L136).  The forecaster reads the 13 inputs of `inputs.py`, arm D (L286); no report was read for GDP and consumer prices, marked n/r.
PYTHONPATH=../../../src:../../../../../paper/scripts python documented_figure.py"""
import json

import inputs as ip
import methods_figure as mf
import numpy as np
import wide as wd

mf.SIDE = 8.4  # the figure is printed almost at its size
YEAR, H4, SIDE, HERE = 2024, 3, mf.SIDE, mf.HERE
WEAK = .5  # an arrow whose reading correlates less than this with the part is dashed
SHOWN = {"total": "Total", "youth": "Youth", "adult": "Adult", "education": "By education", "participation": "Participation", "employment": "Employment", "long_term": "Long-term",
         "composition": "Composition", "job loss": "Job loss", "job finding": "Job finding", "inactivity": "Inactivity", "output": "GDP", "prices": "Prices",
         "expected growth": "Expected growth", "sentiment": "Sentiment", "vacancies": "Vacancies", "protection": "Protection", "union density": "Union density", "self-employment": "Self-employed"}
num = lambda v: f"{round(v, 9) + 0:g}".replace("-", "$-$")  # noqa: E731
INPUTS, STEP = list(SHOWN.values()), .74
COLOUR = {"level": "cBlue", "last year": "cOrange", "older": "cGray"}
GROUPS = (("Both raise", "gBoth", "o"), ("Level raises, last year lowers", "gLevel", "s"), ("Level lowers, last year raises", "gYear", "t"), ("Both lower", "gNone", "d"))
INKS = r"\definecolor{gBoth}{HTML}{009E73}\definecolor{gLevel}{HTML}{7B4FA3}\definecolor{gYear}{HTML}{B8860B}\definecolor{gNone}{HTML}{C8102E}"


def row(rows, c, v):
    """The reading of the report of economy `c` on input `v`, or that no report was asked about it."""
    return {"case": f"{c}-{YEAR}", "input": v, "class": "not read", "issued": None} if v in wd.UNREAD else rows[f"{c}-{YEAR}", v]


def status(r):
    """What the figure marks: only a report issued by December counts."""
    kind = {"documented": "documented", "only an estimate for the year": "expected", "only a row of a table": "expected", "states another movement": "contradicted", "estimate or table that states another": "contradicted"}
    if r["class"] == "not read":
        return "not read"
    return kind.get(r["class"], "silent") if r["issued"] <= f"{YEAR}-12" else "silent"


def data():
    d, p, names = ip.data("D"), wd.load("D"), wd.layout("D")[0]
    value, sure, _ = wd.marks(p)
    i, order = np.flatnonzero(d["end"][p["idx"]] // 4 == YEAR), [names.index(v) for v in SHOWN]
    who = [str(d["names"][c]) for c in d["country"][p["idx"][i]]]
    rows = {(r["case"], r["input"]): r for part in wd.answers() for r in part}
    record = [[row(rows, c, v) for v in SHOWN] for c in who]
    take = lambda v: v[i][:, order]  # noqa: E731
    mean = lambda k: (p["trees"][k][i][:, H4] + p["timexer"][k][i][:, H4]) / 2  # noqa: E731
    return take(value)[..., H4], mean("base"), mean("forecast"), np.array([[status(r) for r in c] for c in record]), who, record, {m: take(p[m]["stored"])[:, :, 1, H4] for m in ("trees", "timexer")}, take(sure)[:, :, 1, H4]


def grouped(phi):
    """Group of each economy: the sign of the sum of its level parts and of its last-year parts."""
    level, year = phi[:, :, 0].sum(1) > 0, phi[:, :, 1].sum(1) > 0
    return np.where(level, np.where(year, 0, 1), np.where(year, 2, 3))


def sign(x, y, g, seen=False, r=.1):
    """An economy: colour and shape give its group, and a dark outline a report that saw one of its movements."""
    c, m = GROUPS[g][1:]
    line = "cDark,line width=1pt" if seen else "white,line width=.4pt"
    shape = {"o": rf"({x:.2f},{y:.2f}) circle ({r})", "s": rf"({x-r*.9:.2f},{y-r*.9:.2f}) rectangle ({x+r*.9:.2f},{y+r*.9:.2f})", "t": rf"({x-r*1.2:.2f},{y-r:.2f}) -- ({x+r*1.2:.2f},{y-r:.2f}) -- ({x:.2f},{y+r*1.25:.2f}) -- cycle",
             "d": rf"({x-r*1.25:.2f},{y:.2f}) -- ({x:.2f},{y+r*1.25:.2f}) -- ({x+r*1.25:.2f},{y:.2f}) -- ({x:.2f},{y-r*1.25:.2f}) -- cycle"}[m]
    return rf"\filldraw[fill={c},draw={line}] {shape};"


def labels(at, w, h, busy=()):
    """A name beside each point, the nearest place that touches neither a point nor a name."""
    boxes, T = [*((x, y, .12, .12) for x, y in at), *busy], []
    for (x, y), t in zip(at, NAMES):
        half = .095 * len(t) + .05
        spots = [(x + s * (half + .14), y) for s in (1, -1)] + [(x + np.cos(v) * (half + d), y + np.sin(v) * d) for d in np.arange(.2, 2.4, .1) for v in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
        cost = lambda s: 10 * (sum(abs(s[0] - p) < half + a and abs(s[1] - q) < .13 + b for p, q, a, b in boxes) + 9 * (not (half < s[0] < w - half and .15 < s[1] < h - .15))) + np.hypot(max(abs(s[0] - x) - half, 0), s[1] - y)  # noqa: E731, B023
        s = min(spots, key=cost)
        boxes.append((*s, half, .11))
        if np.hypot(max(abs(s[0] - x) - half, 0), s[1] - y) > .3:
            T.insert(0, rf"\draw[cGray!70,line width=.3pt] ({x:.2f},{y:.2f}) -- ({s[0]:.2f},{s[1]:.2f});")
        T.append(rf"\node[text=cDark,inner sep=.5pt] at ({s[0]:.2f},{s[1]:.2f}) {{{t}}};")
    return T


def title(t, y, x=0):
    return rf"\node[anchor=south west,font=\footnotesize\bfseries,inner sep=0pt] at ({x},{y+.14}) {{{t}}};"


def quadrants(h):
    """(a) The two sums of each economy, read without error, and the four groups that their signs make."""
    v = np.column_stack([phi[:, :, 0].sum(1), phi[:, :, 1].sum(1)])
    lo, hi = v.min(0) - (.08, .09), v.max(0) + (.10, .13)
    X, Y = lambda a: (a - lo[0]) / (hi[0] - lo[0]) * SIDE, lambda a: (a - lo[1]) / (hi[1] - lo[1]) * h  # noqa: E731
    corner = {0: (X(0), Y(0), SIDE, h), 1: (X(0), 0, SIDE, Y(0)), 2: (0, Y(0), X(0), h), 3: (0, 0, X(0), Y(0))}
    T = [title("(a) Four groups of economies", h)]
    T += [rf"\fill[{GROUPS[g][1]}!10] ({a:.2f},{b:.2f}) rectangle ({c:.2f},{d:.2f});" for g, (a, b, c, d) in corner.items()]
    for t in np.arange(-6, 7) * .2:
        T += [rf"\node[anchor=north] at ({X(t):.2f},-.03) {{{num(t)}}};"] * bool(0 < X(t) < SIDE) + [rf"\node[anchor=east] at (-.03,{Y(t):.2f}) {{{num(t)}}};"] * bool(0 < Y(t) < h)
    T += [rf"\draw[cDark!60,line width=.5pt] ({X(0):.2f},0) -- ({X(0):.2f},{h}) (0,{Y(0):.2f}) -- ({SIDE},{Y(0):.2f});", rf"\draw[cGray!60,line width=.4pt] (0,0) rectangle ({SIDE},{h});"]
    busy = []
    for g, (a, b, c, d) in corner.items():
        up, left = g in (0, 2), g in (2, 3)
        x, y = (a + .1 if left else c - .1), (d - .2 if up else b + .2)
        T.append(rf"\node[anchor={'west' if left else 'east'},font=\scriptsize\bfseries,text=cDark,inner sep=0pt] at ({x:.2f},{y:.2f}) {{{GROUPS[g][0]}}};")
        busy.append((x + (1 if left else -1) * .085 * len(GROUPS[g][0]), y, .085 * len(GROUPS[g][0]), .14))
    at = np.column_stack([X(v[:, 0]), Y(v[:, 1])])
    T += [*labels(at, SIDE, h, busy), *(sign(x, y, g, s) for (x, y), g, s in zip(at, group, seen))]
    return [*T, rf"\node[anchor=north] at ({SIDE/2},-.36) {{Parts of the levels, sum (points)}};", rf"\node[rotate=90,anchor=south] at (-.62,{h/2}) {{Parts of the last-year changes, sum (points)}};"]


def carried(x0, h):
    """(b) What carries each group: the mean parts of its economies, by input."""
    each, left = np.array([phi[group == g][:, :, :2].mean(0) for g in range(4)]), 1.75
    wide, row = (SIDE - left) / 4, (h - 1.15) / len(INPUTS)
    u = (wide / 2 - .12) / np.abs(each).max()
    T = [title("(b) What carries each group", h)]
    for g, (name, c, _) in enumerate(GROUPS):
        x = left + wide * (g + .5)
        T += [rf"\fill[{c}!10] ({x-wide/2+.03:.2f},0) rectangle ({x+wide/2-.03:.2f},{h});", sign(x, h - .22, g),
              rf"\node[align=center,font=\tiny\bfseries,inner sep=0pt] at ({x:.2f},{h-.65:.2f}) {{{name.replace(', ', r',\\').replace('last year ', r'last year\\')}}};", rf"\draw[cDark!60,line width=.4pt] ({x:.2f},0) -- ({x:.2f},{h-1.0:.2f});"]
        for j in range(len(INPUTS)):
            y = h - 1.1 - row * (j + .5)
            for k, p in enumerate(("level", "last year")):
                v = each[g, j, k]
                T.append(rf"\fill[{COLOUR[p]}] ({x+min(0, v*u):.3f},{y+(.02 if not k else -.16):.3f}) rectangle ({x+max(0, v*u):.3f},{y+(.16 if not k else -.02):.3f});")
    T += [rf"\node[anchor=east] at ({left-.05},{h-1.1-row*(j+.5):.2f}) {{{t}}};" for j, t in enumerate(INPUTS)]
    a = left + wide / 2 - .1 * u
    T += [rf"\fill[cBlue] ({left},-.3) rectangle ({left+.25},-.18);\node[anchor=west] at ({left+.28},-.24) {{level}};\fill[cOrange] ({left+1.2},-.3) rectangle ({left+1.45},-.18);\node[anchor=west] at ({left+1.48},-.24) {{last year}};",
          rf"\draw[cDark,line width=.7pt] ({left+3.4},-.24) -- ({left+3.4+.2*u:.2f},-.24);\node[anchor=west] at ({left+3.45+.2*u:.2f},-.24) {{0.2 points}};"]
    return [rf"\begin{{scope}}[shift={{({x0},0)}}]", *T, r"\end{scope}"]


def local_map(name, v, x0):
    """A local biplot: the 480 cases by their parts, their clusters, and at the centre of each cluster the arrows of its leading inputs."""
    z, lab, now = np.array(v["layout"]), np.array(v["cluster"]), [k for k, y in enumerate(MAPS["year"]) if y == YEAR]
    lo, u = (z.min(0) + z.max(0)) / 2, (SIDE - .7) / np.ptp(z, axis=0)
    at = (z - lo) * u + SIDE / 2
    here = at[[next(k for k in now if MAPS["economy"][k] == n) for n in NAMES]]
    T = [title(name, SIDE), rf"\begin{{scope}}\clip (0,0) rectangle ({SIDE},{SIDE});"]
    from scipy.spatial import ConvexHull
    for c in range(lab.max() + 1):
        q = at[lab == c]
        q = q[ConvexHull(q).vertices]
        way = " -- ".join(f"({a:.2f},{b:.2f})" for a, b in q)
        T.append(rf"\filldraw[fill=cGray!{(7, 13, 20, 26, 32, 38)[c]},draw=white,line width=1.2pt,rounded corners=3pt] {way} -- cycle;")
    T += [rf"\fill[cGray!60] ({a:.2f},{b:.2f}) circle (.032);" for k, (a, b) in enumerate(at) if k not in now]
    T += [r"\end{scope}", rf"\draw[cGray!60,line width=.4pt] (0,0) rectangle ({SIDE},{SIDE});"]
    span = max(np.hypot(*(np.array(a["to"]) * u)) for b in v["biplots"] for a in b["arrows"])
    halo, drawn, busy, tips = [], [], [], []
    for c, b in enumerate(v["biplots"]):
        o = (np.array(b["centre"]) - lo) * u + SIDE / 2
        back = -sum(np.array(a["to"]) * u / np.hypot(*(np.array(a["to"]) * u)) for a in b["arrows"])
        badge = o + back / np.hypot(*back) * .34  # the letter stands beside the centre, away from the arrows
        busy.append((*badge, .22, .22))
        for a in b["arrows"]:
            w = np.array(a["to"]) * u
            e = o + w / np.hypot(*w) * max(2.0 * np.hypot(*w) / span, .8)
            weak = a["read"] < WEAK
            halo.append(rf"\draw[white,line width=2.6pt] ({o[0]:.2f},{o[1]:.2f}) -- ({e[0]:.2f},{e[1]:.2f});")
            drawn.append(rf"\draw[->,cDark,line width=1.1pt{',densely dashed' if weak else ''}] ({o[0]:.2f},{o[1]:.2f}) -- ({e[0]:.2f},{e[1]:.2f});")
            busy += [(*(o + (e - o) * t), .05, .05) for t in np.linspace(.1, 1, 12)]
            tips.append((e, (e - o) / np.hypot(*(e - o)), a["input"]))
        drawn.append(rf"\fill[cDark] ({o[0]:.2f},{o[1]:.2f}) circle (.06);\filldraw[fill=white,draw=cDark,line width=.8pt] ({badge[0]:.2f},{badge[1]:.2f}) circle (.19);\node[font=\scriptsize\bfseries,inner sep=0pt] at ({badge[0]:.2f},{badge[1]:.2f}) {{{'ABCDEF'[c]}}};")
    taken, words = [(*q, .12, .12) for q in here], []
    for e, d, t in tips:
        half, best = .1 * len(t) + .04, None
        for r in np.arange(.14, 1.5, .08):
            for turn in np.linspace(-1.5, 1.5, 13):
                q = np.array([d[0] * np.cos(turn) - d[1] * np.sin(turn), d[0] * np.sin(turn) + d[1] * np.cos(turn)])
                s = e + q * r + [q[0] * half, 0]
                hit = sum(abs(s[0] - a) < half + w and abs(s[1] - b) < .14 + h for a, b, w, h in [*taken, *busy]) + 9 * (not (half < s[0] < SIDE - half and .17 < s[1] < SIDE - .17))
                if best is None or 10 * hit + r + .15 * abs(turn) < best[0]:
                    best = (10 * hit + r + .15 * abs(turn), s)
        s = best[1]
        taken.append((*s, half, .14))
        words.append(rf"\node[text=cDark,font=\scriptsize\bfseries,fill=white,fill opacity=.8,text opacity=1,inner sep=.8pt] at ({s[0]:.2f},{s[1]:.2f}) {{{t}}};")
    T += [*labels(here, SIDE, SIDE, [*busy, *taken]), *halo, *drawn, *(sign(*q, g, s) for q, g, s in zip(here, group, seen)), *words]
    mean = ", ".join(f"{'ABCDEF'[c]} {num(round(b['sum'], 2))}" for c, b in enumerate(v["biplots"]))
    return [rf"\begin{{scope}}[shift={{({x0},0)}}]", *T, rf"\node[anchor=north west,inner sep=0pt] at (0,-.15) {{Mean sum of the parts by cluster (points): {mean}}};", r"\end{scope}"]


def heat(y0, k, name, evidence):
    """Every part of one piece: an economy in each row, by group, and an input in each column; numbers, and the mark of a confirmed one, for parts of at least 0.05 points."""
    order = sorted(range(len(NAMES)), key=lambda i: (group[i], -phi[i, :, k].sum()))
    left, w, h = 1.15, .82, .335
    T, y = [title(name, y0 + 1.15)], y0
    T += [rf"\node[rotate=38,anchor=south west,inner sep=1pt] at ({left+w*(j+.35):.2f},{y0+.02}) {{{t}}};" for j, t in enumerate(INPUTS)]
    T.append(rf"\node[rotate=38,anchor=south west,inner sep=1pt,font=\scriptsize\bfseries] at ({left+w*(len(INPUTS)+.5):.2f},{y0+.02}) {{Sum}};")
    for n, i in enumerate(order):
        y -= h + (.1 if n and group[i] != group[order[n - 1]] else 0)
        T += [sign(.1, y + h / 2, group[i], r=.075), rf"\node[anchor=east,inner sep=1pt] at ({left-.08},{y+h/2:.2f}) {{{NAMES[i]}}};"]
        for j in range(len(INPUTS) + 1):
            v = phi[i, j, k] if j < len(INPUTS) else phi[i, :, k].sum()
            x = left + w * j + (.15 if j == len(INPUTS) else 0)
            tone = min(100, round(100 * (abs(v) / .4) ** .8))
            if j < len(INPUTS):
                T.append(rf"\fill[{'cOrange' if v > 0 else 'cBlue'}!{tone}!cLight] ({x+.015:.3f},{y+.012:.3f}) rectangle ({x+w-.015:.3f},{y+h-.012:.3f});")
            if abs(v) >= .05 or j == len(INPUTS):
                T.append(rf"\node[font=\tiny{chr(92)+'bfseries' if j == len(INPUTS) else ''},text={'white' if tone > 62 and j < len(INPUTS) else 'cDark'},inner sep=0pt] at ({x+w/2:.2f},{y+h/2:.2f}) {{{f'{v:+.2f}'.replace('-', '$-$').replace('+', '$+$')}}};")
            if evidence and j < len(INPUTS) and marked[i, j] == "documented":
                T.append(rf"\draw[cDark,line width=.9pt] ({x+.035:.3f},{y+.03:.3f}) rectangle ({x+w-.035:.3f},{y+h-.03:.3f});")
            if evidence and j < len(INPUTS) and sure[i, j] and abs(v) >= .05:
                T.append(rf"\fill[cDark] ({x+w-.03:.3f},{y+h-.03:.3f}) -- ++(-.13,0) -- ++(.13,-.13) -- cycle;")
    return T, y


def mark(x, y, m):
    """A triangle for the trees and a square for the transformer."""
    return rf"\fill[cDark] ({x-.06:.2f},{y-.05:.2f}) -- ({x+.06:.2f},{y-.05:.2f}) -- ({x:.2f},{y+.06:.2f}) -- cycle;" if m == "trees" else rf"\filldraw[fill=white,draw=cDark,line width=.5pt] ({x-.05:.2f},{y-.05:.2f}) rectangle ({x+.05:.2f},{y+.05:.2f});"


def ordinary(f, seen):
    """The pair with the median difference of forecasts among those in which neither economy has a documented reason (L171), the higher forecast first."""
    free = [k for k in range(len(f)) if not seen[k]]
    pairs = sorted(((abs(f[i] - f[j]), i, j) for n, i in enumerate(free) for j in free[n + 1:]))
    _, i, j = pairs[(len(pairs) - 1) // 2]
    return (i, j) if f[i] >= f[j] else (j, i)


def contrast(x, a, b, letter):
    part, top = phi[a] - phi[b], 10.2 + STEP * (len(INPUTS) - 11)  # the panel was drawn for eleven inputs
    each = {m: v[a] - v[b] for m, v in member.items()}
    ends = [0, part.min(), part.max(), f[a] - f[b], base[a] - base[b], *(e for v in each.values() for e in v)]
    lo, hi = min(ends), max(ends)
    px = lambda v: x + 2.65 + (v - lo) / (hi - lo) * 3.1  # noqa: E731
    T, y = [rf"\node[anchor=south west,font=\footnotesize\bfseries,inner sep=0pt] at ({x},{top+.14}) {{({letter}) {NAMES[a]} minus {NAMES[b]}, part by part}};"], top - .4
    bar = lambda v, c, y, h: rf"\fill[{c}] ({min(px(0), px(v)):.2f},{y-h:.2f}) rectangle ({max(px(0), px(v)):.2f},{y+h:.2f});" + (rf"\node[anchor={'west' if v >= 0 else 'east'},inner sep=2pt] at ({px(v):.2f},{y:.2f}) {{{v:+.2f}}};" if abs(v) >= .06 * (hi - lo) else "")  # noqa: E731
    for k, s in ((a, 7.2), (b, 8.0)):
        T.append(rf"\node[font=\scriptsize\bfseries] at ({x+s},{y:.2f}) {{{NAMES[k]}}};")
    for t, v, c in (("Forecast", f[a] - f[b], "cDark"), ("Base", base[a] - base[b], "cDark!45")):
        T += [rf"\node[anchor=east,font=\scriptsize\bfseries] at ({x+1.9:.2f},{y:.2f}) {{{t}}};", bar(v, c, y, .13)]
        y -= .5
    for j, t in enumerate(INPUTS):
        T.append(rf"\node[anchor=east] at ({x+1.9:.2f},{y-.22:.2f}) {{{t}}};")
        drawn = [bar(part[j, k], COLOUR[p], y - .2 * k, .085) for k, p in enumerate(COLOUR)]
        T += [*drawn[:2], drawn[2].split(r"\node")[0]]  # the marks of the members cross the third bar, so its value is left out
        T.append(rf"\draw[cDark,line width=.4pt] ({px(each['trees'][j]):.2f},{y-.33:.2f}) -- ({px(each['timexer'][j]):.2f},{y-.33:.2f});")
        T += [mark(px(each[m][j]), y - .33, m) for m in each]
        for k, s in ((a, 7.2), (b, 8.0)):
            c = rf"({x+s},{y-.22:.2f}) circle (.11)"
            T.append({"documented": rf"\filldraw[fill=cGreen,draw=cGreen] {c};", "expected": rf"\filldraw[fill=white,draw=cGreen,line width=1pt] {c};", "contradicted": rf"\filldraw[fill=white,draw=cDark,line width=.8pt] {c};\draw[cDark,line width=.8pt] ({x+s-.08:.2f},{y-.3:.2f}) -- ({x+s+.08:.2f},{y-.14:.2f});",
                      "silent": rf"\draw[cGray,line width=.8pt] ({x+s-.1:.2f},{y-.22:.2f}) -- ({x+s+.1:.2f},{y-.22:.2f});",
                      "not read": rf"\node[text=cGray,font=\tiny,inner sep=0pt] at ({x+s:.2f},{y-.22:.2f}) {{n/r}};"}[marked[k, j]])
            if sure[k, j]:
                T.append(rf"\draw[cOrange,line width=.9pt] ({x+s-.19:.2f},{y-.41:.2f}) rectangle ({x+s+.19:.2f},{y-.03:.2f});")
        y -= STEP
    return [*T, rf"\draw[cGray!70,line width=0.4pt] ({px(0):.2f},{top-.1}) -- ({px(0):.2f},{y+.15:.2f});"]


def key(y):
    """Legend of both contrasts, in two rows."""
    T = [rf"\fill[{c}] ({s},{y}) circle (.085);\node[anchor=west] at ({s+.1},{y}) {{{t}}};" for (t, c), s in zip((("level", "cBlue"), ("last year", "cOrange"), ("older changes", "cGray")), (.6, 2.1, 4.1))]
    T += [mark(7.0, y, "trees"), rf"\node[anchor=west] at (7.1,{y}) {{last year in the trees}};", mark(10.9, y, "timexer"), rf"\node[anchor=west] at (11.0,{y}) {{last year in the transformer}};"]
    y -= .45
    T += [rf"\filldraw[fill=cGreen,draw=cGreen] (.6,{y}) circle (.1);\node[anchor=west] at (.7,{y}) {{a report saw it}};", rf"\filldraw[fill=white,draw=cGreen,line width=1pt] (3.4,{y}) circle (.1);\node[anchor=west] at (3.5,{y}) {{estimate or table}};",
          rf"\filldraw[fill=white,draw=cDark,line width=.8pt] (6.4,{y}) circle (.1);\draw[cDark,line width=.8pt] (6.32,{y-.08}) -- (6.48,{y+.08});\node[anchor=west] at (6.5,{y}) {{states another}};",
          rf"\draw[cGray,line width=.8pt] (9.0,{y}) -- (9.2,{y});\node[anchor=west] at (9.2,{y}) {{none}};", rf"\draw[cOrange,line width=.9pt] (10.5,{y-.11}) rectangle (10.72,{y+.11});\node[anchor=west] at (10.75,{y}) {{confirmed by both methods and members}};"]
    if not wd.UNREAD:
        return T
    y -= .45
    T.append(rf"\node[text=cGray,font=\tiny,inner sep=0pt] at (.6,{y}) {{n/r}};\node[anchor=west] at (.8,{y}) {{not read: no report was asked about it}};")
    return T


if __name__ == "__main__":
    phi, base, f, marked, NAMES, record, member, sure = data()
    assert np.allclose(base + phi.sum((1, 2)), f)
    size = np.abs(phi[:, :, 1])
    read = np.array([v not in wd.UNREAD for v in SHOWN])  # documented shares are over the inputs that were read
    share = (size * (marked == "documented")).sum(1) / size[:, read].sum(1)
    a, b = NAMES.index("DEU"), NAMES.index("CYP")  # the pair that the rule gave in the first version, two documented and confirmed movements of the total rate; it stays (L299)
    mf.gf.OUT = mf.gf.ROOT = HERE
    seen, group, right, top = (marked == "documented").any(1), grouped(phi), SIDE + .8, 6.6
    MAPS = json.loads((HERE / "local_biplots.json").read_text())
    assert [e for e, y in zip(MAPS["economy"], MAPS["year"]) if y == YEAR] == NAMES
    one, two = local_map("(c) Local biplot of the last-year parts", MAPS["last year"], 0), local_map("(d) Local biplot of the parts of the levels", MAPS["level"], right)
    note = rf"\filldraw[fill=white,draw=cDark,line width=1pt] (.15,-1.0) circle (.1);\node[anchor=west] at (.3,-1.0) {{dark outline: a report saw at least one of the movements}};"
    mf.gf.compile_tikz("fig_documented_biplots", "\n".join([INKS, r"\begin{tikzpicture}[font=\scriptsize,>=Stealth]", rf"\begin{{scope}}[shift={{(0,{SIDE+2.1})}}]", *quadrants(top), *carried(right, top), note, r"\end{scope}", *one, *two, r"\end{tikzpicture}"]))
    upper, low = heat(0, 1, "(a) Parts of the last-year changes", True)
    lower, end = heat(low - 2.0, 0, "(b) Parts of the levels", False)
    bar = [rf"\fill[{'cOrange' if v > 0 else 'cBlue'}!{min(100, round(100 * (abs(v) / .4) ** .8))}!cLight] ({1.15+.5*n:.2f},{end-.5:.2f}) rectangle ({1.65+.5*n:.2f},{end-.25:.2f});\node[anchor=north,font=\tiny] at ({1.4+.5*n:.2f},{end-.5:.2f}) {{{num(v)}}};" for n, v in enumerate((-.4, -.3, -.2, -.1, 0, .1, .2, .3, .4))]
    bar += [rf"\node[anchor=west] at (5.75,{end-.38:.2f}) {{points: blue lowers the forecast, orange raises it}};", rf"\draw[cDark,line width=.9pt] (12.0,{end-.5:.2f}) rectangle (12.4,{end-.25:.2f});\node[anchor=west] at (12.45,{end-.38:.2f}) {{documented}};",
            rf"\fill[cDark] (14.75,{end-.27:.2f}) -- ++(-.15,0) -- ++(.15,-.15) -- cycle;\node[anchor=west] at (14.8,{end-.38:.2f}) {{confirmed}};"]
    mf.gf.compile_tikz("fig_parts_heat", "\n".join([INKS, r"\begin{tikzpicture}[font=\scriptsize,>=Stealth]", *upper, *lower, *bar, r"\end{tikzpicture}"]))
    c, e = ordinary(f, seen)
    mf.gf.compile_tikz("fig_contrast", "\n".join([r"\begin{tikzpicture}[font=\scriptsize,>=Stealth]", *contrast(0, a, b, "a"), *contrast(9.0, c, e, "b"), *key(.35), r"\end{tikzpicture}"]))
    for stem in ("fig_documented_biplots", "fig_parts_heat", "fig_contrast"):
        (HERE / f"{stem}.tex").unlink(missing_ok=True)
    print("economies with a documented reason", int((marked == "documented").any(1).sum()), "of", len(share), "| reasons", {k: int((marked == k).sum()) for k in ("documented", "expected", "contradicted", "silent", "not read")}, "| not read:", list(wd.UNREAD))
    for g in range(4):
        print(GROUPS[g][0], [NAMES[k] for k in np.flatnonzero(group == g)], "levels, last year", phi[group == g].sum(1).mean(0).round(2)[:2], "by input", dict(zip(INPUTS, phi[group == g][:, :, :2].mean(0).round(2).tolist())))
    for k in (a, b, c, e):
        print(NAMES[k], "forecast", f[k].round(2), "base", base[k].round(2), "documented", share[k].round(2), "\n", phi[k].round(2).tolist())
        for r in record[k]:
            print("   ", {x: r.get(x) for x in ("input", "class", "stated", "quarters", "kind", "change", "part", "document", "issued", "quote")})
