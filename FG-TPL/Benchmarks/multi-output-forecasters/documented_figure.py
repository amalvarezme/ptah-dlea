"""The economies of one origin in four groups, by the sign of their level parts and of their last-year parts (L186), followed through two linked local biplots,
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


def area(points, g):
    """Shaded hull of a group, with round corners."""
    from scipy.spatial import ConvexHull

    p = np.asarray(points)
    p = p[ConvexHull(p).vertices] if len(p) > 2 else p
    way = " -- ".join(f"({x:.2f},{y:.2f})" for x, y in p)
    c = GROUPS[g][1]
    return rf"\filldraw[fill={c}!14,draw={c}!14,line width=15pt,line join=round,line cap=round] {way} -- cycle;"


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


def plane(name, cloud, unit, corner, x):
    """A local biplot with the groups shaded; the arrows are the inputs."""
    mf.READ = {"shapley": ("cGray", "forecaster")}
    span = mf.width({"shapley": cloud}, "shapley")
    P, b, z, short = mf.panel(0, name, {"shapley": cloud}, "shapley", INPUTS, NAMES, span, corner, unit, .4 if name.startswith("(c)") else .2, True)
    z = z["shapley"]
    at = (z - (z.min(0) + z.max(0)) / 2) * (SIDE - 1.2) / span + SIDE / 2
    zero = (np.interp(0, *zip(*sorted(zip(cloud.sum(1), at[:, 0])))))
    kept = mf.eb.fidelity(b, cloud)["contributions"]
    P = [q.replace("fill=white,inner sep=0.5pt", "inner sep=0.5pt") for q in P if "circle (.085)" not in q]
    return [rf"\begin{{scope}}[shift={{({x},0)}}]", rf"\begin{{scope}}\clip (0,0) rectangle ({SIDE},{SIDE});", *(area(at[group == g], g) for g in range(4)), rf"\draw[cDark!60,line width=.5pt] ({zero:.2f},0) -- ({zero:.2f},{SIDE});", r"\end{scope}", *P, *(sign(*q, g, s) for q, g, s in zip(at, group, seen)),
            rf"\node[rotate=90,anchor=south] at (-.05,{SIDE/2}) {{What sets apart economies with the same sum (points)}};",
            rf"\node[anchor=north west,text width={SIDE-.2}cm] at (0,-.75) {{Parts kept by the plane: {100*kept:.0f}\%.{' Too short to read: ' + ', '.join(short).replace('gdp', 'GDP') + '.' if short else ''}}};", r"\end{scope}"]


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
    one = plane("(c) What moved in the last year", phi[:, :, 1], "Parts of the last-year changes, sum (points)", (5.05, 1.1), 0)
    two = plane("(d) Where each economy stands", phi[:, :, 0], "Parts of the levels, sum (points)", (1.0, 3.4), right)
    note = rf"\filldraw[fill=white,draw=cDark,line width=1pt] (.15,-1.0) circle (.1);\node[anchor=west] at (.3,-1.0) {{dark outline: a report saw at least one of the movements}};"
    mf.gf.compile_tikz("fig_documented_biplots", "\n".join([INKS, r"\begin{tikzpicture}[font=\scriptsize,>=Stealth]", rf"\begin{{scope}}[shift={{(0,{SIDE+2.1})}}]", *quadrants(top), *carried(right, top), note, r"\end{scope}", *one, *two, r"\end{tikzpicture}"]))
    c, e = ordinary(f, seen)
    mf.gf.compile_tikz("fig_contrast", "\n".join([r"\begin{tikzpicture}[font=\scriptsize,>=Stealth]", *contrast(0, a, b, "a"), *contrast(9.0, c, e, "b"), *key(.35), r"\end{tikzpicture}"]))
    for stem in ("fig_documented_biplots", "fig_contrast"):
        (HERE / f"{stem}.tex").unlink(missing_ok=True)
    print("economies with a documented reason", int((marked == "documented").any(1).sum()), "of", len(share), "| reasons", {k: int((marked == k).sum()) for k in ("documented", "expected", "contradicted", "silent", "not read")}, "| not read:", list(wd.UNREAD))
    for g in range(4):
        print(GROUPS[g][0], [NAMES[k] for k in np.flatnonzero(group == g)], "levels, last year", phi[group == g].sum(1).mean(0).round(2)[:2], "by input", dict(zip(INPUTS, phi[group == g][:, :, :2].mean(0).round(2).tolist())))
    for k in (a, b, c, e):
        print(NAMES[k], "forecast", f[k].round(2), "base", base[k].round(2), "documented", share[k].round(2), "\n", phi[k].round(2).tolist())
        for r in record[k]:
            print("   ", {x: r.get(x) for x in ("input", "class", "stated", "quarters", "kind", "change", "part", "document", "issued", "quote")})
