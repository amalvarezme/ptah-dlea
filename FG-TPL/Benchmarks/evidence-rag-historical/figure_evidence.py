"""Compact view of the explanations: SHAP map with local biplots and events, and support by economy.  python figure_evidence.py [output dir [study]]

A study read by two models is drawn from their combined reading."""
import json
import pathlib
import sys

import numpy as np
from scipy.cluster.hierarchy import dendrogram

import generate_figures as gf

VARS = ["Total", "Youth", "Education", "Particip.", "Employm.", "Long-term"]
GROUPS = {"Europe": "cBlue", "Balkans": "cPurple", "Pacific Alliance": "cGreen", "Other Latin America": "cGold"}
EVENTS = {"financial_debt_crisis": "Debt crisis", "external_demand_trade": "External demand", "commodity_prices": "Commodities", "energy_inflation_monetary": "Inflation, rates",
          "pandemic": "Pandemic", "fiscal_policy": "Fiscal policy", "sectoral_shock": "Sector shock", "household_consumption": "Consumption", "investment_construction": "Investment",
          "structural_reform_integration": "Reform"}


def mark(group, x, y, s=0.06):
    """Circle, square, triangle or diamond, so the group does not depend on colour alone."""
    c, k = GROUPS[group], list(GROUPS).index(group)
    pts = [None, [(-1, -1), (1, -1), (1, 1), (-1, 1)], [(0, 1.3), (-1.2, -.9), (1.2, -.9)], [(0, 1.4), (1.4, 0), (0, -1.4), (-1.4, 0)]][k]
    st = f"fill={c},draw=white,line width=0.25pt"
    return rf"\path[{st}] ({x:.3f},{y:.3f}) circle ({s*1.1:.3f});" if pts is None else rf"\path[{st}] " + " -- ".join(f"({x+a*s:.3f},{y+b*s:.3f})" for a, b in pts) + " -- cycle;"


def main(out=None, study="evidence-rag-historical"):
    s = json.loads((gf.B / study / "summary.json").read_text())
    s = s.get("combined", s)
    if out:
        gf.OUT = pathlib.Path(out)
    m, T = s["map"], [r"\begin{tikzpicture}[font=\scriptsize,>=Stealth]"]
    title = lambda x, y, t: T.append(rf"\node[anchor=south west,font=\footnotesize\bfseries,inner sep=0pt] at ({x},{y}) {{{t}}};")
    # (a) SHAP map
    P, xy = 7.3, np.array(m["xy"])
    lo, span = xy.min(0), np.ptp(xy, axis=0)
    pos = lambda p: (np.asarray(p) - lo) / span * (P - .6) + .3
    title(0, P + .12, "(a) Forecasts placed by their SHAP values")
    T.append(rf"\draw[cGray!60,line width=0.4pt] (0,0) rectangle ({P},{P});")
    for c, p in sorted(zip(m["cases"], xy), key=lambda q: list(GROUPS).index(q[0]["group"])):
        T.append(mark(c["group"], *pos(p)))
    boxes = []

    def label(x, y, t, style, step=(0, .3)):
        w = .075 * len(t) + .1
        x = min(max(x, w + .05), P - w - .05)
        for _ in range(12):
            if all(abs(x - a) > w + b or abs(y - d) > .27 for a, d, b in boxes) and .15 < y < P - .15:
                break
            y += step[1] if y < P - .5 else -2.3 * step[1]
        boxes.append((x, y, w))
        T.append(rf"\node[{style},fill=white,fill opacity=0.85,text opacity=1,inner sep=1pt] at ({x:.2f},{y:.2f}) {{{t}}};")

    for b in m["biplots"]:
        ctr, ar = pos(b["centre"]), np.array(b["arrows"]) / span * (P - .6)
        lead = np.argsort(-np.array(b["relevance"]))[:2]
        ar = ar * 1.3 / np.linalg.norm(ar[lead], axis=1).max()
        for j in lead:
            tip = ctr + ar[j]
            T.append(rf"\draw[->,cDark,line width=0.9pt] ({ctr[0]:.2f},{ctr[1]:.2f}) -- ({tip[0]:.2f},{tip[1]:.2f});")
            u = tip + ar[j] / np.linalg.norm(ar[j]) * .22
            label(*u, VARS[j], "text=cDark,font=\\scriptsize\\bfseries")
    ranked, worst, clear = sorted(m["events"].items(), key=lambda q: q[1]["p"]), 0, []
    for i, (e, v) in enumerate(ranked):  # Holm: only events whose cases sit away from the centre are drawn
        worst = max(worst, v["p"] * (len(ranked) - i))
        clear += [e] * (worst < .05)
    print("events away from the centre:", clear, "of", len(ranked))
    for e, v in ((e, m["events"][e]) for e in clear):
        x, y = pos(v["xy"])
        T.append(rf"\node[cOrange,font=\bfseries,inner sep=0pt] at ({x:.2f},{y:.2f}) {{$\boldsymbol\times$}};")
        label(x, y + .22, EVENTS[e], "text=cOrange!80!black")
    for i, g in enumerate(GROUPS):
        x, y = .15 + 3.6 * (i % 2), -.35 - .38 * (i // 2)
        T.append(mark(g, x, y, .075) + rf"\node[anchor=west] at ({x+.08},{y}) {{{g} ({s['groups'][g]['n']})}};")
    T.append(r"\draw[->,cDark,line width=0.9pt] (0,-1.12) -- +(0.4,0);\node[anchor=west] at (0.4,-1.12) {local biplot axis};\node[cOrange,inner sep=0pt] at (3.75,-1.12) {$\boldsymbol\times$};\node[anchor=west] at (3.83,-1.12) {mean place, cited event};")
    # (b) economies in the order of the dendrogram
    X, R, C = 8.6, .325, .68
    eco, L = s["economies"], np.array(s["similarity"]["linkage"])
    dn = dendrogram(L, no_plot=True)
    n, top = len(eco), P - .95
    yy = lambda i: top - R * i
    title(X - .9, P + .12, "(b) SHAP share and support in reports, by economy")
    h = L[:, 2].max()
    for ic, dc in zip(dn["icoord"], dn["dcoord"]):
        T.append(r"\draw[cGray,line width=0.35pt] " + " -- ".join(f"({X-.12-.75*np.sqrt(d/h):.3f},{yy((i-5)/10):.3f})" for i, d in zip(ic, dc)) + ";")
    for k, v in enumerate(VARS):
        T.append(rf"\node[anchor=south west,rotate=35,inner sep=1pt] at ({X+1.0+C*k:.2f},{top+.2:.2f}) {{{v}}};")
    big = max(max(e["profile"]) for e in eco)
    D, W = X + 5.35, 2.2
    dx = lambda v: D + W * v / .5
    for t in (0, .25, .5):
        T.append(rf"\draw[cGray!35,line width=0.35pt] ({dx(t):.2f},{yy(n-1)-.2:.2f}) -- ({dx(t):.2f},{top+.2:.2f});\node[anchor=north] at ({dx(t):.2f},{yy(n-1)-.18:.2f}) {{{t:g}}};")
    for i, j in enumerate(dn["leaves"]):
        e, y = eco[j], yy(i)
        T.append(mark(e["group"], X + .02, y) + rf"\node[anchor=west] at ({X+.07:.2f},{y:.2f}) {{{e['country']}}};")
        for k, sh in enumerate(e["profile"]):
            w = .31 * np.sqrt(sh / big)
            x = X + 1.05 + C * k - w / 2
            for z, col in (("confirmed", "cDark"), ("contradicted", "cOrange"), ("none", "cGray!30")):
                q = e["verdicts"][k][z]
                if q:
                    T.append(rf"\fill[{col}] ({x:.3f},{y-w/2:.3f}) rectangle +({q*w:.3f},{w:.3f});")
                x += q * w
        T.append(rf"\draw[cGray!70,line width=0.7pt] ({dx(e['others']):.3f},{y:.3f}) -- ({dx(e['own']):.3f},{y:.3f});\filldraw[fill=white,draw=cGray,line width=0.5pt] ({dx(e['others']):.3f},{y:.3f}) circle (0.055);\fill[cDark] ({dx(e['own']):.3f},{y:.3f}) circle (0.065);")
    T.append(rf"\node[anchor=south,align=center] at ({D+W/2:.2f},{top+.25:.2f}) {{SHAP confirmed}};")
    y = yy(n - 1) - .75
    for x, col, t in ((X - .8, "cDark", "confirmed"), (X + .9, "cOrange", "contradicted"), (X + 2.9, "cGray!30", "not stated")):
        T.append(rf"\fill[{col}] ({x:.2f},{y-.08:.2f}) rectangle +(0.16,0.16);\node[anchor=west] at ({x+.16:.2f},{y:.2f}) {{{t}}};")
    T.append(rf"\fill[cDark] ({D:.2f},{y:.2f}) circle (0.065);\node[anchor=west] at ({D+.06:.2f},{y:.2f}) {{own}};\filldraw[fill=white,draw=cGray] ({D+.95:.2f},{y:.2f}) circle (0.055);\node[anchor=west] at ({D+1.01:.2f},{y:.2f}) {{other economies}};")
    T.append(rf"\node[anchor=west] at ({X-.88:.2f},{y-.38:.2f}) {{Square area: share of $|$SHAP$|$. Tree: similarity of profiles.}};")
    # (c) groups
    title(0, -1.95, "(c) Mean profile and support by group")
    for i, g in enumerate(GROUPS):
        q, y = s["groups"][g], -2.75 - .42 * i
        T.append(mark(g, .06, y, .07) + rf"\node[anchor=west] at (.12,{y}) {{{g}}};")
        for k, sh in enumerate(q["profile"]):
            if i == 0:
                T.append(rf"\node[anchor=base,inner sep=0pt] at ({3.2+.68*k:.2f},-2.4) {{{['Tot.', 'Youth', 'Edu.', 'Part.', 'Emp.', 'Long'][k]}}};")
            sd = int(round(100 * min(sh / big, 1)))
            T.append(rf"\fill[cBlue!{sd}!white] ({2.87+.68*k:.2f},{y-.19:.2f}) rectangle +(0.66,0.38);\node[text={'white' if sd > 55 else 'cDark'}] at ({3.2+.68*k:.2f},{y:.2f}) {{{100*sh:.0f}}};")
        T.append(rf"\node at (7.35,{y}) {{{100*q['gain']:+.0f}}};")
    T.append(r"\node[anchor=base,inner sep=0pt] at (7.35,-2.4) {Gain};")
    T.append(r"\node[anchor=west] at (-.1,-4.42) {Cells: \% of $|$SHAP$|$. Gain: own minus other economies, points.};")
    T.append(r"\end{tikzpicture}")
    return gf.compile_tikz("fig_evidence_support", "\n".join(T)) if not out else _compile(gf, "\n".join(T))


def _compile(g, body):
    g.ROOT = g.OUT  # the printed path is relative to the output directory
    return g.compile_tikz("fig_evidence_support", body)


if __name__ == "__main__":
    main(*sys.argv[1:3])
