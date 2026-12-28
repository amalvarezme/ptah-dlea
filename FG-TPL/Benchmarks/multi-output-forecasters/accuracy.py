"""Errors of PTAH in both views, one quarter and the whole path: against each forecaster, at each quarter, by economy and by period.
What is computed was written in the task log (L220) before running; it reads stored forecasts only and writes accuracy.json."""
import json
from pathlib import Path

import gate as g
import numpy as np
import psanh as ps
import uncertainty as un

HERE = Path(__file__).resolve().parent
PERIODS = {"2012--2013": (2012, 2013), "2014--2019": (2014, 2019), "2020--2021": (2020, 2021), "2022": (2022, 2022), "2023--2025": (2023, 2025)}
BY_ECONOMY = ("PTAH", "PSANH", "SARIMA", "Gradient boosting")


def levels():
    """{forecaster: {"economy|origin": levels}} of PTAH and its members, with the cut of the sister paper."""
    p, d = g.panel(), un.cm.load()
    last = {f"{d['names'][c]}|{e}": v for c, e, v in zip(d["country"], d["end"], d["x"][:, -1, 0])}
    f = {"PTAH": p["f"][:, :2].mean(1), "Trees alone": p["f"][:, 0], "Transformer alone": p["f"][:, 1]}
    return {m: {k: a + last[k] for k, a in zip(p["key"], v)} for m, v in f.items()}


def errors(path, y):
    """Absolute errors {forecaster: {origin: [four]}}; a missing forecast or outcome is nan."""
    return {m: {k: ps.complete(f[k], y[k]) for k in y if k in f} for m, f in path.items()}


def views(e, one=None):
    """{view: {forecaster: {origin: error}}}; `one` gives the next quarter of forecasters stored apart."""
    first = one or {m: {k: v[0] for k, v in f.items()} for m, f in e.items()}
    return {"one quarter": {m: {k: float(v) for k, v in f.items() if np.isfinite(v)} for m, f in first.items()},
            "path": {m: {k: float(v.mean()) for k, v in f.items() if np.isfinite(v).all()} for m, f in e.items()}}


def minus(a, b):
    diff = {k: a[k] - b[k] for k in sorted(set(a) & set(b))}
    x = ps.economies(diff)
    return {"value": float(np.mean(list(diff.values()))), "economies": ps.resampled(diff, 0), "quarters": ps.resampled(diff, 1), "lower in": int((x < 0).sum()), "of": len(x), "cells": len(diff)}


def common(e):
    keys = sorted(set.intersection(*map(set, e.values())))
    return {m: {k: v[k] for k in keys} for m, v in e.items()}


def mean(e):
    return float(np.mean(list(e.values())))


def inside(key, period, n):
    """The first n targets of an origin fall in the period."""
    o = int(key.split("|")[1])
    return period[0] <= (o + 1) // 4 and (o + n) // 4 <= period[1]


def read(more=None):
    """`more` adds forecasters {name: {origin: levels}} to those stored by the sister paper."""
    more = more or {}
    s, mine = json.loads((ps.STORE / "sister.json").read_text()), levels()
    y = {k: v for k, v in s["outcomes"].items()}
    e = errors(mine | s["path"] | more, y)
    one = {m: {k: v[0] for k, v in e[m].items()} for m in (*mine, *more)} | {m: {k: abs(v - y[k][0]) for k, v in f.items() if k in y} for m, f in s["one quarter"].items()}
    held = views(e, one)
    out = {"held out": {v: {"error": {m: mean(f) for m, f in t.items()}, "PTAH minus": {m: minus(t["PTAH"], f) for m, f in t.items() if m != "PTAH"}} for v, t in held.items()}}
    full = {m: {k: v for k, v in f.items() if np.isfinite(v).all()} for m, f in e.items()}
    out["held out"]["each quarter"] = {m: [minus({k: v[h] for k, v in full["PTAH"].items()}, {k: v[h] for k, v in f.items()}) for h in range(4)] for m, f in full.items() if m != "PTAH"}
    d = un.cm.load()
    region = {str(n): d["regions"][d["region"][d["country"] == i][0]] for i, n in enumerate(d["names"])}
    place = lambda f, c: mean({k: v for k, v in f.items() if k.split("|")[0] in c})  # noqa: E731
    names = sorted(region)
    groups = {str(r): [n for n in names if region[n] == r] for r in d["regions"]}
    out["groups"], shown = groups, [*BY_ECONOMY, *more]
    out["by economy"] = {v: {n: {m: place(t[m], [n]) for m in shown if any(k.startswith(n) for k in t[m])} for n in names} for v, t in held.items()}
    out["by group"] = {v: {r: {m: float(np.mean([out["by economy"][v][n][m] for n in c if m in out["by economy"][v][n]])) for m in shown} for r, c in groups.items() if c} for v in held}
    dev = views(errors({m: f for m, f in mine.items() if m == "PTAH"} | s["development"] | more, s["development outcomes"]))
    out["by period"] = {}
    for v, n in (("one quarter", 1), ("path", 4)):
        every = {m: dev[v][m] | {k: x for k, x in held[v][m].items() if inside(k, PERIODS["2023--2025"], n)} for m in dev[v]}
        every = common(every)
        out["by period"][v] = {p: {"cells": len((of := {m: {k: x for k, x in f.items() if inside(k, w, n)} for m, f in every.items()})["PTAH"]), "economies": len({k.split("|")[0] for k in of["PTAH"]}),
                                   "error": {m: mean(f) for m, f in of.items()}, "PTAH minus": {m: minus(of["PTAH"], f) for m, f in of.items() if m != "PTAH"}} for p, w in PERIODS.items()}
    return out


def show(out):
    r = lambda v: np.round(v, 3).tolist()  # noqa: E731
    for v in ("one quarter", "path"):
        print("\n" + v)
        for m, x in out["held out"][v]["PTAH minus"].items():
            print(f"{m:20s} {out['held out'][v]['error'][m]:.3f} {x['value']:+.3f} econ {r(x['economies'])} quart {r(x['quarters'])} lower in {x['lower in']} of {x['of']}, {x['cells']}")
    print("\neach quarter")
    for m, x in out["held out"]["each quarter"].items():
        print(f"{m:20s}", *[f"{q['value']:+.3f} {r(q['economies'])}{r(q['quarters'])}" for q in x])
    for v, t in out["by period"].items():
        print("\nperiods, " + v)
        for p, q in t.items():
            print(p, q["cells"], q["economies"], {m: round(x, 3) for m, x in q["error"].items()})
            print("   ", {m: [r(x["value"]), r(x["economies"]), r(x["quarters"])] for m, x in q["PTAH minus"].items()})
    for v in out["by economy"]:
        print("\n" + v, {k: r(list(x.values())) for k, x in out["by group"][v].items()})
        print({n: r(list(x.values())) for n, x in out["by economy"][v].items()})


if __name__ == "__main__":
    out = read()
    (HERE / "accuracy.json").write_text(json.dumps(out, indent=1) + "\n")
    show(out)
