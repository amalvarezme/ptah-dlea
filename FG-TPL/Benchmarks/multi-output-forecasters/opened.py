"""Does the opened own history say something?  Error saved by each part, against untrained responses of the same size.  Rule: task log, L45.

PYTHONPATH=../../../src python opened.py"""
import json
from pathlib import Path

import common as cm
import exact
import numpy as np
from exact_checks import boot
from methods import INSIDE, YEARS
from methods_read import stack

RUNS, UNITS, NAMES = 1000, 16, (*INSIDE, "five inputs")


def saved(p, f, y, b):
    """Squared error saved by a part when the forecast error of the base is split over the parts."""
    return p * (2 * (y - b) - (f - b))


def untrained(d, year, idx, rng):
    """Random responses to the inputs of each part, against the past origins of the year: [cases, runs] for each part."""
    back = exact.background(d, year)[2]
    z, m, level, stats = cm.windows(d, cm.fold(d, year)["train"][0])
    a, b = (cm.windows(d, i, stats) for i in (idx, back))
    pick = (lambda w: w[2][:, :1], lambda w: np.column_stack([w[0][:, 3:7, 0], w[1][:, 3:7, 0]]), lambda w: np.column_stack([w[0][:, :3, 0], w[1][:, :3, 0]]), lambda w: np.column_stack([w[0][:, :-1, 1:].reshape(len(w[0]), -1), w[2][:, 1:]]))
    out = []
    for g, (w, c, v) in zip(pick, rng):
        f = lambda x: np.einsum("nru,ru->nr", np.tanh(np.einsum("nk,rku->nru", x, w) + c), v)
        out.append(f(g(a)) - f(g(b)).mean(0))
    return np.stack(out, -1)


if __name__ == "__main__":
    d, e, res = cm.load(), exact.load(), {}
    idx = stack("trees", "idx")
    k = np.array([{i: n for n, i in enumerate(e["idx"])}[i] for i in idx])
    y, f, b, co, yr = (e[n][k] for n in ("y", "forecast", "base", "country", "year"))
    members = {n: stack(f"inside-{n}", "phi") for n in ("tabicl", "timexer", "additive")}
    own = np.mean(list(members.values()), 0)
    parts = np.concatenate([own, e["phi"][k][:, 1:].sum(1, keepdims=True)], 1)
    res["largest_gap_of_the_sum"] = float(np.abs(b + parts.sum(1) - f).max())
    r = np.random.default_rng(0)
    draws = [(r.normal(size=(RUNS, w, UNITS)) / w ** .5, r.normal(size=(RUNS, UNITS)), r.normal(size=(RUNS, UNITS))) for w in (1, 8, 6, 7 * 7 + 7)]
    rand = np.concatenate([untrained(d, t, np.load(cm.CACHE / f"multi-output-methods/trees-{t}.npz")["idx"], draws) for t in YEARS])
    ok = np.isfinite(y).all(1)
    y, f, b, co, yr, parts, rand = (a[ok] for a in (y, f, b, co, yr, parts, rand))
    unit = ((y - b) ** 2).mean(0)
    weight = np.array([1 / (co == c).sum() for c in co]) / len(np.unique(co))  # equal economies
    res["cases"] = int(ok.sum())
    for j, n in enumerate(NAMES):
        g = saved(parts[:, j], f, y, b) / unit
        q = res[n] = {"saved": dict(zip(("economies", "both"), (boot(g.mean(1)[:, None], co)[0], boot(g.mean(1)[:, None], co, yr)[0]))), "by_horizon_both": [boot(g[:, [h]], co, yr)[0] for h in range(4)]}
        null = 0
        for h in range(4):
            p = rand[..., j] * np.abs(parts[:, j, h]).mean() / np.abs(rand[..., j]).mean(0)
            rest = f[:, h] - parts[:, j, h]
            null = null + weight @ saved(p, rest[:, None] + p, y[:, [h]], b[:, [h]]) / unit[h] / 4
        q["untrained_5_50_95"], q["untrained_at_or_above"] = np.percentile(null, [5, 50, 95]).tolist(), float((null >= q["saved"]["both"][0]).mean())
        q["holds"] = bool(q["saved"]["both"][1] > 0 and q["untrained_at_or_above"] < .05)
        print(f"{n:12}", "saved", np.round(q["saved"]["both"], 3), "untrained", np.round(q["untrained_5_50_95"], 3), "at or above", q["untrained_at_or_above"], "holds", q["holds"], "| by horizon", [np.round(v, 3).tolist() for v in q["by_horizon_both"]])
    # slopes of the outcome on the parts: one when a part is as large as what followed
    rng, res["slopes"] = np.random.default_rng(0), {}
    uc, ci = np.unique(co, return_inverse=True)
    ut, ti = np.unique(yr, return_inverse=True)
    for h in range(4):
        x, t = np.column_stack([np.ones(len(y)), parts[..., h]]), (y - b)[:, h]
        fit = lambda w: np.linalg.solve((x * w[:, None]).T @ x, (x * w[:, None]).T @ t)[1:]
        s = [fit(np.bincount(rng.integers(0, len(uc), len(uc)), minlength=len(uc))[ci] * np.bincount(rng.integers(0, len(ut), len(ut)), minlength=len(ut))[ti] + 1e-9) for _ in range(1000)]
        res["slopes"][f"h{h + 1}"] = {n: [float(fit(np.ones(len(y)))[j]), *np.percentile(s, [2.5, 97.5], 0)[:, j].tolist()] for j, n in enumerate(NAMES)}
        print("slopes", h + 1, {n: np.round(v, 2).tolist() for n, v in res["slopes"][f"h{h + 1}"].items()})
    # weight of the level against the last year
    res["shift"] = {}
    for n, p in (("mean", own), *members.items()):
        p = np.abs(p[ok])
        share = p[:, 0] / (p[:, 0] + p[:, 1])
        res["shift"][n] = {"share_of_the_level": share.mean(0).tolist(), "four_minus_one": boot((share[:, 3] - share[:, 0])[:, None], co, yr)[0]}
        print("shift", n, np.round(share.mean(0), 2), np.round(res["shift"][n]["four_minus_one"], 2))
    (Path(__file__).resolve().parent / "opened.json").write_text(json.dumps(res, indent=1) + "\n")
    print(res["cases"], res["largest_gap_of_the_sum"])
