"""Reads the store of robust.py by the rule of L81 and writes robust.json.  PYTHONPATH=../../../src python robust_read.py"""
import json
from pathlib import Path

import by_forecaster as bf
import common as cm
import hybrid as hy
import numpy as np
import quarters as qu
import quarters_read as qr
import robust as rb

HERE, V, P, M = Path(__file__).resolve().parent, qr.V, qr.P[:2], ("trees", "timexer")
RATES = [qr.V.index(v) for v in ("total", "youth", "education")]


def seasonless(x, unit, quarter):
    """Each value less the mean of its economy in that quarter, plus the mean of its economy."""
    out = np.array(x, float)
    for c in np.unique(unit):
        m = unit == c
        for q in np.unique(quarter[m]):
            out[m & (quarter == q)] += np.nanmean(x[m], 0) - np.nanmean(x[m & (quarter == q)], 0)
    return out


def load():
    f = [np.load(rb.STORE / f"{y}.npz") for y in qu.YEARS]
    return {k: np.concatenate([a[k] for a in f]) for k in f[0].files}


def reading(s, name, d, members=M):
    """Origins, moves [pieces, cases, inputs] and targets of a reading; `quarters` joins the four and takes the season away."""
    names = ("stored", *rb.QUARTERS) if name == "quarters" else (name,)
    join = lambda k: np.concatenate([s[f"{n}_{k}"] for n in names])
    idx, t = join("idx"), {m: {k: join(f"{m}_{k}") for k in ("owen", "base", "forecast")} for m in members}
    z = list(qr.moves(d, idx))
    if name == "quarters":
        a, q = d["country"][idx], d["end"][idx] % 4
        z = [seasonless(u, a, q) for u in z]
        t = {m: {k: seasonless(v, a, q) for k, v in r.items()} for m, r in t.items()}
    if name == "own":
        for i, (e, c) in enumerate(zip(d["end"][idx], d["country"][idx])):
            known = rb.past(d, e // 4, 2)
            for p, u in enumerate(qr.moves(d, known[d["country"][known] == c])):
                z[p][i] -= np.nanmean(u, 0)
    return idx, z, t


def slopes(u, t, co, year):
    """Slope of the four columns of t on u, in standard deviations, with intervals over economies and years."""
    ok = ~np.isnan(u)
    u, t, c, y = (u[ok] - u[ok].mean()) / u[ok].std(), t[ok], co[ok], year[ok]
    rng = np.random.default_rng(0)
    s = lambda w: np.divide(*bf.slope(w, u, t))
    draws = np.array([s(hy.weights(c, y, rng)[1]) for _ in range(hy.DRAWS)])
    return {"value": s(np.ones(len(u))).tolist(), "both": np.percentile(draws, [2.5, 97.5], 0).T.tolist()}


def joint(level, change, t, co, year, more=(), unit=None):
    """Slopes of t on level, last-year change and `more` = {name: values} together, each in standard deviations or in `unit`, with intervals over economies and years."""
    use = dict(zip(P, (level, change))) | dict(more)
    ok = ~np.isnan(np.column_stack([*use.values()])).any(1)
    x, t, c, y = np.column_stack([(u[ok] - u[ok].mean()) / (unit[n] if unit else u[ok].std()) for n, u in use.items()]), t[ok], co[ok], year[ok]

    def fit(w):
        w = w / w.sum()
        a, b = x - w @ x, t - w @ t
        return np.linalg.solve((a * w[:, None]).T @ a, (a * w[:, None]).T @ b)

    rng, one = np.random.default_rng(0), fit(np.ones(len(x)))
    draws = np.array([fit(hy.weights(c, y, rng)[1]) for _ in range(hy.DRAWS)])
    return {n: {"value": one[i].tolist(), "both": np.percentile(draws[:, i], [2.5, 97.5], 0).T.tolist()} for i, n in enumerate(use)}


def usual(s, d, least=12):
    """After the review of r17, every quarter without season: the whole forecast on the level, the last-year change and the mean level of the economy in the years before the origin, which holds no later data."""
    idx, z, t = reading(s, "quarters", d)
    co, year, level, change = d["country"][idx], d["end"][idx] // 4, z[0][:, 0], z[1][:, 0]
    every, own = qr.moves(d, np.arange(len(d["end"])))[0][:, 0], np.full(len(idx), np.nan)
    for i, (c, y) in enumerate(zip(co, year)):
        before = every[(d["country"] == c) & (d["end"] < 4 * y)]
        if len(before) >= least:
            own[i] = np.nanmean(before)
    unit = {"level": np.nanstd(level), "last year": np.nanstd(change), "past mean": np.nanstd(level)}
    k = ~np.isnan(own)
    far = {m: joint((level - own)[k], change[k], t[m]["forecast"][k], co[k], year[k], unit=unit) for m in M}
    apart = {m: joint(level, change, t[m]["forecast"], co, year, {"distance to the past mean": level - own}, unit | {"distance to the past mean": unit["level"]}) for m in M}  # after the review of r18: a forecaster that answers to the distance alone has no slope on the level here
    return {"level, last-year change and distance to the past mean together": apart, "cases": int((k & ~np.isnan(level) & ~np.isnan(change)).sum()), "level, last-year change and past mean together": {m: joint(level, change, t[m]["forecast"], co, year, {"past mean": own}, unit) for m in M}, "distance to the past mean and last-year change together": far}


def rise(s, name, d):
    """After the review of r15: what the last-year change of the total does to the whole forecast and to the last-year parts of the three unemployment rates together."""
    idx, z, t = reading(s, name, d)
    co, year = d["country"][idx], d["end"][idx] // 4
    return {m: {"three rates together": slopes(z[1][:, 0], t[m]["owen"][:, RATES, 1].sum(1), co, year), "forecast": slopes(z[1][:, 0], t[m]["forecast"], co, year)} for m in M}


def table(s, name, d):
    idx, z, t = reading(s, name, d)
    co, year = d["country"][idx], d["end"][idx] // 4
    out = {"cases": len(idx), "relations": {p: {v: {m: slopes(z[k][:, j], t[m]["owen"][:, j, k], co, year) for m in M} for j, v in enumerate(V)} for k, p in enumerate(P)}}
    mean = {k: (t["trees"][k] + t["timexer"][k]) / 2 for k in ("base", "forecast")}
    out["on the level of the total"] = {who: {k: slopes(z[0][:, 0], r[k], co, year) for k in ("base", "forecast")} for who, r in (*t.items(), ("mean", mean))}
    return out


def marks(t):
    """Sign of each relation in both forecasters: value [pieces, inputs, horizons, forecasters] and the same where the interval leaves zero out."""
    sign = np.array([[[np.sign(t["relations"][p][v][m]["value"]) for m in M] for v in V] for p in P])
    clear = np.array([[[[np.sign(lo) if lo * hi > 0 else 0 for lo, hi in t["relations"][p][v][m]["both"]] for m in M] for v in V] for p in P])
    return np.moveaxis(sign, 2, 3), np.moveaxis(clear, 2, 3)


def verdict(res):
    sign, clear = {k: marks(t)[0] for k, t in res.items()}, {k: marks(t)[1] for k, t in res.items()}
    one = lambda a: np.where((a[..., 0] == a[..., 1]), a[..., 0], 0)
    ref = one(clear["stored"])
    keep = {k: (one(clear[k]) == ref) & (ref != 0) for k in res}
    x2 = np.all([keep[k] for k in (*rb.DRAWS, "near")], 0)
    out = {k: {p: {"one sign in both": int((one(sign[k])[i] != 0).sum()), "clear in both with one sign": int((one(clear[k])[i] != 0).sum()), "clear with opposite signs": int((clear[k][i].prod(-1) < 0).sum()),
                   "of those clear in r14, clear with its sign": int(keep[k][i].sum()), "of those clear in r14, with its sign": int(((one(sign[k]) == ref) & (ref != 0))[i].sum())} for i, p in enumerate(P)} for k in res}
    names = lambda m: {p: {v: [h + 1 for h in range(4) if m[i, j, h]] for j, v in enumerate(V) if m[i, j].any()} for i, p in enumerate(P)}
    return {"by reading": out, "clear in r14": names(ref != 0), "survive X2": names(x2), "survive X3": names(keep["quarters"]), "survive both": names(x2 & keep["quarters"]),
            "clear in both with every quarter": names(one(clear["quarters"]) != 0), "counts": {k: m.sum((1, 2)).tolist() for k, m in (("r14", ref != 0), ("X2", x2), ("X3", keep["quarters"]), ("both", x2 & keep["quarters"]))}}


def inner(level, change, t, co, year):
    """Slopes within economies of t on level and last-year change together, in points for each standard deviation of the panel, the unit of the pooled slopes."""
    ok = ~np.isnan(level) & ~np.isnan(change)
    u = [bf.within(x[ok], co[ok]) for x in (level, change)]
    size = [w.std() / x[ok].std() for w, x in zip(u, (level, change))]
    got = joint(*u, bf.within(t[ok], co[ok]), co[ok], year[ok])
    return {n: {"deviation within over panel": float(k), "value": (np.array(got[n]["value"]) / k).tolist(), "both": (np.array(got[n]["both"]) / k).tolist()} for n, k in zip(P, size)}


def beside(s, d):
    """Added after scoring, every quarter without season: the slopes of the observed changes on level and last-year change, and those within economies."""
    idx, z, t = reading(s, "quarters", d)
    co, year, quarter, y = d["country"][idx], d["end"][idx] // 4, d["end"][idx] % 4, d["y"][idx]
    ok = ~np.isnan(y).any(1)
    seen, level = seasonless(y[ok], co[ok], quarter[ok]), z[0][:, 0]
    mean = (t["trees"]["forecast"] + t["timexer"]["forecast"]) / 2
    inside = lambda u, x: slopes(bf.within(u, co), bf.within(x, co), co, year)  # noqa: E731
    full = lambda j, k: ~np.isnan(z[k][:, j])  # noqa: E731
    own = {p: {v: {m: slopes(bf.within(z[k][full(j, k), j], co[full(j, k)]), bf.within(t[m]["owen"][full(j, k), j, k], co[full(j, k)]), co[full(j, k)], year[full(j, k)]) for m in M} for j, v in enumerate(V)} for k, p in enumerate(P)}
    return {"cases with the four outcomes": int(ok.sum()), "observed changes": {p: {v: slopes(z[k][ok, j], seen, co[ok], year[ok]) for j, v in enumerate(V)} for k, p in enumerate(P)},
            "level and last-year change together": {**{m: joint(z[0][:, 0], z[1][:, 0], t[m]["forecast"], co, year) for m in M}, "observed changes": joint(z[0][ok, 0], z[1][ok, 0], seen, co[ok], year[ok])},
            "within economies": {"relations": own, "forecast on the level of the total": inside(level, mean), "level and last-year change together, unit of the panel": {m: inner(level, z[1][:, 0], t[m]["forecast"], co, year) for m in M},
                                 "level part of the total, unit of the panel": {m: (lambda g, k: {"value": (np.array(g["value"]) / k).tolist(), "both": (np.array(g["both"]) / k).tolist()})(inside(level, t[m]["owen"][:, 0, 0]), bf.within(level, co).std() / level.std()) for m in M}},
            "third quarters, level and last-year change together": (lambda i, z3, t3: {m: joint(z3[0][:, 0], z3[1][:, 0], t3[m]["forecast"], d["country"][i], d["end"][i] // 4) for m in M})(*reading(s, "stored", d))}


if __name__ == "__main__":
    from joblib import Parallel, delayed

    d, s, q = cm.load(), load(), qr.load()
    assert np.array_equal(s["stored_idx"], q["idx"])
    gap = {m: float(np.abs(s[f"stored_{m}_owen"] - q[f"{m}_owen"]).max()) for m in M}
    print("largest gap with the stored parts", gap)
    assert max(gap.values()) < 1e-4
    names = ("stored", *rb.DRAWS, "near", "own", "quarters")
    res = dict(zip(names, Parallel(7)(delayed(table)(s, n, d) for n in names)))
    (HERE / "robust.json").write_text(json.dumps({"gap with the stored parts": gap, "verdict": verdict(res), "beside, after scoring": beside(s, d), "level beside the past of the economy, after the review of r17": usual(s, d), "recent rise, after the review of r15": dict(zip(names, Parallel(7)(delayed(rise)(s, n, d) for n in names))), "readings": res}, indent=1) + "\n")
    print(json.dumps(verdict(res), indent=1))
