"""Hybrid explanation: Shapley values, integrated gradients and layer-wise relevance over an unrestricted forecaster that uses the six inputs.

PYTHONPATH=../../../src python hybrid.py     writes hybrid.json.  Rule fixed in the task log (L51) before computing.

The forecaster is the mean of the boosted trees and TimeXer.  Five readings of each part: Shapley and path of both, relevance of TimeXer.  The
value of the hybrid is the mean of the two Shapley values, so it adds up to the forecast; a reason is firm when the five readings give its sign."""
import json
from collections import Counter
from pathlib import Path

import common as cm
import exact
import explain as ex
import methods as me
import numpy as np

HERE, YEARS, V, H4 = Path(__file__).resolve().parent, range(2008, 2026), list(cm.GROUPS), 3
READINGS = ("trees shapley", "trees path", "timexer shapley", "timexer path", "timexer lrp")
DRAWS = 2000


def readings():
    """Parts [cases, groups, horizons] by reading, and the cases."""
    old = lambda k, key: np.concatenate([np.load(cm.CACHE / f"multi-output-shapley/{k}-{y}.npz")[key] for y in YEARS])
    new = lambda k, key: np.concatenate([np.load(me.STORE / f"{k}-{y}.npz")[key] for y in YEARS])
    assert np.array_equal(old("trees", "idx"), new("trees", "idx")) and np.array_equal(old("trees", "idx"), new("timexer", "idx"))
    p = {f"{k} shapley": old(k, "phi") for k in ("trees", "timexer")} | {f"{k} path": new(k, "path") for k in ("trees", "timexer")} | {"timexer lrp": new("timexer", "lrp")}
    return p, new("trees", "idx"), (old("trees", "base") + old("timexer", "base")) / 2, (old("trees", "forecast") + old("timexer", "forecast")) / 2


def hybrid(p):
    """Value, and whether every reading gives its sign."""
    value = (p["trees shapley"] + p["timexer shapley"]) / 2
    return value, np.all([np.sign(p[r]) == np.sign(value) for r in READINGS], 0)


def tenth(size):
    """Input, horizon and tenth of size of each part of [cases, groups, horizons]."""
    rank = size.argsort(0).argsort(0) * 10 // len(size)
    return rank + 10 * (np.arange(size.shape[1])[:, None] + size.shape[1] * np.arange(size.shape[2]))


def weights(unit, year, rng):
    u, t = (np.unique(q, return_inverse=True)[1] for q in (unit, year))
    draw = lambda k: np.bincount(rng.integers(0, k.max() + 1, k.max() + 1), minlength=k.max() + 1)[k].astype(float)
    return draw(u), draw(u) * draw(t)


def interval(stat, unit, year):
    """Value of stat(weights), with intervals over economies and over economies and years."""
    rng = np.random.default_rng(0)
    a = np.array([[stat(w) for w in weights(unit, year, rng)] for _ in range(DRAWS)])
    q = np.nanpercentile(a, [2.5, 97.5], 0)
    return {"value": float(stat(np.ones(len(unit)))), "economies": q[:, 0].tolist(), "both": q[:, 1].tolist()}


def matched(flag, right, cell, keep, unit, year):
    """Share of `right` among flagged parts and among the others, and their difference inside cells of input, horizon and size."""
    i, j, h = np.nonzero(keep)
    f, r, c = flag[i, j, h].astype(float), right[i, j, h].astype(float), np.unique(cell[i, j, h], return_inverse=True)[1]
    n = np.bincount(c)
    f0, r0 = f - (np.bincount(c, f) / n)[c], r - (np.bincount(c, r) / n)[c]
    return {"parts": len(f), "flagged": float(f.mean()), "right_if_flagged": float(r[f > 0].mean()), "right_otherwise": float(r[f == 0].mean()),
            "difference_at_equal_size": interval(lambda w: (w[i] @ (f0 * r0)) / (w[i] @ (f0 * f0)), unit, year)}


def rivals(p, value, firm, right, unit, year):
    """Share of right signs among firm parts, minus that of as many parts of each input and horizon chosen by size, or by size where the two Shapley values agree."""
    size, two = np.abs(value), np.sign(p["trees shapley"]) == np.sign(p["timexer shapley"])
    out = {}
    for name, score in (("largest", size), ("largest where both Shapley values agree", size + 1e3 * two)):
        pick = np.zeros_like(firm)
        for j in range(firm.shape[1]):
            for h in range(firm.shape[2]):
                pick[np.argsort(-score[:, j, h])[:firm[:, j, h].sum()], j, h] = True
        g = lambda w, m: (w[:, None, None] * m * right).sum() / (w[:, None, None] * m).sum()
        out[name] = interval(lambda w: g(w, firm) - g(w, pick), unit, year) | {"right": float(right[pick].mean())}
    return out


def study(p, value, firm, truth, unit, year):
    right, cell, two = np.sign(value) == np.sign(truth), tenth(np.abs(value)), np.sign(p["trees shapley"]) == np.sign(p["timexer shapley"])
    res = {}
    for name, hs in (("four_quarters", [H4]), ("all_horizons", range(4))):
        on = np.zeros(value.shape, bool)
        on[:, :, list(hs)] = True
        s = lambda a: a[:, :, list(hs)]
        res[name] = {"firm": matched(firm, right, cell, on, unit, year), "five_readings_where_both_shapley_agree": matched(firm, right, cell, on & two, unit, year),
                     "minus_rivals_of_equal_coverage": rivals({k: s(v) for k, v in p.items()}, s(value), s(firm), s(right), unit, year)}
    return res


def known(d):
    K = [np.load(me.STORE / f"known-{y}.npz") for y in me.YEARS]
    q = {n.replace("__", " "): np.concatenate([k[n] for k in K]) for n in K[0].files if n not in ("idx", "sd")}
    i = np.concatenate([k["idx"] for k in K])
    return study(q, *hybrid(q), q["real"], d["country"][i], d["end"][i] // 4)


def reports(p, value, firm, idx, d):
    """Parts against the direction that the reports state for their input."""
    e = ex.load(("trees", "timexer"))
    res = {}
    at = {i: k for k, i in enumerate(idx)}
    rows = []
    for name, reader in (("recent", "both"), ("historical", "claude-opus-5-6")):
        i, said, doc = ex.with_reports(e, e["phi"][..., H4], name, reader)
        k = np.array([at.get(q, -1) for q in e["idx"][i]])
        rows.append((k[k >= 0], np.array(said)[k >= 0], doc[k >= 0]))
    for name, (k, said, doc) in zip(("recent", "historical", "together"), (*rows, [np.concatenate(q) for q in zip(*rows)])):
        year, co = d["end"][idx[k]] // 4, d["country"][idx[k]]
        stated = np.isin(said, ("rise", "fall")) & (doc != 0)
        v, f = value[k][..., H4], firm[k][..., H4]
        same = lambda a, b: np.sign(a) == np.sign(b)
        swapped = np.full(v.shape, np.nan)
        for a in range(len(k)):
            for j in range(6):
                peers = np.flatnonzero((year == year[a]) & (co != co[a]) & stated[:, j])
                if stated[a, j] and len(peers):
                    swapped[a, j] = same(v[a, j], doc[peers, j]).mean()
        r = res[name] = {"cases": len(k), "stated": dict(zip(V, stated.sum(0).tolist()))}
        for cols, js in (("all inputs", range(6)), ("without total", range(1, 6))):
            on = np.zeros_like(stated)
            on[:, list(js)] = stated[:, list(js)]
            cell = tenth(np.abs(v)[..., None])[..., 0]
            r[cols] = {"firm": matched(f[..., None], same(v, doc)[..., None], cell[..., None], on[..., None], co, year)}
            gain = np.where(on, same(v, doc) - swapped, np.nan)
            g = lambda w, m: np.nansum(w[:, None] * np.where(m, gain, np.nan)) / (w[:, None] * (m & ~np.isnan(gain))).sum()
            r[cols] |= {"own_minus_exchanged_reports": {"firm": interval(lambda w: g(w, f), co, year), "other": interval(lambda w: g(w, ~f), co, year), "firm_minus_other": interval(lambda w: g(w, f) - g(w, ~f), co, year)}}
            js = list(js)
            b = ex.within(doc[:, js].sum(1), year)
            read = {n: p[n][k][..., H4] for n in READINGS} | {"mean of the two shapley": v, "firm parts": v * f, "other parts": v * ~f, "trees": p["trees shapley"][k][..., H4]}
            a = {n: ex.within(q[:, js].sum(1), year) for n, q in read.items()}
            c = lambda w, x: (lambda x, y: (w @ (x * y)) / np.sqrt((w @ x**2) * (w @ y**2)))(x - w @ x / w.sum(), b - w @ b / w.sum())
            r[cols] |= {"contrast_correlation": {n: interval(lambda w: c(w, x), co, year) for n, x in a.items()}, "firm_parts_minus_all_parts": interval(lambda w: c(w, a["firm parts"]) - c(w, a["mean of the two shapley"]), co, year)}
    return res


def relations(p, value, idx, d):
    """Slopes of each part on the level and on the change over four quarters of its input, in points by standard deviation of the input."""
    x = d["x"][idx][:, :, [cm.CHANNELS.index(c[0]) for c in cm.GROUPS.values()]]
    level, change, year, co, y = x[:, -1], x[:, -1] - x[:, -5], d["end"][idx] // 4, d["country"][idx], d["y"][idx]
    z = lambda a: (a - np.nanmean(a, 0)) / np.nanstd(a, 0)
    level, change, out = z(level), z(change), {}

    def slopes(w, X, t):
        X = np.column_stack([np.ones(len(X)), X])
        return np.linalg.lstsq(X * np.sqrt(w)[:, None], t * np.sqrt(w), rcond=None)[0][1:]

    for j, v in enumerate(V):
        out[v] = {}
        ok = ~np.isnan(level[:, j] + change[:, j])
        X = np.column_stack([level[:, j], change[:, j]])
        for h in range(4):
            r = np.array([slopes(np.ones(ok.sum()), X[ok], p[n][ok, j, h]) for n in READINGS])
            rng = np.random.default_rng(0)
            B = np.array([[slopes(w[ok], X[ok], value[ok, j, h]) for w in weights(co, year, rng)] for _ in range(500)])
            q = np.percentile(B, [2.5, 97.5], 0)
            seen = ok & ~np.isnan(y[:, h]) & ~np.isnan(level[:, 0] + change[:, 0])
            Z = X if j == 0 else np.column_stack([X, level[:, 0], change[:, 0]])
            rng = np.random.default_rng(0)
            D = np.percentile([slopes(weights(co, year, rng)[1][seen], Z[seen], y[seen, h])[:2] for _ in range(500)], [2.5, 97.5], 0)
            got = slopes(np.ones(ok.sum()), X[ok], value[ok, j, h])
            data = slopes(np.ones(seen.sum()), Z[seen], y[seen, h])[:2]
            for k, what in enumerate(("level", "change")):
                out[v].setdefault(what, []).append({"slope": float(got[k]), "economies": q[:, 0, k].tolist(), "both": q[:, 1, k].tolist(), "readings": r[:, k].tolist(),
                                                    "firm": bool(np.all(np.sign(r[:, k]) == np.sign(got[k])) and q[0, 1, k] * q[1, 1, k] > 0), "in_the_data": [float(data[k]), *D[:, k].tolist()],
                                                    "by_group": {g: float(slopes(np.ones(m.sum()), X[m], value[m, j, h])[k]) for n, g in enumerate(d["regions"]) if (m := ok & (d["region"][idx] == n)).sum() > 20}})
    return out


def origins(value, idx, d):
    """Do economies of one date with the same documented origin of the change in activity have closer reasons?"""
    rows = [{r["id"]: r["answer"]["origin"]["cause"] for r in map(json.loads, (HERE.parent / f"analogy-context/{m}.jsonl").read_text().splitlines()) if r["variant"] == "a"} for m in ("claude-opus-5-6", "gpt-6.3-astra", "gemini-helium-medium")]
    label = {i: c for i in rows[0] if (t := Counter(r.get(i) for r in rows).most_common(1)[0]) and t[1] > 1 and (c := t[0]) not in (None, "no_evidence")}
    name = [f"{d['names'][d['country'][i]]}-{d['end'][i]}" for i in idx]
    m = np.array([n in label for n in name])
    a, lab, year = value[m][:, 1:, H4], np.array([label[n] for n, k in zip(name, m) if k]), d["end"][idx[m]] // 4
    a = ex.within(a, year)
    iu = np.triu_indices(len(a), 1)
    near, same_year = np.linalg.norm(a[iu[0]] - a[iu[1]], axis=1), year[iu[0]] == year[iu[1]]
    stat = lambda q: near[same_year & (q[iu[0]] != q[iu[1]])].mean() - near[same_year & (q[iu[0]] == q[iu[1]])].mean()
    rng, null = np.random.default_rng(0), []
    for _ in range(1999):
        q = lab.copy()
        for t in np.unique(year):
            q[year == t] = rng.permutation(q[year == t])
        null.append(stat(q))
    return {"cases": int(m.sum()), "labels": Counter(lab.tolist()), "farther_with_another_origin": float(stat(lab)), "p": float((1 + sum(np.array(null) >= stat(lab))) / 2000)}


if __name__ == "__main__":
    d = cm.load()
    p, idx, base, forecast = readings()
    value, firm = hybrid(p)
    unit, year = d["country"][idx], d["end"][idx] // 4
    res = {"cases": len(idx), "sum_gap": float(np.abs(base + value.sum(1) - forecast).max()), "firm_by_input_and_horizon": dict(zip(V, firm.mean(0).tolist())), "firm_share_of_weight": (np.abs(value) * firm).sum((0, 1)).__truediv__(np.abs(value).sum((0, 1))).tolist()}
    res["known"] = known(d)
    e = exact.load()
    at = {i: k for k, i in enumerate(e["idx"])}
    m = np.array([i in at for i in idx])
    res["exact_forecaster"] = study({k: v[m] for k, v in p.items()}, value[m], firm[m], e["phi"][[at[i] for i in idx[m]]], unit[m], year[m])
    res["reports"] = reports(p, value, firm, idx, d)
    res["relations"] = relations(p, value, idx, d)
    res["origins"] = origins(value, idx, d)
    (HERE / "hybrid.json").write_text(json.dumps(res, indent=1) + "\n")
