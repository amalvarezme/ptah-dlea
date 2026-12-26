"""Reads the store of quarters.py and the reports by the rule of L59 and writes quarters.json.  PYTHONPATH=../../../src python quarters_read.py"""
import json
from pathlib import Path

import common as cm
import explain as ex
import hybrid as hy
import numpy as np
import pieces_read as pr
import quarters as qu
import score as sc

HERE, V, H4, P = Path(__file__).resolve().parent, list(cm.GROUPS), 3, list(qu.PIECES)
SHAPES = {"trees": ("path",), "timexer": ("path", "lrp")}


def load(kind=""):
    q = [np.load(qu.STORE / f"{kind}{y}.npz") for y in (qu.me.YEARS if kind == "known-" else qu.YEARS)]
    out = {k: np.concatenate([a[k] for a in q]) for k in q[0].files if k != "pick"}
    if not kind:
        out["pick"] = np.concatenate([n + a["pick"] for n, a in zip(np.cumsum([0, *(len(a["idx"]) for a in q)]), q)])
    return out


def pieces(a):
    """Atoms [cases, inputs, eight, horizons] added into level, last year and older."""
    return np.stack([a[:, :, g].sum(2) for g in qu.PIECES.values()], 2)


def equal(total, shape):
    return shape + (total - shape.sum(2))[:, :, None] / shape.shape[2]


def coupled(total, shapes):
    return np.mean([pr.placed(total, s) for s in shapes], 0)


def compare(ref, reads, pairs, co, year):
    """Error of each reading over the mean size of `ref`, for the mean of the horizons and for four quarters."""
    out = {}
    for name, at in (("mean of the horizons", slice(None)), ("four quarters", slice(H4, None))):
        size = np.abs(ref[..., at]).mean()
        miss = {k: np.abs(v - ref)[..., at].mean((1, 2, 3)) / size for k, v in reads.items()}
        i = lambda z: hy.interval(lambda w: (w @ z) / w.sum(), co, year)
        out[name] = {"error": {k: i(v) for k, v in miss.items()}, "minus": {f"{a} - {b}": i(miss[a] - miss[b]) for a, b in pairs}}
    return out


def same_totals(q, co, year):
    out = {}
    for m, kinds in SHAPES.items():
        ref = q[f"{m}_owen"]
        total, full = ref.sum(2), max(qu.TREE_STEPS if m == "trees" else qu.NET_STEPS)
        s = {k: pieces(q[f"{m}_{k}{full if k == 'path' else ''}"]) for k in kinds}
        reads = {"equal split": np.repeat(total[:, :, None] / 3, 3, 2), "raw": np.mean(list(s.values()), 0), "equal correction": np.mean([equal(total, v) for v in s.values()], 0), "coupling": coupled(total, s.values())}
        reads |= {f"raw {k}": v for k, v in s.items()} | {f"coupling, {k} only": pr.placed(total, v) for k, v in s.items()}
        out[m] = compare(ref, reads, [("coupling", b) for b in ("equal correction", "equal split", "raw", *(f"coupling, {k} only" for k in kinds))], co, year)
    return out


def same_cost(q, co, year):
    out, at = {}, q["pick"]
    for m, kinds in SHAPES.items():
        ref = q[f"{m}_atoms"]
        total = ref.sum(2)
        for steps in qu.TREE_STEPS if m == "trees" else qu.NET_STEPS:
            s = [q[f"{m}_{k}{steps if k == 'path' else ''}"][at] for k in kinds]
            draws = q[f"{m}_sampled{steps}"]
            fix = {"equal": lambda v: equal(total, v), "proportional": lambda v: pr.placed(total, v)}
            size = np.abs(ref).mean((0, 1, 2))
            cost = {k: np.mean([np.abs(g(draws[:, r]) - ref) for r in range(draws.shape[1])], 0) for k, g in fix.items()}
            best = min(cost, key=lambda k: (cost[k].mean((0, 1, 2)) / size).mean())
            mine, flat = np.abs(coupled(total, s) - ref), np.abs(np.mean([equal(total, v) for v in s], 0) - ref)
            split = np.abs(total[:, :, None] / qu.A - ref)
            res = {"passes of the shape": qu.passes(m, steps, 16), "orders of the rival": int(-(-qu.passes(m, steps, 16) // (qu.K * qu.A + 1))), "passes of the exact values": 16 * 32 * 256 * 6, "correction of the rival": best}
            for name, h in (("mean of the horizons", slice(None)), ("four quarters", slice(H4, None))):
                e = {k: v[..., h].mean((1, 2, 3)) / size[h].mean() for k, v in (("coupling", mine), ("equal correction", flat), ("equal split", split), ("sampling", cost[best]))}
                i = lambda z: hy.interval(lambda w: (w @ z) / w.sum(), co[at], year[at])
                res[name] = {"error": {k: i(v) for k, v in e.items()}, "minus": {f"coupling - {b}": i(e["coupling"] - e[b]) for b in ("equal correction", "equal split", "sampling")}}
            out[f"{m}, {steps} steps"] = res
    return out


def budgets(q, d):
    """Path with exact totals against the better of two samplings of nested Shapley values at the same passes, TimeXer (L60)."""
    b, ref, out = load("budget-"), q["timexer_atoms"], {}
    assert np.array_equal(b["idx"], q["idx"][q["pick"]])
    co, year, total, size = d["country"][b["idx"]], d["end"][b["idx"]] // 4, ref.sum(2), np.abs(ref).mean()
    e = lambda v: np.abs(v - ref).mean((1, 2, 3)) / size
    i = lambda z: hy.interval(lambda w: (w @ z) / w.sum(), co, year)
    for k in qu.BUDGET:
        rivals = {"sampling with the whole budget": np.mean([e(b[f"whole{k}"][:, r]) for r in range(qu.REPEATS)], 0)}
        rivals |= {f"exact totals and sampling, {n}": np.mean([e(g(total, b[f"added{k}"][:, r])) for r in range(qu.REPEATS)], 0) for n, g in (("equal", equal), ("proportional", pr.placed))}
        mine, best = e(pr.placed(total, b[f"path{k}"])), min(rivals, key=lambda n: rivals[n].mean())
        out[f"{k} steps"] = {"passes with the totals": 63 * 16 + k * 16 * 9, "coupling": float(mine.mean()), "rivals": {n: float(v.mean()) for n, v in rivals.items()}, "coupling - best rival": i(mine - rivals[best])}
    return out


def known(d):
    q = load("known-")
    co, year, out = d["country"][q["idx"]], d["end"][q["idx"]] // 4, {}
    for m, kinds in SHAPES.items():
        exact = q[f"{m}_owen"]
        total, s = exact.sum(2), [pieces(q[f"{m}_{k}"]) for k in kinds]
        reads = {"exact values of the model": exact, "coupling": coupled(total, s), "equal correction": np.mean([equal(total, v) for v in s], 0), "equal split": np.repeat(total[:, :, None] / 3, 3, 2), "raw": np.mean(s, 0)}
        out[m] = compare(q["real"], reads, [("coupling", b) for b in ("equal correction", "equal split", "raw", "exact values of the model")], co, year)
    return out


def value(q):
    """Exact parts of the mean forecaster [cases, inputs, pieces, horizons]: the mean of the nested Shapley values of its two models."""
    return (q["trees_owen"] + q["timexer_owen"]) / 2


def moves(d, idx):
    """Level and last-year change of the first series of each input."""
    x = d["x"][idx][:, :, [cm.CHANNELS.index(g[0]) for g in cm.GROUPS.values()]]
    return x[:, -1], x[:, -1] - x[:, -5]


def relations(q, d, co, year):
    path = {m: pieces(q[f"{m}_path{max(s)}"]) for m, s in (("trees", qu.TREE_STEPS), ("timexer", qu.NET_STEPS))}
    lrp, out = pieces(q["timexer_lrp"]), {}
    reads = {"trees exact": q["trees_owen"], "trees coupled": pr.placed(q["trees_owen"].sum(2), path["trees"]), "trees raw path": path["trees"], "timexer exact": q["timexer_owen"],
             "timexer coupled": coupled(q["timexer_owen"].sum(2), [path["timexer"], lrp]), "timexer raw path": path["timexer"], "timexer raw relevance": lrp}
    mean = value(q)
    for p, z in enumerate(moves(d, q["idx"])):
        z = (z - np.nanmean(z, 0)) / np.nanstd(z, 0)
        for j, v in enumerate(V):
            ok = ~np.isnan(z[:, j])
            u = np.where(ok, z[:, j], 0)
            s = lambda w, t: (lambda w: (w @ (u * t) / w.sum() - (w @ u) * (w @ t) / w.sum() ** 2) / (w @ u**2 / w.sum() - (w @ u / w.sum()) ** 2))(w * ok)
            for h in range(4):
                r, i = {n: float(s(np.ones(len(u)), a[:, j, p, h])) for n, a in reads.items()}, hy.interval(lambda w: s(w, mean[:, j, p, h]), co, year)
                out.setdefault(P[p], {}).setdefault(v, []).append(i | {"readings": r, "firm": bool(len({np.sign(k) for k in (*r.values(), i["value"])}) == 1 and i["both"][0] * i["both"][1] > 0),
                    "by_group": {g: float(s((d["region"][q["idx"]] == n).astype(float), mean[:, j, p, h])) for n, g in enumerate(d["regions"])}})
    return out


def documents(q, d):
    """Status of each last-year part four quarters ahead, by what the own reports state, and the weight that they document."""
    e = ex.load(("trees", "timexer"))
    m = np.isin(e["idx"], q["idx"])
    e = {k: v[m] for k, v in e.items()}
    assert np.array_equal(e["idx"], q["idx"])
    rows = {n: ex.with_reports(e, e["phi"][..., H4], n, r)[:2] for n, r in (("recent", "both"), ("historical", "claude-opus-5-6"))}
    early = {n: (i, pr.by_september([f"{a}-{b}" for a, b in zip(e["country"][i], e["year"][i])], s, n)) for n, (i, s) in rows.items()}
    join = lambda r: tuple(np.concatenate(z) for z in zip(*r.values()))
    change, part = moves(d, q["idx"])[1], value(q)[:, :, 1, H4]
    free = np.nan_to_num(np.abs(change / np.nanstd(change, 0)))
    out = {}
    for name, (k, said) in {**rows, "together": join(rows), "together, dated up to September": join(early)}.items():
        said, year, co, word = np.array(said, str), e["year"][k], d["country"][q["idx"][k]], e["word"][k]
        size, says = np.abs(part[k]), np.isin(said, ("rise", "fall", "stable"))
        right = says & (said == word)
        res = {"cases": len(k), "statements": int(says.sum()), "right": float(right[says].mean())}
        for cols, js in (("all inputs", slice(None)), ("without total", slice(1, None))):
            for weight, a in (("weight of the last-year parts", size), ("size of the change, no forecaster", free[k])):
                a = a[:, js] / np.maximum(a[:, js].sum(1, keepdims=True), 1e-12)
                own = (a * right[:, js]).sum(1)
                other = np.array([np.mean([(a[i] * (says[o, js] & (said[o, js] == word[i, js]))).sum() for o in np.flatnonzero((year == year[i]) & (co != co[i]))]) for i in range(len(k))])
                mean = lambda z: hy.interval(lambda w: (w @ z) / w.sum(), co, year)
                res.setdefault(cols, {})[weight] = {"documented": mean(own), "contradicted": float((a * (says & ~right)[:, js]).sum(1).mean()), "not stated": float((a * ~says[:, js]).sum(1).mean()), "own minus others": mean(own - other)}
        res["by input"] = {v: {"share of the weight": float((size[:, j] / size.sum(1)).mean()), "stated": float(says[:, j].mean()), "right if stated": float(right[says[:, j], j].mean()) if says[:, j].any() else None} for j, v in enumerate(V)}
        rank = np.full(size.shape, np.nan)
        for t in np.unique(year):
            on = year == t
            rank[on] = size[on].argsort(0).argsort(0) / max(on.sum() - 1, 1) - .5
        r0 = rank - np.stack([rank[year == t].mean(0) for t in year])
        res["stated more when the part is large"] = hy.interval(lambda w: (w[:, None] * r0 * says).sum() / (w[:, None] * r0**2).sum(), co, year)
        out[name] = res
    return out


def accuracy(d, more=()):
    """Errors of the forecaster of the text and of its rivals, `more` being other stored forecasts to set beside."""
    p, out = sc.predictions(cm.CACHE / "multi-output"), {}
    more = {k: p[k] for k in more}
    p = {"mean of trees and transformer": (p["trees/x"] + p["timexer/x"]) / 2, "same, total only": (p["trees/u"] + p["timexer/u"]) / 2, "sarima": p["sarima"], "no change": next(p[k] for k in p if "no_change" in k)} | more
    mine = next(iter(p))
    for name, ys in (("2012-2021", cm.DEV), ("2022-2025", cm.TEST)):
        m = np.isin(d["end"] // 4, [*ys])
        table, err, _ = sc.table(p, d, ys)
        out[name] = {"mae by horizon and path": {k: np.round(table[k]["mae"], 4).tolist() for k in p}, "minus": {}}
        for b in list(p)[1:]:
            z = (np.abs(p[mine] - d["y"]) - np.abs(p[b] - d["y"]))[m]
            ok = np.isfinite(z).all(1)
            r = lambda t: hy.interval(lambda w: (w @ t) / w.sum(), d["country"][m][ok], d["end"][m][ok] // 4)
            out[name]["minus"][b] = {"path, equal economies": np.asarray(sc.interval(err[mine][:, 4] - err[b][:, 4])).tolist(), "path, equal origins": r(z[ok].mean(1)), "four quarters, equal origins": r(z[ok][:, H4])}
    return out


if __name__ == "__main__":
    d, q = cm.load(), load()
    co, year = d["country"][q["idx"]], d["end"][q["idx"]] // 4
    old = pr.load()
    x = moves(d, q["idx"])[1][:, 0]
    seen = ~np.isnan(x)
    exact = value(q)
    was = (old["trees_owen"] + old["timexer_owen"]) / 2
    res = {"cases": len(co), "mean_size": {v: {p: np.abs(exact[:, j, k]).mean(0).round(4).tolist() for k, p in enumerate(P)} for j, v in enumerate(V)},
           "older piece of the total and the last-year change": {"before": float(np.corrcoef(was[:, 0, 2, H4][seen], x[seen])[0, 1]), "now": float(np.corrcoef(exact[:, 0, 2, H4][seen], x[seen])[0, 1])},
           "same_totals": same_totals(q, co, year), "same_cost": same_cost(q, co, year), "small_budgets": budgets(q, d), "known": known(d), "relations": relations(q, d, co, year), "documents": documents(q, d), "accuracy": accuracy(d)}
    level, move = exact[:, :, 0, H4], exact[:, :, 1, H4]
    res["level against last year"] = {v: {"opposite signs": float((np.sign(level[:, j]) != np.sign(move[:, j])).mean()), "cancelled": float(1 - np.abs(exact[:, j, :, H4].sum(1)).sum() / np.abs(exact[:, j, :, H4]).sum())} for j, v in enumerate(V)}
    (HERE / "quarters.json").write_text(json.dumps(res, indent=1))
