"""Exact Shapley values for the amount, integrated gradients and layer-wise relevance to confirm its sign, reports for its movement.  Rule in the task log (L124).

A reason is *confirmed* when its readings give one sign: the exact part and the path of the trees and of the transformer.  Relevance in the
transformer was tried as a fifth reading and left out by the rule of L129 (`without relevance` holds the results of the text).  PYTHONPATH=../../../src python triad.py     reads stored parts only and writes triad.json"""
import json
from pathlib import Path

import autumn_reading as ar
import common as cm
import hybrid as hy
import numpy as np
import pieces_read as pr
import quarters as qu
import quarters_read as qr
import robust as rb
import robust_read as rr

HERE, V, H4, LAST = Path(__file__).resolve().parent, qr.V, 3, 1
OTHERS = (*rb.DRAWS, "near", "own")  # the same cases, with the pieces left out filled in another way
VIEWS = {"four quarters": (H4,), "four horizons": tuple(range(4))}


def readings(q):
    """The five readings of every piece [cases, inputs, pieces, horizons]."""
    return {"trees exact": q["trees_owen"], "trees path": qr.pieces(q[f"trees_path{max(qu.TREE_STEPS)}"]), "transformer exact": q["timexer_owen"],
            "transformer path": qr.pieces(q[f"timexer_path{max(qu.NET_STEPS)}"]), "transformer relevance": qr.pieces(q["timexer_lrp"])}


def confirmed(reads, value, names=None):
    """Whether the named readings (all five by default) give the sign of `value`."""
    return np.all([np.sign(reads[n]) == np.sign(value) for n in names or reads], 0) & (value != 0)


def kept(value, idx, others):
    """Whether the sign of each part is the same in every other filling that has the case; `others` = pairs of cases and parts."""
    out = np.ones(value.shape, bool)
    at = {i: k for k, i in enumerate(idx)}
    for cases, parts in others:
        k = np.array([at[i] for i in cases])
        out[k] &= np.sign(parts) == np.sign(value[k])
    return out


def chosen(flag, score):
    """As many parts as `flag` has in each input and horizon, those of the largest score; arrays [cases, inputs, horizons]."""
    out = np.zeros_like(flag)
    for j in range(flag.shape[1]):
        for h in range(flag.shape[2]):
            out[np.argsort(-score[:, j, h], kind="stable")[:flag[:, j, h].sum()], j, h] = True
    return out


def stability(value, flag, two, stable, co, year):
    """Share of stable parts, confirmed against other; arrays [cases, inputs, horizons]."""
    cell, out = hy.tenth(np.abs(value)), {}
    for name, hs in VIEWS.items():
        on = np.zeros(value.shape, bool)
        on[..., list(hs)] = value[..., list(hs)] != 0
        share = lambda w, m: (w[:, None, None] * (m & on) * stable).sum() / (w[:, None, None] * (m & on)).sum()
        rivals = {"by size": chosen(flag & on, np.abs(value) * on), "by size where the exact values agree": chosen(flag & on, (np.abs(value) + 1e3 * two) * on)}
        out[name] = {"confirmed against other": hy.matched(flag, stable, cell, on, co, year), "where the two exact values agree": hy.matched(flag, stable, cell, on & two, co, year),
                     "minus rivals of equal number": {k: hy.interval(lambda w: share(w, flag) - share(w, r), co, year) | {"stable": float(stable[r & on].mean())} for k, r in rivals.items()}}
    return out


def implied(stated, change, part, year):
    """Sign that a stated movement gives to the last-year part, from the slope of the part on the change in the other years [cases, inputs]."""
    out = np.zeros(part.shape)
    for t in np.unique(year):
        here = year == t
        for j in range(part.shape[1]):
            ok = ~here & ~np.isnan(change[:, j])
            out[here, j] = np.sign(np.cov(change[ok, j], part[ok, j])[0, 1])
    return out * stated


def reports(rows, value, flag, change, co, year):
    """Do the sign of the last-year part and the one that its report implies agree more than with the reports of other economies of the year?"""
    word = {"rise": 1, "fall": -1}
    stated = np.array([word.get(r["stated"], 0) if r["class"] in ("documented", "states another movement") else 0 for r in rows]).reshape(len(value), len(V))
    said = implied(stated, change, value, year)
    same, less = np.full(value.shape, np.nan), np.full(value.shape, np.nan)
    for i, j in zip(*np.nonzero(stated)):
        # a report of another economy gives its direction to the relation of this input
        peers = np.flatnonzero((year == year[i]) & (co != co[i]) & (stated[:, j] != 0))
        same[i, j] = np.sign(value[i, j]) == said[i, j]
        if len(peers):
            less[i, j] = same[i, j] - (np.sign(value[i, j]) == said[peers, j]).mean()
    mean = lambda w, m: np.nansum(w[:, None] * np.where(m, less, np.nan)) / (w[:, None] * (m & ~np.isnan(less))).sum()
    on = ~np.isnan(less)
    cell = hy.tenth(np.abs(value)[..., None])
    return {"statements": int((stated != 0).sum()), "confirmed": int((flag & (stated != 0)).sum()), "equal sign": {"confirmed": float(np.nanmean(same[flag])), "other": float(np.nanmean(same[~flag]))},
            "own minus other economies": {"all": hy.interval(lambda w: mean(w, on), co, year), "confirmed": hy.interval(lambda w: mean(w, flag), co, year), "other": hy.interval(lambda w: mean(w, ~flag), co, year),
                                          "confirmed minus other": hy.interval(lambda w: mean(w, flag) - mean(w, ~flag), co, year)},
            "confirmed minus other at equal size": hy.matched(flag[..., None], np.nan_to_num(less)[..., None], cell, on[..., None], co, year)["difference_at_equal_size"]}


def when(q, co, year):
    """The exact last-year part placed in its four quarters by each shape, against the exact quarters of the cases that have them."""
    k, g, out = q["pick"], qu.PIECES["last year"], {}
    for m, shapes in {"trees": {"path": f"trees_path{max(qu.TREE_STEPS)}"}, "timexer": {"path": f"timexer_path{max(qu.NET_STEPS)}", "relevance": "timexer_lrp"}}.items():
        exact, total = q[f"{m}_atoms"][:, :, g], q[f"{m}_owen"][k][:, :, LAST]
        reads = {"equal split": np.repeat(total[:, :, None] / 4, 4, 2)} | {n: pr.placed(total, q[s][k][:, :, g]) for n, s in shapes.items()}
        if len(shapes) > 1:
            reads["both"] = np.mean([reads[n] for n in shapes], 0)
        out[m] = qr.compare(exact, reads, [(n, "equal split") for n in reads if n != "equal split"] + ([("both", "path")] if "both" in reads else []), co[k], year[k])
    return out


def grades(rows, value, flag, stable):
    """Evidence of each last-year reason: count, share of the weight of a case (mean of the cases) and share of stable parts."""
    weight = np.abs(value) / np.abs(value).sum(1, keepdims=True)
    said = np.array([r["class"] == "documented" for r in rows]).reshape(value.shape)
    sets = {"confirmed and documented": flag & said, "confirmed only": flag & ~said, "documented only": ~flag & said, "open": ~flag & ~said}
    return {k: {"reasons": int(m.sum()), "weight": float((weight * m).sum(1).mean()), "stable": float(stable[m].mean())} for k, m in sets.items()}


def covered(rows, answers, quarters, co, year):
    """Share of the amount of each documented reason in the quarters of its quote, less the share of the quarters covered; `quarters` = [cases, inputs, 4]."""
    got, share, unit, when_ = [], [], [], []
    for n, r in enumerate(rows):
        i, j = divmod(n, len(V))
        if r["class"] != "documented":
            continue
        a = next((x for x in (m[r["case"]]["variables"][r["input"]] for m in answers) if x["quote"] == r["quote"]), None)
        if a is None or not a["from_quarter"] or not a["to_quarter"]:
            continue
        lo, hi = (4 * int(a[k][:4]) + int(a[k][-1]) - 1 for k in ("from_quarter", "to_quarter"))
        on = np.array([lo <= t <= hi for t in range(4 * year[i] - 1, 4 * year[i] + 3)])  # fourth quarter of the year before to the third of the origin
        size = np.abs(quarters[i, j])
        if on.any() and size.sum() > 0:
            got.append(size[on].sum() / size.sum()), share.append(on.mean()), unit.append(co[i]), when_.append(year[i])
    got, share, unit, when_ = map(np.array, (got, share, unit, when_))
    mean = lambda z: hy.interval(lambda w: (w @ z) / w.sum(), unit, when_)
    return {"reasons": len(got), "quarters covered": float(4 * share.mean()), "amount covered": mean(got), "less the share of quarters": mean(got - share)}


def main():
    d, q, s = cm.load(), qr.load(), rr.load()
    idx = q["idx"]
    co, year, value, reads = d["country"][idx], d["end"][idx] // 4, qr.value(q), readings(q)
    flag, two = confirmed(reads, value), confirmed(reads, value, ("trees exact", "transformer exact"))
    others = [(s[f"{n}_idx"], (s[f"{n}_trees_owen"] + s[f"{n}_timexer_owen"]) / 2) for n in OTHERS]
    stable = kept(value, idx, others)
    size = np.abs(value)
    res = {"cases": len(idx), "stored parts repeated, largest distance": float(np.abs((s["stored_trees_owen"] + s["stored_timexer_owen"]) / 2 - value).max())}
    for p, name in enumerate(qr.P[:2]):
        res[name] = {"confirmed by input and horizon": dict(zip(V, flag[:, :, p].mean(0).tolist())), "share of the weight confirmed": ((size * flag)[:, :, p].sum((0, 1)) / size[:, :, p].sum((0, 1))).tolist(),
                     "stability": stability(value[:, :, p], flag[:, :, p], two[:, :, p], stable[:, :, p], co, year)}
    rows = json.loads((HERE / "observed.json").read_text())["rows"]
    assert [r["case"] for r in rows[::len(V)]] == [f"{d['names'][c]}-{y}" for c, y in zip(co, year)]
    res["reports"] = reports(rows, value[:, :, LAST, H4], flag[:, :, LAST, H4], qr.moves(d, idx)[1], co, year)
    res["when"] = when(q, co, year)
    # the same mark without relevance (L129), and what relevance adds (L126)
    light = confirmed(reads, value, [n for n in reads if n != "transformer relevance"])
    change = qr.moves(d, idx)[1]
    res["without relevance"] = {name: stability(value[:, :, p], light[:, :, p], two[:, :, p], stable[:, :, p], co, year) for p, name in enumerate(qr.P[:2])}
    res["without relevance"]["reports"] = reports(rows, value[:, :, LAST, H4], light[:, :, LAST, H4], change, co, year)
    res["without relevance"]["grades"] = grades(rows, value[:, :, LAST, H4], light[:, :, LAST, H4], stable[:, :, LAST, H4])
    v, on, four = value[:, :, LAST], value[:, :, LAST] != 0, light[:, :, LAST]
    view = lambda hs: (lambda m: hy.matched(flag[:, :, LAST], stable[:, :, LAST], hy.tenth(np.abs(v)), on & four & m, co, year))(np.isin(np.arange(4), hs)[None, None])
    res["what relevance adds"] = {k: view(hs) for k, hs in VIEWS.items()}
    res["grades"] = grades(rows, v[..., H4], flag[:, :, LAST, H4], stable[:, :, LAST, H4])
    g = qu.PIECES["last year"]
    placed = sum(pr.placed(q[f"{m}_owen"][:, :, LAST], q[f"{m}_path{max(k)}"][:, :, g]) for m, k in (("trees", qu.TREE_STEPS), ("timexer", qu.NET_STEPS))) / 2
    answers = [{x["id"]: x["answer"] for x in map(json.loads, (HERE / f"autumn_{r}.jsonl").read_text().splitlines())} for r in ar.READERS]
    res["quarters of the quote"] = covered(rows, answers, placed[..., H4], co, year)
    (HERE / "triad.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
