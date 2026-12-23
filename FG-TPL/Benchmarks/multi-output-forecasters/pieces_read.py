"""Reads the store of pieces.py by the rule of L52 and writes pieces.json.  PYTHONPATH=../../../src python pieces_read.py"""
import json
import re
from pathlib import Path

import common as cm
import explain as ex
import hybrid as hy
import numpy as np
import pieces as pc

V, H4 = list(cm.GROUPS), 3


def load():
    q = [np.load(pc.STORE / f"{y}.npz") for y in pc.YEARS]
    return {k: np.concatenate([a[k] for a in q]) for k in q[0].files}


def placed(shapley, shape):
    """The part of each input spread over its pieces as `shape`, which is completed in proportion to its size so that the pieces add up to the part."""
    size = np.abs(shape)
    total = size.sum(2, keepdims=True)
    return shape + (shapley[:, :, None] - shape.sum(2, keepdims=True)) * np.where(total > 0, size / np.where(total > 0, total, 1), 1 / shape.shape[2])


def couplings(q):
    """Readings of the pieces [cases, inputs, pieces, horizons] by model."""
    t, n = q["trees_owen"].sum(2), q["timexer_owen"].sum(2)
    third = lambda s: np.repeat(s[:, :, None] / 3, 3, 2)
    a, b = placed(n, q["timexer_path"]), placed(n, q["timexer_lrp"])
    return {"trees": {"thirds": third(t), "path": q["trees_path"], "shapley with path": placed(t, q["trees_path"])},
            "timexer": {"thirds": third(n), "path": q["timexer_path"], "lrp": q["timexer_lrp"], "shapley with path": a, "shapley with lrp": b, "shapley with both": (a + b) / 2}}


def error(q, co, year):
    out = {}
    for m, reads in couplings(q).items():
        ref = q[f"{m}_owen"]
        size = np.abs(ref).mean()
        miss = {k: np.abs(v - ref).mean((1, 2)) / size for k, v in reads.items()}
        mean = lambda a: hy.interval(lambda w: (w @ a.mean(1)) / w.sum(), co, year)
        out[m] = {"mean_size_of_a_piece": float(size), "error_over_size": {k: mean(v) for k, v in miss.items()}, "by_horizon": {k: v.mean(0).tolist() for k, v in miss.items()},
                  "correlation": {k: float(np.mean([np.corrcoef(v[:, j, p, h], ref[:, j, p, h])[0, 1] for j in range(6) for p in range(3) for h in range(4)])) for k, v in reads.items() if k != "thirds"},
                  "minus": {f"{a} - {b}": mean(miss[a] - miss[b]) for a in miss if a.startswith("shapley") for b in ("path", "lrp", "thirds", "shapley with path") if b in miss and a != b}}
    return out


def with_reports(q, idx, d):
    """Reports against the whole part of an input and against its last-year piece, for the mean of both models, four quarters ahead."""
    c = couplings(q)
    read = {"exact pieces": (q["trees_owen"] + q["timexer_owen"]) / 2, "coupled": (c["trees"]["shapley with path"] + c["timexer"]["shapley with both"]) / 2}
    parts = {"whole part": read["exact pieces"].sum(2)} | {f"{p}, {k}": v[:, :, i] for k, v in read.items() for i, p in enumerate(pc.PIECES)}
    e = ex.load(("trees", "timexer"))
    m = np.isin(e["idx"], idx)
    e = {k: v[m] for k, v in e.items()}
    assert np.array_equal(e["idx"], idx)
    rows = {n: ex.with_reports(e, e["phi"][..., H4], n, r)[:2] for n, r in (("recent", "both"), ("historical", "claude-opus-5-6"))}
    rows["together"] = tuple(np.concatenate(z) for z in zip(*rows.values()))
    out = {}
    for name, (k, said) in rows.items():
        year, co, r = e["year"][k], d["country"][idx[k]], {}
        for n, phi in parts.items():
            phi = phi[..., H4]
            eff = {y: ex.effects(e, phi, y) for y in np.unique(year)}
            doc = np.array([ex.eb.report_vector(s, eff[y]) for s, y in zip(said, year)])
            stated, a = np.isin(said, ("rise", "fall")) & (doc != 0), phi[k]
            gain, same = np.full(a.shape, np.nan), np.sign(a) == np.sign(doc)
            for i, j in zip(*np.nonzero(stated)):
                peers = np.flatnonzero((year == year[i]) & (co != co[i]) & stated[:, j])
                if len(peers):
                    gain[i, j] = same[i, j] - (np.sign(a[i, j]) == np.sign(doc[peers, j])).mean()
            r[n] = {}
            for cols, js in (("all inputs", list(range(6))), ("without total", list(range(1, 6)))):
                g, ok = np.nan_to_num(gain[:, js]).sum(1), (~np.isnan(gain[:, js])).sum(1)
                x, b = ex.within(a[:, js].sum(1), year), ex.within(doc[:, js].sum(1), year)
                corr = lambda w: (lambda x, b: (w @ (x * b)) / np.sqrt((w @ x**2) * (w @ b**2)))(x - w @ x / w.sum(), b - w @ b / w.sum())
                r[n][cols] = {"same_sign": float(same[:, js][stated[:, js]].mean()), "own_minus_exchanged": hy.interval(lambda w: (w @ g) / (w @ ok), co, year), "contrasts": hy.interval(corr, co, year)}
            r[n]["by_input"] = {v: [int((~np.isnan(gain[:, j])).sum()), float(np.nanmean(gain[:, j]))] for j, v in enumerate(V) if (~np.isnan(gain[:, j])).sum() > 9}
        out[name] = r
    return out


def relations(q, idx, d):
    """Slope of the level piece on the level and of the last-year piece on the change over the last year, by standard deviation of the input."""
    c = couplings(q)
    reads = {"trees exact": q["trees_owen"], "trees coupled": c["trees"]["shapley with path"], "timexer exact": q["timexer_owen"], "timexer with path": c["timexer"]["shapley with path"], "timexer with lrp": c["timexer"]["shapley with lrp"]}
    value = (q["trees_owen"] + q["timexer_owen"]) / 2
    x = d["x"][idx][:, :, [cm.CHANNELS.index(g[0]) for g in cm.GROUPS.values()]]
    at, year, co = (x[:, -1], x[:, -1] - x[:, -5]), d["end"][idx] // 4, d["country"][idx]
    out = {}
    for p, z in enumerate(at):
        z = (z - np.nanmean(z, 0)) / np.nanstd(z, 0)
        for j, v in enumerate(V):
            ok = ~np.isnan(z[:, j])
            u = np.where(ok, z[:, j], 0)
            for h in range(4):
                s = lambda w, t: (lambda w: (w @ (u * t) / w.sum() - (w @ u) * (w @ t) / w.sum() ** 2) / (w @ u**2 / w.sum() - (w @ u / w.sum()) ** 2))(w * ok)
                r = {n: float(s(np.ones(len(u)), a[:, j, p, h])) for n, a in reads.items()}
                i = hy.interval(lambda w: s(w, value[:, j, p, h]), co, year)
                fit = [np.corrcoef(u[ok], a[ok, j, p, h])[0, 1] for a in reads.values()]
                out.setdefault(pc.PIECES[p], {}).setdefault(v, []).append(i | {"readings": r, "correlations": np.round(fit, 3).tolist(), "firm": bool(len({np.sign(k) for k in (*r.values(), i["value"])}) == 1 and i["both"][0] * i["both"][1] > 0),
                    "by_group": {g: float(s((d["region"][idx] == n).astype(float), value[:, j, p, h])) for n, g in enumerate(d["regions"])}})
    return out


def by_september(ids, said, study):
    """The statements whose document is dated no later than September of the origin year; an undated document does not count."""
    A = {r["id"]: r["answer"]["variables"] for r in map(json.loads, (Path(__file__).resolve().parents[1] / f"evidence-rag-{study}/claude-opus-5-6.jsonl").read_text().splitlines())}
    season, out = {"winter": 2, "spring": 5, "summer": 7, "autumn": 11}, np.array(said, object)
    for i, n in enumerate(ids):
        for j, v in enumerate(V):
            name, year = A[n][v]["document"], int(n[-4:])
            m, w = re.search(r"(\d{4})-(\d\d)", name), re.search(r"(winter|spring|summer|autumn) (\d{4})", name)
            at = (int(m[1]), int(m[2])) if m else (int(w[2]), season[w[1]]) if w else (year + 1, 1)
            if at > (year, 9):
                out[i, j] = "not_stated"
    return out


def checks(q, idx, d, early=False):
    """Added after the results of L52: paired gain of the last-year piece, reports exchanged within the year, and the ceiling with the directions of the data."""
    c = couplings(q)
    piece = ((c["trees"]["shapley with path"] + c["timexer"]["shapley with both"]) / 2)[:, :, 1, H4]
    whole = ((q["trees_owen"] + q["timexer_owen"]) / 2).sum(2)[..., H4]
    e = ex.load(("trees", "timexer"))
    m = np.isin(e["idx"], idx)
    e = {k: v[m] for k, v in e.items()}
    rows = [ex.with_reports(e, e["phi"][..., H4], n, r)[:2] for n, r in (("recent", "both"), ("historical", "claude-opus-5-6"))]
    if early:
        rows = [(i, by_september([f"{c}-{y}" for c, y in zip(e["country"][i], e["year"][i])], s, n)) for (i, s), n in zip(rows, ("recent", "historical"))]
    k, said = (np.concatenate(z) for z in zip(*rows))
    year, co, out = e["year"][k], d["country"][idx[k]], {}
    for cols, js in (("all inputs", list(range(6))), ("without total", list(range(1, 6)))):
        pair = []
        for phi in (piece, whole):
            eff = {y: ex.effects(e, phi, y) for y in np.unique(year)}
            vec = lambda words: ex.within(np.array([ex.eb.report_vector(s, eff[y]) for s, y in zip(words, year)])[:, js].sum(1), year)
            pair.append((ex.within(phi[k][:, js].sum(1), year), vec(said), vec(e["word"][k])))
        corr = lambda w, x, b: (lambda x, b: (w @ (x * b)) / np.sqrt((w @ x**2) * (w @ b**2)))(x - w @ x / w.sum(), b - w @ b / w.sum())
        rng, one, null = np.random.default_rng(0), np.ones(len(k)), []
        for _ in range(1999):
            i = np.arange(len(k))
            for t in np.unique(year):
                i[year == t] = rng.permutation(i[year == t])
            null.append(corr(one, pair[0][0], pair[0][1][i]))
        got = corr(one, *pair[0][:2])
        out[cols] = {"statements": int(np.isin(said[:, js], ("rise", "fall")).sum()), "last_year": hy.interval(lambda w: corr(w, *pair[0][:2]), co, year), "whole": hy.interval(lambda w: corr(w, *pair[1][:2]), co, year),
                     "last_year_minus_whole": hy.interval(lambda w: corr(w, *pair[0][:2]) - corr(w, *pair[1][:2]), co, year), "p_exchanged_within_the_year": float((1 + (np.array(null) >= got).sum()) / 2000),
                     "ceiling_with_the_data": hy.interval(lambda w: corr(w, pair[0][0], pair[0][2]), co, year)}
    return out


def outcomes(idx, d):
    """Slope of the observed change on the level and on the last-year change of each input, one at a time."""
    x = d["x"][idx][:, :, [cm.CHANNELS.index(g[0]) for g in cm.GROUPS.values()]]
    year, co, out = d["end"][idx] // 4, d["country"][idx], {}
    for p, z in enumerate((x[:, -1], x[:, -1] - x[:, -5])):
        z = (z - np.nanmean(z, 0)) / np.nanstd(z, 0)
        for j, v in enumerate(V):
            for h in range(4):
                y = d["y"][idx][:, h]
                ok = ~np.isnan(z[:, j] + y)
                u, t = np.where(ok, z[:, j], 0), np.where(ok, y, 0)
                s = lambda w: (lambda w: (w @ (u * t) / w.sum() - (w @ u) * (w @ t) / w.sum() ** 2) / (w @ u**2 / w.sum() - (w @ u / w.sum()) ** 2))(w * ok)
                out.setdefault(pc.PIECES[p], {}).setdefault(v, []).append(hy.interval(s, co, year))
    return out


if __name__ == "__main__":
    d, q = cm.load(), load()
    idx = q.pop("idx")
    co, year = d["country"][idx], d["end"][idx] // 4
    size = np.abs((q["trees_owen"] + q["timexer_owen"]) / 2).mean(0)
    res = {"cases": len(idx), "mean_size": {v: {p: size[j, i].tolist() for i, p in enumerate(pc.PIECES)} for j, v in enumerate(V)}, "error": error(q, co, year), "reports": with_reports(q, idx, d), "relations": relations(q, idx, d), "checks": checks(q, idx, d), "checks_reports_by_september": checks(q, idx, d, True), "outcomes": outcomes(idx, d)}
    (Path(__file__).resolve().parent / "pieces.json").write_text(json.dumps(res, indent=1) + "\n")
