"""Checks with the 18 series: relevance propagation as a third method, the relations inside economies, the distance to the past mean, and the weight of what
the reports state.  Rules in the task log (L163, L168).

PYTHONPATH=../../../src python relevance.py run     relevance of the transformer for each year and seed; JOBS sets the processes
PYTHONPATH=../../../src python relevance.py read    reads stored parts only; writes relevance.json"""
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import common as cm
import full as fu
import hybrid as hy
import inputs as ip
import nets
import numpy as np
import observed as ob
import pieces_read as pr
import quarters as qu
import quarters_read as qr
import robust as rb
import robust_read as rr
import triad as tr
import wide as wd

HERE, STORE, KINDS, LEAST = Path(__file__).resolve().parent, cm.CACHE / "multi-output-relevance/parts", ("stored", *rb.DRAWS), 12


def run(year, k):
    """Relevance by atom [draws, cases, inputs, atoms, horizons] of one seed; its path has to repeat the stored one, so the network is the same."""
    file = STORE / f"{year}-net{k}.npz"
    if file.exists():
        return
    import torch

    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    plan, d = wd.layout("D"), ip.data("D")
    qu.OWNER, qu.K = plan[1], len(plan[0])
    d["atoms"] = qu.atoms(d["x"])
    fitted = dict(d)
    along = next(p for n, _, p in qu.forecasters(fitted, year, seeds=(nets.SEEDS[k],)) if n == "timexer")
    idx = np.flatnonzero((d["end"] // 4 == year) & (d["end"] % 4 == 2))
    at = {i: n for n, i in enumerate(idx)}
    out, path = np.zeros((len(KINDS), len(idx), qu.K, qu.A, cm.H)), np.zeros((len(idx), qu.K, qu.A, cm.H))
    for data, cases, pool in wd.split(d, idx, len(wd.FLOWS), rb.past(d, year, 2)):
        fill, fitted["x"], pos = wd.sources(data, year, 2, cases, pool, KINDS)[1], data["x"], [at[i] for i in cases]
        for n, name in enumerate(KINDS):
            p, r = along(cases, fill[name](cases[0])([0])[0], (24,) if n == 0 else (1,))
            out[n][pos] = r
            if n == 0:
                path[pos] = p[24]
    old = np.load(wd.STORE / f"D-{year}-net{k}-third.npz")
    gap = np.abs(np.stack([path[:, :, p].sum(2) for p in wd.PIECES], 2) - old["path"]).max()
    assert np.array_equal(old["idx"], idx) and gap < 1e-3  # the stored path may come from a GPU, in single precision; the path of another seed differs by 0.6 or more
    STORE.mkdir(parents=True, exist_ok=True)
    np.savez(file, idx=idx, lrp=out, gap=gap)
    print(file.name, flush=True)


def with_relevance(sure, lrp, value):
    """Reasons already confirmed whose sign relevance gives too."""
    return sure & (np.sign(lrp) == np.sign(value))


def third_method(d, p):
    """Relevance as one more condition of the mark, and as a way of dating the last-year part."""
    idx, z = p["idx"], [[np.load(STORE / f"{y}-net{k}.npz") for y in qu.YEARS] for k in range(3)]
    co, year = d["country"][idx], d["end"][idx] // 4
    assert np.array_equal(np.concatenate([a["idx"] for a in z[0]]), idx)
    atoms = np.mean([np.concatenate([a["lrp"] for a in q], 1) for q in z], 0)
    v, sure, stable = wd.marks(p)
    five = with_relevance(sure, np.stack([atoms.mean(0)[:, :, g].sum(2) for g in wd.PIECES], 2), v)
    two, out = (np.sign(p["trees"]["stored"]) == np.sign(p["timexer"]["stored"])) & (v != 0), {}
    for k, n in enumerate(fu.P):
        on, cell = v[:, :, k] != 0, hy.tenth(np.abs(v[:, :, k]))
        out[n] = {"confirmed, four quarters": {"two methods": float(sure[:, :, k, 3][on[..., 3]].mean()), "with relevance": float(five[:, :, k, 3][on[..., 3]].mean())},
                  "stability of the mark with relevance": tr.stability(v[:, :, k], five[:, :, k], two[:, :, k], stable[:, :, k], co, year),
                  "what relevance adds among the confirmed": {w: hy.matched(five[:, :, k], stable[:, :, k], cell, on & sure[:, :, k] & np.isin(np.arange(4), hs)[None, None], co, year) for w, hs in tr.VIEWS.items()}}
    q = [[np.load(wd.STORE / f"D-{y}-net{k}-dates.npz") for y in qu.YEARS] for k in range(3)]
    join = lambda n: np.mean([np.concatenate([a[n] for a in r]) for r in q], 0)  # noqa: E731
    at = {i: n for n, i in enumerate(idx)}
    pos = np.array([at[i] for i in np.concatenate([a["idx"] for a in q[0]])])
    total = p["timexer"]["draw0"][pos][:, :, fu.LAST]
    reads = {"path": pr.placed(total, join("path")[:, :, 2:]), "relevance": pr.placed(total, atoms[0][pos][:, :, 4:8]), "equal split": np.repeat(total[:, :, None] / 4, 4, 2)}
    out["dates"] = qr.compare(join("stored")[:, :, 2:], reads, [("relevance", "equal split"), ("relevance", "path")], co[pos], year[pos])
    return out


def past_mean(d, idx):
    """Mean level of the total rate of each economy in the years before the origin, nan with fewer than three years."""
    every, out = fu.moves(d, np.arange(len(d["end"])))[0][:, 0], np.full(len(idx), np.nan)
    for i, (c, y) in enumerate(zip(d["country"][idx], d["end"][idx] // 4)):
        before = every[(d["country"] == c) & (d["end"] < 4 * y)]
        if len(before) >= LEAST:
            out[i] = np.nanmean(before)
    return out


def weighted(value, d, idx):
    """Does the forecaster give more last-year weight to what the report of its economy states rightly than weights made without it?  First set of questions.

    Documented share of each case less that with the reports of the other economies of the year (`observed.gain`), with the parts and with the standardized changes as weights."""
    co, year, change = d["country"][idx], d["end"][idx] // 4, fu.moves(d, idx)[1][:, :fu.SIX]
    word = np.where(np.isnan(change), "unknown", np.where(change > .3, "rise", np.where(change < -.3, "fall", "stable")))
    seen, wide = json.loads((HERE / "observed.json").read_text())["rows"], json.loads((HERE / "autumn_record.json").read_text())["rows"]
    assert [r["case"] for r in seen[::fu.SIX]] == [r["case"] for r in wide[::fu.SIX]] == [f"{d['names'][c]}-{y}" for c, y in zip(co, year)]
    says = {"observed": [r["stated"] if r["class"] in ("documented", "states another movement") else "" for r in seen], "wide": [r["stated"] if r["quarters"] >= 2 else "" for r in wide]}
    free, out = np.nan_to_num(np.abs(change / np.nanstd(change, 0))), {}
    for name, said in says.items():
        said = np.array(said).reshape(-1, fu.SIX)
        a, b = (ob.gain(w, said == word, lambda i, p: said[p] == word[i], year, co)[1] for w in (np.abs(value), free))  # noqa: B023
        ok = ~np.isnan(a)
        mean = lambda z: hy.interval(lambda w: (w @ z[ok]) / w.sum(), co[ok], year[ok])  # noqa: E731, B023
        out[name] = {"forecaster": mean(a), "no forecaster": mean(b), "difference": mean(a - b)}
    return out


def without_years(x, co, year, steps=200):
    """Deviations from the mean of the economy and of the year, by turns."""
    for _ in range(steps):
        x = rr.bf.within(rr.bf.within(x, co), year)
    return x


def kept(now, pooled, firm):
    """Firm relations that are clear within economies in both members with the sign of the pooled reading, and those that are not."""
    sign, lost, n = fu.clear(pooled), [], 0
    for k, p in enumerate(fu.P):
        for v, hs in firm[p].items():
            for h in hs:
                j = fu.NAMES.index(v)
                n += 1
                if now[k, j, h - 1] == 0 or now[k, j, h - 1] != sign[k, j, h - 1]:
                    lost.append(f"{p}, {v}, {h}")
    return {"firm": n, "kept": n - len(lost), "lost": lost}


def inside(d, p):
    """Every quarter without season: the whole forecast on level and recent rise within economies and beside the distance to the past mean, and each relation within economies."""
    every = wd.load("D", ("third", "others"), qu.YEARS)
    idx, z, t = fu.reading(p, every, "quarters", d)
    co, year, level, change = d["country"][idx], d["end"][idx] // 4, z[0][:, 0], z[1][:, 0]
    unit = {"level": np.nanstd(level), "last year": np.nanstd(change), "distance": np.nanstd(level)}
    out = {"cases": len(idx), "whole forecast": {m: rr.inner(level, change, q["forecast"], co, year) for m, q in t.items()},
           "whole forecast, distance beside": {m: rr.joint(level, change, q["forecast"], co, year, {"distance": level - past_mean(d, idx)}, unit) for m, q in t.items()}}

    split = lambda q: {"levels of all inputs": q["owen"][:, :, 0].sum(1), "base": q["forecast"] - q["owen"].sum((1, 2))}  # noqa: E731
    out["where the level goes"] = {m: {n: rr.inner(level, change, v, co, year)["level"] for n, v in split(q).items()} for m, q in t.items()}

    ok = ~np.isnan(level) & ~np.isnan(change)
    free = lambda v: without_years(v[ok].astype(float), co[ok], year[ok])  # noqa: E731
    size = free(level).std() / level[ok].std()
    out["with year effects too"] = {m: {n: (lambda g: {k: (np.array(g[k]) / size).tolist() for k in ("value", "both")})(rr.joint(free(level), free(change), free(v), co[ok], year[ok])["level"]) for n, v in (split(q) | {"whole": q["forecast"]}).items()} for m, q in t.items()}

    def own(k, j, q):
        ok = ~np.isnan(z[k][:, j])
        return rr.slopes(rr.bf.within(z[k][ok, j], co[ok]), rr.bf.within(q["owen"][ok, j, k], co[ok]), co[ok], year[ok])
    res = {"relations": {n: {v: {m: own(k, j, q) for m, q in t.items()} for j, v in enumerate(fu.NAMES)} for k, n in enumerate(fu.P)}}
    pooled = json.loads((HERE / "full.json").read_text())
    out["relations"], out["firm relations kept"] = res["relations"], kept(fu.clear(res), pooled["relations"]["this forecaster"]["stored"], pooled["firm relations"]["names"])
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        from joblib import Parallel, delayed

        Parallel(int(os.environ.get("JOBS", 8)))(delayed(run)(y, k) for y in qu.YEARS for k in range(3))
    else:
        d, p = ip.data("D"), wd.load("D")
        (HERE / "relevance.json").write_text(json.dumps({"third method": third_method(d, p), "inside economies": inside(d, p), "weight of what the reports state": weighted(wd.marks(p)[0][:, :fu.SIX, fu.LAST, 3], d, p["idx"]), "inputs not read": fu.NOT_READ}, indent=1) + "\n")
