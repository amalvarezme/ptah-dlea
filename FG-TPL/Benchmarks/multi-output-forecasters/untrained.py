"""Do profiles of economies say anything that untrained responses to the same series would not?  Fixed in the task log (L38).

PYTHONPATH=../../../src python untrained.py"""
import json
import warnings
from pathlib import Path

import additive as ad
import agreed
import common as cm
import exact
import exact_read
import numpy as np
import tables
from joblib import Parallel, delayed
from profiles import centre, without

RUNS = 200


def one(year):
    """Parts of random linear responses for the cases of a year [cases, runs, five inputs], before scaling."""
    warnings.filterwarnings("ignore")
    d = cm.load()
    (tr, y), idx, back = cm.fold(d, year)["train"], cm.fold(d, year)["test"][0], exact.background(d, year)
    s = cm.scales(d, tr, y)
    a, stats = tables.features(d, tr, None, True, s)
    b = np.nan_to_num(tables.features(d, idx, stats, True, s)[0])
    past = np.stack([np.nan_to_num(tables.features(d, back[q], stats, True, s)[0]).mean(0) for q in range(4)])
    w = np.random.default_rng(0).normal(size=(RUNS, a.shape[1]))  # the same responses in every year
    own, x = ad.columns(a.shape[1])[0], b - past[d["end"][idx] % 4]
    return idx, np.stack([x[:, g] @ w[:, g].T for g in own[1:]], -1)


if __name__ == "__main__":
    d, e, z, res = cm.load(), exact.load(), np.load(agreed.FILE), {}
    at, rand = {i: k for k, i in enumerate(e["idx"])}, np.empty((len(e["idx"]), RUNS, 5))
    for idx, p in Parallel(8)(delayed(one)(y) for y in exact.YEARS):
        rand[[at[i] for i in idx]] = p
    co, year, i = e["country"], e["year"], e["idx"]
    c, g = np.unique(co, return_inverse=True)
    region = np.array([e["group"][co == k][0] for k in c])
    early, late = (np.isin(year, r) for r in (range(2012, 2019), range(2019, 2026)))
    first = [cm.CHANNELS.index(q[0]) for q in list(cm.GROUPS.values())[1:]]
    level = d["x"][i][:, -1][:, first]
    change = level - d["x"][i][:, -5][:, first]
    controls = [np.nan_to_num(np.abs(change / np.nanstd(change, 0))), np.nan_to_num(np.abs((level - np.nanmean(level, 0)) / np.nanstd(level, 0)))]
    size = lambda x, m: np.array([(lambda a: a / a.sum())(x[m & (co == k)].mean(0)) for k in c])
    ctl = [[size(x, m) for x in controls] for m in (early, late)]
    corr = lambda a, b: float(np.corrcoef(centre(a).ravel(), centre(b).ravel())[0, 1])

    def profile(a, m):  # a: sizes [cases, ..., inputs]
        t = np.stack([a[m & (g == k)].mean(0) for k in range(len(c))])
        return t / t.sum(-1, keepdims=True)

    everything = early | late
    for h in range(4):
        sums = {n: np.abs(p[:, 1:, h]) for n, p in (("trees", e["phi"]), ("ridge", z["ridge"]), ("gam", z["gam"]))}
        a = np.abs(rand)
        a = a * (sums["trees"].mean(0) / a.mean(0))
        r1, r2, r0 = (profile(a, m) for m in (early, late, everything))
        t = {n: (profile(s, early), profile(s, late), profile(s, everything)) for n, s in sums.items()}
        r = res[f"h{h + 1}"] = {}
        seen = {"persistence": corr(t["trees"][0], t["trees"][1]), "persistence_with_controls": corr(without(t["trees"][0], *ctl[0]), without(t["trees"][1], *ctl[1]))}
        null = {"persistence": [corr(r1[:, k], r2[:, k]) for k in range(RUNS)], "persistence_with_controls": [corr(without(r1[:, k], *ctl[0]), without(r2[:, k], *ctl[1])) for k in range(RUNS)]}
        pairs = [corr(r0[:, k], r0[:, k + 1]) for k in range(0, RUNS, 2)]
        for x, y in (("trees", "ridge"), ("trees", "gam"), ("ridge", "gam")):
            seen[f"{x} and {y}"], null[f"{x} and {y}"] = corr(t[x][2], t[y][2]), pairs
        for n, v in seen.items():
            r[n] = {"trained": v, "untrained_5_50_95": np.percentile(null[n], [5, 50, 95]).tolist(), "untrained_at_or_above": float(np.mean(np.array(null[n]) >= v))}
        m1, m2, m0 = r1.mean(1), r2.mean(1), r0.mean(1)
        r["left"] = {"persistence": agreed.within(without(t["trees"][0], m1), without(t["trees"][1], m2), region), **{f"{x} and {y}": agreed.within(without(t[x][2], m0), without(t[y][2], m0), region) for x, y in (("trees", "ridge"), ("trees", "gam"), ("ridge", "gam"))}}
        print(f"h{h + 1}", *(f"\n   {n:28}{v['trained']:.2f}  untrained {np.round(v['untrained_5_50_95'], 2).tolist()}  at or above {v['untrained_at_or_above']:.2f}" for n, v in r.items() if n != "left"), "\n   left", {n: (round(v["correlation"], 2), round(v["p_within_region"], 4)) for n, v in r["left"].items()})
    (Path(__file__).resolve().parent / "untrained.json").write_text(json.dumps(res, indent=1) + "\n")
