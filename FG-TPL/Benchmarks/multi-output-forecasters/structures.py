"""What the structure of the two members of PTAH adds to its explanation: precedents from leaves and tokens, and attention scores.
Rule in the task log (L225), fixed before running.

structures.py run    fits both members again before each year and keeps precedents and scores, in the cache
structures.py read   writes structures.json"""
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import common as cm
import gate as g
import inputs as ip
import nets
import numpy as np
import tables
import uncertainty as un
import weights as wt
import wide as wd

STORE, YEARS, K, KINDS = cm.CACHE / "multi-output-structures", g.YEARS, 10, ("trees", "transformer", "both", "plain", "random")
WIDTH = len(wd.layout("D")[1]) - 1  # one attention share for each series of arm D but the total rate


# ---------------------------------------------------------------- trees

def leaves(fit, x):
    """Leaf of each case in each tree [cases, trees] and value of each leaf, read from the fitted model."""
    out, value = np.zeros((len(x), len(fit._predictors)), int), []
    for j, (p,) in enumerate(fit._predictors):
        n, at = p.nodes, np.zeros(len(x), int)
        while (go := ~n["is_leaf"][at].astype(bool)).any():
            v, k = x[go, n["feature_idx"][at[go]]], at[go]
            left = np.where(np.isnan(v), n["missing_go_to_left"][k].astype(bool), v <= n["num_threshold"][k])
            at[go] = np.where(left, n["left"][k], n["right"][k])
        out[:, j] = at
        value.append(n["value"])
    return out, value


def kernel(a, b, value):
    """Share of trees with a common leaf [cases of a, cases of b], each tree weighted by the spread of its leaves over b."""
    w = np.array([v[b[:, j]].std() for j, v in enumerate(value)])
    out = np.zeros((len(a), len(b)), np.float32)
    for j in range(a.shape[1]):
        out += w[j] * (a[:, j][:, None] == b[:, j][None])
    return out / w.sum()


def from_trees(d, part, idx, pool):
    """Nearness of the served cases to the pool [served, pool], and the forecasts."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    tr, y = part
    s = cm.scales(d, tr, y)
    a, stats = tables.features(d, tr, None, True, s)
    b, c, t = tables.features(d, idx, stats, True, s)[0], tables.features(d, pool, stats, True, s)[0], y[tr] / s[d["country"][tr]][:, None]
    near, f = 0, []
    for h in range(cm.H):
        ok = ~np.isnan(t[:, h])
        fit = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=1, random_state=0).fit(a[ok], t[ok, h])
        (u, value), (v, _) = leaves(fit, b), leaves(fit, c)
        near = near + kernel(u, v, value) / cm.H
        f.append(fit.predict(b))
    return near, np.column_stack(f) * s[d["country"][idx]][:, None]


# ---------------------------------------------------------------- transformer

def opened(net, x):
    """Forward pass of the transformer that also returns the tokens, the attention to each series and half year, and those weights times the size of what they carry."""
    import torch

    z, m, level, brk, *_ = x
    n, W = len(z), nets.W
    series = torch.cat([torch.cat([z, m], 1).transpose(1, 2), level[..., None]], 2)
    p = torch.cat([z[..., 0].reshape(n, -1, 2), m[..., 0].reshape(n, -1, 2)], 2)
    t = torch.cat([net.patch(p), net.glob(series[:, 0])[:, None]], 1) + net.pos
    e, cross, past, carried = net.exo(series[:, 1:]) + net.name, [], [], []
    for enc, att, norm in zip(net.enc, net.cross, net.norm):
        q = enc.norm1(t)
        past.append(enc.self_attn(q, q, q, need_weights=True)[1][:, -1, :-1])
        t = enc(t)
        got, w = att(norm(t[:, -1:]), e, e, need_weights=True, average_attn_weights=False)
        v = (e @ att.in_proj_weight[2 * W:].T + att.in_proj_bias[2 * W:]).reshape(n, -1, 4, W // 4).transpose(1, 2)  # [cases, heads, series, size]
        out = torch.einsum("nhs,nhsk,hkw->nsw", w[:, :, 0], v, att.out_proj.weight.T.reshape(4, W // 4, W))
        cross.append(w.mean(1)[:, 0])
        carried.append(out.norm(dim=2))
        t = torch.cat([t[:, :-1], t[:, -1:] + got], 1)
    return t.reshape(n, -1), torch.stack(cross).mean(0), torch.stack(past).mean(0), torch.stack(carried).mean(0)


def without(x, k):
    """The same cases with one series hidden, as in training."""
    keep = np.ones(x[0].shape[2], np.float32)
    keep[k] = 0
    import torch

    keep = torch.tensor(keep)
    return [x[0] * keep, x[1] * keep, x[2] * keep, *x[3:]]


def from_net(year, seed, d, p, idx, pool):
    import torch

    chosen = nets.train(d, "timexer", "x", seed, p["inner"], p["valid"], nets.EPOCHS)[1]
    net, _, stats, s = nets.train(d, "timexer", "x", seed, p["train"], None, chosen)
    net.eval()
    with torch.no_grad():
        x, z = nets.tensors(d, idx, stats, True)[0], nets.tensors(d, pool, stats, True)[0]
        (a, cross, past, carried), b = opened(net, x), opened(net, z)[0]
        assert torch.allclose(a, net.core(*x[:4]), atol=1e-4)
        f = net(*x)[:, 0]
        change = torch.stack([(net(*without(x, k))[:, 0] - f).abs().mean(1) for k in range(1, x[0].shape[2])], 1)
        m = b.mean(0)
        a, b = (torch.nn.functional.normalize(v - m, dim=1) for v in (a, b))
    return {"near": (a @ b.T).numpy(), "f": f.numpy() * s[d["country"][idx]][:, None], "cross": cross.numpy(), "past": past.numpy(), "carried": carried.numpy(), "change": change.numpy()}


# ---------------------------------------------------------------- precedents

def first(near, label, k=K):
    """The k nearest of the pool for each case, at most one for each label (economy and year)."""
    out = np.zeros((len(near), k), int)
    for i, o in enumerate(np.argsort(-near, 1, kind="stable")):
        out[i] = o[np.sort(np.unique(label[o], return_index=True)[1])[:k]]
    return out


def job(year, seed):
    import torch

    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    d = ip.data("D")
    p, idx = cm.fold(d, year), un.served(d, year)
    pool = p["train"][0][np.isfinite(p["train"][1][p["train"][0]]).all(1)]
    if seed is not None:
        return year, seed, idx, pool, from_net(year, seed, d, p, idx, pool)
    s = cm.scales(d, *p["train"])
    a, stats = tables.features(d, pool, None, True, s)
    b = tables.features(d, idx, stats, True, s)[0]
    m, sd = np.nanmean(a, 0), np.nanstd(a, 0) + 1e-6
    a, b = (np.nan_to_num((v - m) / sd) for v in (a, b))
    near, f = from_trees(d, p["train"], idx, pool)
    return year, seed, idx, pool, {"near": near, "f": f, "plain": -((b ** 2).sum(1)[:, None] + (a ** 2).sum(1)[None] - 2 * b @ a.T), "s": s}


def run():
    from joblib import Parallel, delayed

    STORE.mkdir(exist_ok=True)
    d, n = ip.data("D"), len(ip.data("D")["y"])
    got = {(y, s): r for y, s, *r in Parallel(18)(delayed(job)(y, s) for y in YEARS[::-1] for s in (*nets.SEEDS, None))}
    out = {k: np.full((n, K), -1) for k in ("trees", "transformer", "plain", "random")} | {"s": np.full(n, np.nan), "f trees": np.full((n, cm.H), np.nan), "f transformer": np.full((n, cm.H), np.nan)}
    out |= {k: np.full((3, n, w), np.nan) for k, w in (("cross", WIDTH), ("carried", WIDTH), ("change", WIDTH), ("past", cm.L // 2))}
    for y in YEARS:
        idx, pool, t = got[y, None]
        label = d["country"][pool] * 10000 + d["end"][pool] // 4
        nn = [got[y, s][2] for s in nets.SEEDS]
        near = {"trees": t["near"], "transformer": np.mean([v["near"] for v in nn], 0), "plain": t["plain"], "random": np.random.default_rng(y).random(t["near"].shape)}
        for k, v in near.items():
            out[k][idx] = pool[first(v, label)]
        out["s"][idx], out["f trees"][idx], out["f transformer"][idx] = t["s"][d["country"][idx]], t["f"], np.mean([v["f"] for v in nn], 0)
        for j, v in enumerate(nn):
            for k in ("cross", "carried", "change", "past"):
                out[k][j, idx] = v[k]
        out[f"scale {y}"] = t["s"]
    np.savez(STORE / "structures.npz", **out)


# ---------------------------------------------------------------- reading

def seasonless(v, by):
    """Without the mean of each column over the cases of one fitted model."""
    v = v.copy()
    for k in np.unique(by):
        v[by == k] -= v[by == k].mean(0)
    return v


def ranked(a, b):
    """Rank correlation of two matrices along each row."""
    from scipy.stats import rankdata

    a, b = (rankdata(v, axis=1) for v in (a, b))
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))


def read():
    from scipy.stats import rankdata

    d, z, p = ip.data("D"), np.load(STORE / "structures.npz"), g.panel()
    at, rows = g.cells(p, un.sister()), np.flatnonzero(p["keep"])
    co, due = p["country"], p["end"][:, None] + np.arange(1, cm.H + 1)
    year = (p["end"] + 1) // 4
    scale = {y: z[f"scale {y}"] for y in YEARS}
    ptah = p["f"][:, :2].mean(1)
    mid = lambda v, i, q: g.boot(lambda w: (w @ v) / w.sum(), i, q)  # noqa: E731
    served = np.isin(year, YEARS)
    out = {"largest distance to the stored forecasts": {k: float(np.nanmax(np.abs(z[f"f {k}"][rows] - p["f"][:, j])[served])) for j, k in enumerate(("trees", "transformer"))}}
    # outcomes of the precedents, in usual changes of their economy at the cut of the case: [cases, K, H]
    seen = {k: np.full((len(rows), K, cm.H), np.nan) for k in KINDS if k != "both"}
    for y in YEARS:
        on = np.flatnonzero(year == y)
        for k in seen:
            j = z[k][rows[on]]
            seen[k][on] = d["y"][j] / scale[y][d["country"][j]][..., None]
            assert (d["end"][j] + cm.H < 4 * y).all()
    y1 = p["y"] / p["s"][:, None]
    lists = {k: z[k][rows] for k in seen}
    shared = np.array([[t in set(b) for t in a] for a, b in zip(lists["trees"], lists["transformer"])])
    seen["both"] = np.concatenate([seen["trees"], seen["transformer"]], 1)
    q = un.panel()
    order = {k: i for i, k in enumerate(q["key"])}
    width = np.array([(q["high"] - q["low"])[order[k]] for k in p["key"]]) / p["s"][:, None]
    for name in ("choice", "choice without 2020 and 2021", "held out"):
        i, h = np.nonzero(at[name])
        c, t = co[i], due[i, h]
        far = {k: np.abs(v.mean(1) - y1)[i, h] for k, v in seen.items()}
        o = out[name] = {"cells": len(i), "P1": {"distance": {k: float(v.mean()) for k, v in far.items()}, "PTAH itself": float((np.abs(ptah - p["y"]) / p["s"][:, None])[i, h].mean()),
                                                 "less that of the plain distance": {k: mid(v - far["plain"], c, t) for k, v in far.items() if k != "plain"}}}
        gap = {k: np.abs(seen[k] - y1[:, None]) for k in ("trees", "transformer")}
        on = shared
        other = np.array([[t in set(b) for t in a] for a, b in zip(lists["transformer"], lists["trees"])])
        inside = np.full(y1.shape, np.nan)
        for r in range(len(rows)):
            if 0 < on[r].sum() < K:
                inside[r] = gap["trees"][r][on[r]].mean(0) - np.concatenate([gap["trees"][r][~on[r]], gap["transformer"][r][~other[r]]]).mean(0)
        v = inside[i, h]
        ok = np.isfinite(v)
        o["P2"] = {"shared of ten": float(shared[np.unique(i)].sum(1).mean()), "shared with the plain distance, trees": float(np.mean([len(set(a) & set(b)) for a, b in zip(lists["trees"][np.unique(i)], lists["plain"][np.unique(i)])])),
                   "shared at random": float(np.mean([len(set(a) & set(b)) for a, b in zip(lists["trees"][np.unique(i)], lists["random"][np.unique(i)])])), "own economy": {k: float((d["country"][lists[k][np.unique(i)]] == co[np.unique(i)][:, None]).mean()) for k in lists},
                   "confirmed less the others": mid(v[ok], c[ok], t[ok]), "cells": int(ok.sum())}
        err = (np.abs(ptah - p["y"]) / p["s"][:, None])[i, h]
        rank = lambda v: rankdata(v) / len(v)  # noqa: E731
        spread = {k: (np.quantile(seen[k], .9, 1) - np.quantile(seen[k], .1, 1))[i, h] for k in ("both", "trees", "transformer", "plain")} | {"interval of PTAH": width[i, h]}
        o["P3"] = {k: g.boot(g.corr(rank(v), rank(err)), c, t) for k, v in spread.items()}
        r = np.unique(i)
        score = {}
        for kind in ("cross", "carried", "past", "change"):
            v = [seasonless(z[kind][s][rows][r], year[r]) for s in range(3)]
            raw = [z[kind][s][rows][r] for s in range(3)]
            score[kind] = {"A1 between seeds": float(np.mean([ranked(v[a], v[b]).mean() for a, b in ((0, 1), (0, 2), (1, 2))])), "with the mean of each series": float(np.mean([ranked(raw[a], raw[b]).mean() for a, b in ((0, 1), (0, 2), (1, 2))]))}
            if kind in ("cross", "carried"):
                e = [seasonless(z["change"][s][rows][r], year[r]) for s in range(3)]
                score[kind] |= {"A2 with the effect of hiding": mid(np.mean([ranked(v[s], e[s]) for s in range(3)], 0), co[r], p["end"][r]), "with the mean of each series, effect": float(np.mean([ranked(raw[s], z["change"][s][rows][r]).mean() for s in range(3)]))}
        o["scores"] = score
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
    else:
        out = read()
        (Path(__file__).resolve().parent / "structures.json").write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(json.loads(json.dumps(out), parse_float=lambda v: round(float(v), 3)), indent=1))
