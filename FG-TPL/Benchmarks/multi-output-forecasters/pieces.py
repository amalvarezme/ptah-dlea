"""Shapley values between inputs, integrated gradients and layer-wise relevance inside them.  Rule in the task log (L52).

pieces.py run [YEAR ...]     exact nested Shapley (Owen) values of the level, last-year changes and older changes of the six inputs, for trees and
                             TimeXer, with the path and relevance parts of the same pieces and of every quarter"""
import math
import sys
import warnings

import common as cm
import methods as me
import numpy as np
import shapley as sh

STORE, YEARS, PIECES, K, OWNER = cm.CACHE / "multi-output-pieces", range(2008, 2026), me.INSIDE, sh.K, sh.OWNER
OUTER = [(a, b, c, e, f) for a in (0, 1) for b in (0, 1) for c in (0, 1) for e in (0, 1) for f in (0, 1)]
w = lambda k, n: math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)


def split(x):
    """Last observed value of each series and the changes to it."""
    last = np.full((len(x), x.shape[2]), np.nan)
    for t in range(x.shape[1]):
        last = np.where(np.isnan(x[:, t]), last, x[:, t])
    return last, x - last[:, None]


def mixed(d, idx, back, j):
    """Windows with the sets of the other five inputs and of the three pieces of input `j` taken from the case, the rest from the past origins."""
    on = np.array([[*o[:j], None, *o[j:], *i] for o in OUTER for i in me.SETS], object)
    at, src, s = np.repeat(idx, len(back) * len(on)), np.tile(np.repeat(back, len(on)), len(idx)), np.tile(on, (len(idx) * len(back), 1))
    (la, da), (lb, db) = split(d["x"][at]), split(d["x"][src])
    piece = np.stack([np.stack([s[:, K + p] if OWNER[c] == j else s[:, OWNER[c]] for c in range(len(OWNER))], 1).astype(bool) for p in range(3)], 1)
    x = np.where(piece[:, 0], la, lb)[:, None] + np.concatenate([np.where(piece[:, 2:3], da[:, :3], db[:, :3]), np.where(piece[:, 1:2], da[:, 3:], db[:, 3:])], 1)
    return {k: d[k][at] for k in ("brk", "country", "region", "end")} | {"x": x, "names": d["names"], "regions": d["regions"]}


def owen(f, d, idx, back):
    """Nested Shapley values [cases, inputs, pieces, horizons] of the forecaster `f`."""
    phi = np.zeros((len(idx), K, 3, cm.H))
    for j in range(K):
        v = f(mixed(d, idx, back, j)).reshape(len(idx), len(back), len(OUTER), len(me.SETS), cm.H).mean(1)
        v = np.tensordot(v, np.array([w(sum(o), K) for o in OUTER]), (1, 0))  # [cases, inner sets, horizons]
        for k, s in enumerate(me.SETS):
            for p in (p for p in range(3) if not s[p]):
                phi[:, j, p] += w(sum(s), 3) * (v[:, me.SETS.index(tuple(1 if i == p else q for i, q in enumerate(s)))] - v[:, k])
    return phi


def by_piece(c):
    """Cells [cases, horizons, eight quarters + level, series] added into [cases, inputs, pieces, horizons], and by quarter."""
    g = np.stack([c[..., OWNER == j].sum(-1) for j in range(K)], 1)
    return np.stack([g[..., 8], g[..., 3:8].sum(-1), g[..., :3].sum(-1)], 2), np.moveaxis(g, 2, 3)


def tree_groups():
    c = len(cm.CHANNELS)
    lag = np.arange((cm.L - 1) * c).reshape(cm.L - 1, c)
    return [q for j in range(K) for q in ((cm.L - 1) * c + np.flatnonzero(OWNER == j), lag[3:, OWNER == j].ravel(), lag[:3, OWNER == j].ravel())]


def run(year):
    import nets
    import torch

    warnings.filterwarnings("ignore")
    file = STORE / f"{year}.npz"
    if file.exists():
        return
    d = cm.load()
    idx, back, out = sh.cases(d, year), sh.background(d, year), {}
    model = me.tree_models(d, cm.fold(d, year)["train"])
    m, _, feat, s = model
    out["trees_owen"] = owen(lambda z: np.column_stack([q.predict(a) for a in [feat(np.arange(len(z["end"])), z)] for q in m]) * s[z["country"]][:, None], d, idx, back)
    out["trees_path"] = me.tree_path(model, d, idx, back, tree_groups()).reshape(len(idx), K, 3, cm.H)
    for net, stats, s in me.nets_of(d, "x", year):
        def f(z):
            with torch.no_grad():
                x = nets.tensors(z, np.arange(len(z["end"])), stats, True)[0]
                return np.concatenate([net(*[a[i:i + 8192] for a in x])[:, 0].numpy() for i in range(0, len(x[0]), 8192)]) * s[z["country"]][:, None]
        a, b, _ = me.net_parts(net, nets.tensors(d, idx, stats, True)[0], nets.tensors(d, back, stats, True)[0])
        c = s[d["country"][idx]][:, None, None, None]
        got = {"timexer_owen": owen(f, d, idx, back)}
        for n, q in (("path", a), ("lrp", b)):
            got[f"timexer_{n}"], got[f"timexer_{n}_quarters"] = by_piece(q * c)
        for n, q in got.items():
            out[n] = out.get(n, 0) + q / len(nets.SEEDS)
    np.savez(file, idx=idx, **out)
    print(file.name, flush=True)


if __name__ == "__main__":
    from joblib import Parallel, delayed

    STORE.mkdir(exist_ok=True)
    Parallel(12)(delayed(run)(y) for y in [int(q) for q in sys.argv[2:]] or YEARS)
