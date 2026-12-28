"""Alternatives to Shapley values: path (integrated gradients), layer-wise relevance, alone and occlusion.  Rule in the task log (L42).

methods.py run              attributions by group for unrestricted trees and TimeXer, additive trees, and TimeXer on the total rate
methods.py known            the same methods on a target whose parts are known
methods.py inside MEMBER    the own-history block in level, last-year changes and older changes, exact Shapley values (tabicl in its own environment)
methods.py score            writes methods.json

Trees have no gradient, so their path attribution moves one group at a time over a grid between the background window and the case.
Relevance follows Ali et al. (2022): attention weights and the scale of the normalisations are held fixed, and the parts are taken against the
mean relevance of the background."""
import json
import sys
import warnings
from pathlib import Path

import common as cm
import exact
import numpy as np
import shapley as sh

STORE, YEARS, K, STEPS = cm.CACHE / "multi-output-methods", [*cm.DEV, *cm.TEST], sh.K, 16
INSIDE = ("level", "last year", "older")


# trees
def tree_models(d, part, allowed=None):
    from sklearn.ensemble import HistGradientBoostingRegressor

    import additive as ad
    import tables

    (tr, y), s = part, cm.scales(d, *part)
    a, stats = tables.features(d, tr, None, True, s)
    own, context = ad.columns(a.shape[1])
    cst = [set(map(int, [*g, *context])) for g in own] if allowed else None
    t = y[tr] / s[d["country"][tr]][:, None]
    m = [HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=1, random_state=0, interaction_cst=cst).fit(a[~np.isnan(t[:, h])], t[~np.isnan(t[:, h]), h]) for h in range(cm.H)]
    return m, own, lambda idx, at=d: tables.features(at, idx, stats, True, s)[0], s


def tree_path(model, d, idx, back, own=None):
    m, groups, feat, s = model
    own = own or groups
    a, b = feat(idx), feat(back)
    ctx = np.setdiff1d(np.arange(a.shape[1]), np.concatenate(own))
    out = np.zeros((len(idx), len(own), cm.H))
    f = lambda x: np.column_stack([q.predict(x) for q in m])
    for i in range(len(idx)):
        at = lambda t: np.where(np.isnan(a[i] + b) | (t in (0, 1)), np.where(t < .5, b, a[i]), b + t * (a[i] - b))  # exact ends: rounding can cross a split
        grid = [at(t) for t in np.linspace(0, 1, STEPS + 1)]
        for g in grid:
            g[:, ctx] = a[i, ctx]
        rows, n = [*grid], len(b)
        for lo, hi in zip(grid, grid[1:]):
            for g in own:
                up, down = lo.copy(), hi.copy()
                up[:, g], down[:, g] = hi[:, g], lo[:, g]
                rows += [up, down]
        p = f(np.concatenate(rows)).reshape(-1, n, cm.H).mean(1)
        base, moved = p[:STEPS + 1], p[STEPS + 1:].reshape(STEPS, len(own), 2, cm.H)
        out[i] = .5 * ((moved[:, :, 0] - base[:-1, None]) + (base[1:, None] - moved[:, :, 1])).sum(0)
    return out * s[d["country"][idx]][:, None, None]


# TimeXer
def frozen(net, z, m, level, brk, season, country, region):
    """The forward pass with attention weights and normalisation scales held fixed; same value as net(...)."""
    import torch
    from torch.nn import functional as F

    def norm(l, x):
        return (x - x.mean(-1, keepdim=True)) / (x.var(-1, unbiased=False, keepdim=True) + l.eps).sqrt().detach() * l.weight + l.bias

    def attend(l, q, k):
        w, b, e = l.in_proj_weight.chunk(3), l.in_proj_bias.chunk(3), l.embed_dim // l.num_heads
        Q, X, V = (F.linear(x, u, v).unflatten(-1, (l.num_heads, e)).transpose(1, 2) for x, u, v in zip((q, k, k), w, b))
        A = torch.softmax(Q @ X.transpose(-1, -2) / e ** .5, -1).detach()
        return l.out_proj((A @ V).transpose(1, 2).flatten(2))

    n, series = len(z), torch.cat([torch.cat([z, m], 1).transpose(1, 2), level[..., None]], 2)
    p = torch.cat([z[..., 0].reshape(n, -1, 2), m[..., 0].reshape(n, -1, 2)], 2)
    t = torch.cat([net.patch(p), net.glob(series[:, 0])[:, None]], 1) + net.pos
    e = net.exo(series[:, 1:]) + net.name if series.shape[1] > 1 else None
    for enc, cross, nm in zip(net.enc, net.cross, net.norm):
        q = norm(enc.norm1, t)
        t = t + attend(enc.self_attn, q, q)
        t = t + enc.linear2(torch.relu(enc.linear1(norm(enc.norm2, t))))
        if e is not None:
            t = torch.cat([t[:, :-1], t[:, -1:] + attend(cross, norm(nm, t[:, -1:]), e)], 1)
    s = F.one_hot(season, 4).float()
    base = net.highway(torch.cat([z[:, :-1, 0], level[:, :1], s], 1)) + net.season(country * 4 + season)
    return net.head(torch.cat([t.reshape(n, -1), net.country(country), net.region(region), s], 1)) + base


def relevance(f, x):
    """Gradient times input summed into cells: [cases, horizons, eight quarters of changes + level, series]."""
    import torch

    v = [a.clone().requires_grad_() for a in x[:3]]
    y = f(*v, *x[3:])
    out = []
    for h in range(cm.H):
        g = torch.autograd.grad(y[:, h].sum(), v, retain_graph=True)
        out.append([q.detach() for q in g])
    return y.detach(), [torch.stack([o[k] for o in out], 1) for k in range(3)], v


def cells(z, m, level):
    import torch

    return torch.cat([z + m, level[..., None, :]], -2)


def net_parts(net, x, b, steps=24):
    """Path and relevance parts of each cell for cases `x` against backgrounds `b` (tuples of tensors)."""
    import torch

    n, r = len(x[0]), len(b[0])
    far = [torch.cat([a[i:i + 1].expand(r, *a.shape[1:]) for i in range(n)]) for a in x]
    near = [q.repeat(n, *[1] * (q.dim() - 1)) for q in b[:3]]
    path, plain = 0, lambda *a: net(*a)[:, 0]
    for t in (np.arange(steps) + .5) / steps:
        g = relevance(plain, [q + float(t) * (a - q) for a, q in zip(far, near)] + far[3:])[1]
        path = path + cells(*[k * (a - q)[:, None] for k, a, q in zip(g, far, near)]) / steps
    path = path.reshape(n, r, *path.shape[1:]).mean(1)
    rel = lambda y: (lambda q: cells(*[g * v[:, None].detach() for g, v in zip(q[1], q[2])]))(relevance(lambda *a: frozen(net, *a), y))
    lrp = rel(x) - rel(near + far[3:]).reshape(n, r, *path.shape[1:]).mean(1)
    with torch.no_grad():
        gap = float((frozen(net, *x) - plain(*x)).abs().max())
    return path.numpy(), lrp.numpy(), gap


def by_group(c):
    return np.stack([c[..., sh.OWNER[:c.shape[-1]] == j].sum((-1, -2)) for j in range(K if c.shape[-1] > 1 else 1)], 1)


def by_age(c):
    return np.stack([c[:, :, 8, 0], c[:, :, 3:8, 0].sum(2), c[:, :, :3, 0].sum(2)], 1)


def kept(d, mode, year, seed):
    """File of a fitted network under NETS, or None; the name carries what its fit depends on: the data, the year, the seed and the hidden share."""
    import os
    from pathlib import Path

    import nets

    if "NETS" not in os.environ:
        return None
    return Path(os.environ["NETS"]) / f"{mode}-{d['x'].shape[2]}-{np.nansum(np.abs(d['x'])):.0f}-{year}-{seed}-{nets.HIDE}.pt"


def nets_of(d, mode, year, y=None, seeds=None):
    """The fitted networks of a year.  A fit is not the same bit for bit on two processors, so with NETS=folder each network is fitted once and read
    afterwards; FITTED=1 forbids fitting, for the machines that only evaluate."""
    import os

    import nets
    import torch

    torch.set_num_threads(1)
    p = cm.fold(d, year)
    swap = lambda q: (q[0], np.where(np.isnan(q[1]), np.nan, y) if y is not None else q[1])
    for seed in seeds or nets.SEEDS:
        file = kept(d, mode, year, seed) if y is None else None
        if file and file.exists():
            yield torch.load(file, weights_only=False)
            continue
        if os.environ.get("FITTED") == "1":
            raise FileNotFoundError(f"no fitted network {file}")
        chosen = nets.train(d, "timexer", mode, seed, swap(p["inner"]), swap(p["valid"]), nets.EPOCHS)[1]
        net, _, stats, s = nets.train(d, "timexer", mode, seed, swap(p["train"]), None, chosen)
        net.eval()
        if file:
            file.parent.mkdir(exist_ok=True)
            torch.save((net, stats, s), file)
        yield net, stats, s


def net_study(d, mode, year, idx, back):
    import nets

    path, lrp, gap = 0, 0, 0
    for net, stats, s in nets_of(d, mode, year):
        a, b, g = net_parts(net, nets.tensors(d, idx, stats, mode == "x")[0], nets.tensors(d, back, stats, mode == "x")[0])
        c = s[d["country"][idx]][:, None, None, None] / len(nets.SEEDS)
        path, lrp, gap = path + a * c, lrp + b * c, max(gap, g)
    return path, lrp, gap


def run(kind, year):
    warnings.filterwarnings("ignore")
    file = STORE / f"{kind}-{year}.npz"
    if file.exists():
        return
    d = cm.load()
    idx, back = sh.cases(d, year), sh.background(d, year) if kind in ("trees", "timexer") else exact.background(d, year)[2]
    if kind in ("trees", "additive"):
        np.savez(file, idx=idx, path=tree_path(tree_models(d, cm.fold(d, year)["train"], kind == "additive"), d, idx, back))
    else:
        path, lrp, gap = net_study(d, "x" if kind == "timexer" else "u", year, idx, back)
        f = by_group if kind == "timexer" else by_age
        np.savez(file, idx=idx, path=f(path), lrp=f(lrp), gap=gap)


# known parts
def known(year):
    import nets
    import tables
    import torch

    import exact_checks as ec

    warnings.filterwarnings("ignore")
    file = STORE / f"known-{year}.npz"
    if file.exists():
        return
    d = cm.load()
    f, part = ec.truth(d["x"], False), cm.fold(d, year)["train"]
    y = f[:, None] + f[part[0]].std() * np.random.default_rng(100).normal(size=(len(f), cm.H))
    idx, back = sh.cases(d, year), sh.background(d, year)
    z = sh.mixtures(d, idx, back)
    n, r = len(idx), len(back)
    real = sh.values(np.repeat(ec.truth(z["x"], False)[:, None], cm.H, 1), n, r)[0]
    out = {"real": real}

    def single(p):
        p = p.reshape(n, -1, cm.H)
        v = {s: (p[:, j * r:(j + 1) * r] if not all(s) else p[:, -1:]).mean(1) for j, s in enumerate(sh.SETS)}
        one = lambda j, on: tuple((i == j) == on for i in range(K))
        return np.stack([v[one(j, True)] - v[(False,) * K] for j in range(K)], 1), np.stack([v[(True,) * K] - v[one(j, False)] for j in range(K)], 1)

    d["y"] = y
    p = tables.fit_predict("trees", True, d, (part[0], y), np.arange(len(z["end"])), None, z)
    out["trees shapley"], (out["trees alone"], out["trees occlusion"]) = sh.values(p, n, r)[0], single(p)
    out["trees path"] = tree_path(tree_models(d, (part[0], y)), d, idx, back)
    for net, stats, s in nets_of(d, "x", year, seeds=(0,)):
        c = s[d["country"][idx]][:, None, None]
        with torch.no_grad():
            x = nets.tensors(z, np.arange(len(z["end"])), stats, True)[0]
            p = np.concatenate([net(*[a[i:i + 8192] for a in x])[:, 0].numpy() for i in range(0, len(x[0]), 8192)]) * np.repeat(c[:, :, 0], len(x[0]) // n, 0)
        out["timexer shapley"], (out["timexer alone"], out["timexer occlusion"]) = sh.values(p, n, r)[0], single(p)
        a, b, _ = net_parts(net, nets.tensors(d, idx, stats, True)[0], nets.tensors(d, back, stats, True)[0])
        out["timexer path"], out["timexer lrp"] = by_group(a) * c, by_group(b) * c
    np.savez(file, idx=idx, sd=f[part[0]].std(), **{k.replace(" ", "__"): v for k, v in out.items()})


# own history of the exact forecaster
SETS = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]


def inside(name, year):
    warnings.filterwarnings("ignore")
    file = STORE / f"inside-{name}-{year}.npz"
    if file.exists():
        return
    d = cm.load()
    idx, back = sh.cases(d, year), exact.background(d, year)[2]
    at, src = np.repeat(idx, len(back) * 8), np.tile(np.repeat(back, 8), len(idx))
    on = np.tile(np.array(SETS, bool), (len(idx) * len(back), 1))
    mine, other = d["x"][at], d["x"][src]
    pick = lambda j, a, b: np.where(on[:, j, None], a, b)
    level = pick(0, mine[:, -1:, 0], other[:, -1:, 0])[:, 0]
    move = lambda x: x[..., 0] - x[:, -1:, 0]
    x = mine.copy()
    x[:, 3:, 0] = level[:, None] + pick(1, move(mine), move(other))[:, 3:]
    x[:, :3, 0] = level[:, None] + pick(2, move(mine), move(other))[:, :3]
    z = {k: d[k][at] for k in ("brk", "country", "region", "end")} | {"x": x, "names": d["names"], "regions": d["regions"]}
    if name == "timexer":
        import nets

        p = np.mean([nets.run("timexer/u", year, seed, z)[3] for seed in nets.SEEDS], 0)
    elif name == "additive":
        import additive as ad

        p = ad.fit(d, cm.fold(d, year)["train"])(z, np.arange(len(at)))
    else:
        import tables

        p = tables.fit_predict("tabicl", False, d, cm.fold(d, year)["train"], np.arange(len(at)), None, z)
    v = p.reshape(len(idx), len(back), 8, cm.H).mean(1)
    w, phi = {0: 1 / 3, 1: 1 / 6, 2: 1 / 3}, np.zeros((len(idx), 3, cm.H))
    for k, s in enumerate(SETS):
        for j in (j for j in range(3) if not s[j]):
            t = SETS.index(tuple(1 if i == j else q for i, q in enumerate(s)))
            phi[:, j] += w[sum(s)] * (v[:, t] - v[:, k])
    np.savez(file, idx=idx, phi=phi, total=v[:, -1] - v[:, 0])
    print(file.name, flush=True)


if __name__ == "__main__":
    from joblib import Parallel, delayed

    STORE.mkdir(exist_ok=True)
    if sys.argv[1] == "run":
        Parallel(22)(delayed(run)(k, y) for k in sys.argv[2:] or ("timexer", "own", "trees", "additive") for y in YEARS)
    elif sys.argv[1] == "known":
        Parallel(10)(delayed(known)(y) for y in YEARS)
    elif sys.argv[1] == "inside":
        Parallel({"tabicl": 6}.get(sys.argv[2], 7))(delayed(inside)(sys.argv[2], y) for y in YEARS)
