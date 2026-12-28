"""The coupled explanation on quarterly changes, against exact nested Shapley values and rivals of the same totals and cost.  Rule in the task log (L59).

quarters.py run|known|budget [YEAR ...]     PYTHONPATH=../../../src; one file for each year, two to five minutes each

Each input is its last value and its seven quarterly changes: eight atoms.  The last year is the last four changes and the older piece the three
before them.  A missing quarter takes the next observed value, and its absence goes with the change that follows it."""
import math
import sys
import warnings

import common as cm
import fast_nets as fn
import fast_trees as ft
import methods as me
import numpy as np
import shapley as sh

STORE, YEARS, K, OWNER, A = cm.CACHE / "multi-output-quarters", range(2008, 2026), sh.K, sh.OWNER, cm.L
PIECES = {"level": [0], "last year": [4, 5, 6, 7], "older": [1, 2, 3]}
OUTER = np.array([[o >> i & 1 for i in range(K - 1)] for o in range(2 ** (K - 1))], bool)
TREE_STEPS, NET_STEPS, SAMPLE, REPEATS, BUDGET = (4, 16), (6, 24), 3, 4, (1, 2, 4, 6, 12, 24)
w = lambda k, n: math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)


def atoms(x):
    """Last value [n, series], seven quarterly changes [n, 7, series] and presence of the eight quarters."""
    seen = ~np.isnan(x)
    last = np.full((len(x), x.shape[2]), np.nan)
    for t in range(x.shape[1]):
        last = np.where(seen[:, t], x[:, t], last)
    full, after = np.empty_like(x), last
    for t in reversed(range(x.shape[1])):
        after = full[:, t] = np.where(seen[:, t], x[:, t], after)
    return last, np.nan_to_num(np.diff(full, axis=1)), seen


def build(a, b, on):
    """Windows whose atoms [n, 8, series] come from `a` where `on`, else from `b`."""
    last = np.where(on[:, 0], a[0], b[0])
    move, seen = np.where(on[:, 1:], a[1], b[1]), np.where(np.concatenate([on[:, 1:], on[:, :1]], 1), a[2], b[2])
    back = np.concatenate([np.cumsum(move[:, ::-1], 1)[:, ::-1], np.zeros_like(move[:, :1])], 1)
    return np.where(seen, last[:, None] - back, np.nan)


def table(f, d, idx, back, j, groups):
    """Forecasts [cases, past origins, sets of the other inputs, sets of `groups` of atoms of input `j`, horizons]."""
    inner = np.array([[s >> g & 1 for g in range(len(groups))] for s in range(2 ** len(groups))], bool)
    of = np.empty(A, int)
    for g, q in enumerate(groups):
        of[q] = g
    n, r, o, s = len(idx), len(back), len(OUTER), len(inner)
    on = np.empty((o, s, A, len(OWNER)), bool)
    for c, k in enumerate(OWNER):
        on[..., c] = inner[:, of][None] if k == j else OUTER[:, None, None, k - (k > j)]
    on = on.reshape(o * s, A, -1)
    at, src, on = np.repeat(idx, r * o * s), np.tile(np.repeat(back, o * s), n), np.tile(on, (n * r, 1, 1))
    x = build([q[at] for q in d["atoms"]], [q[src] for q in d["atoms"]], on)
    return f({k: d[k][at] for k in ("brk", "country", "region", "end")} | {"x": x, "names": d["names"], "regions": d["regions"]}).reshape(n, r, o, s, cm.H)


def inside(v, p):
    """Shapley values [cases, players, horizons] from the values [cases, 2^p sets, horizons]."""
    out, size = np.zeros((len(v), p, v.shape[2])), np.array([bin(s).count("1") for s in range(2**p)])
    for g in range(p):
        s = np.flatnonzero(~np.arange(2**p) >> g & 1)
        out[:, g] = np.tensordot(v[:, s | 1 << g] - v[:, s], np.array([w(k, p) for k in size[s]]), (1, 0))
    return out


def owen(f, d, idx, back, groups):
    """Nested Shapley values [cases, inputs, groups of atoms, horizons]."""
    o = np.array([w(k, K) for k in OUTER.sum(1)])
    return np.stack([inside(np.tensordot(table(f, d, idx, back, j, groups).mean(1), o, (1, 0)), len(groups)) for j in range(K)], 1)


def sampled(v, n, rng):
    """Nested Shapley values of one case [inputs, atoms, horizons] from `n` random orders, each with one past origin; `v` holds the tables of the inputs."""
    out = np.zeros((K, A, cm.H))
    for r in range(n):
        order, b = rng.permutation(K), rng.integers(v[0].shape[0])
        for j in range(K):
            before = set(order[: np.flatnonzero(order == j)[0]])
            o, s = sum(1 << (k - (k > j)) for k in before), 0
            for g in rng.permutation(A):
                out[j, g] += v[j][b, o, s | 1 << g] - v[j][b, o, s]
                s |= 1 << g
    return out / n


# attributions by atom
def net_atoms(net, x, b, steps):
    """Path (for each number of steps) and relevance parts [cases, horizons, atoms, series]."""
    import torch

    n, r = len(x[0]), len(b[0])
    far = [torch.cat([a[i:i + 1].expand(r, *a.shape[1:]) for i in range(n)]) for a in x]
    near = [q.repeat(n, *[1] * (q.dim() - 1)) for q in b[:3]]

    def value(z, m, level):
        """How much of each cell belongs to each change: minus the change, for the quarters before it that are seen."""
        full, after = [], torch.zeros_like(z[:, 0])
        for t in reversed(range(A)):
            after = torch.where(m[:, t] > 0, z[:, t], after)
            full.insert(0, after)
        move = torch.stack(full, 1).diff(dim=1)
        before = torch.tril(torch.ones(A - 1, A - 1, device=z.device)).T[None, :, :, None]  # quarter t, change s >= t
        return -before * m[:, :-1, None] * move[:, None], m, level

    def parts(g, v):
        moves = torch.einsum("nhtc,ntsc->nhsc", g[0][:, :, :-1], v[0]) + g[1][:, :, :-1] * v[1][:, None, :-1]
        return torch.cat([(g[2] * v[2][:, None] + g[1][:, :, -1] * v[1][:, None, -1])[:, :, None], moves], 2)

    a, c, path = value(*far[:3]), value(*near), {}
    step = [p - q for p, q in zip(a, c)]
    for k in steps:
        path[k] = sum(parts(me.relevance(lambda *q: net(*q)[:, 0], [q + float(t) * (p - q) for p, q in zip(far, near)] + far[3:])[1], step) for t in (np.arange(k) + .5) / k) / k
    rel = lambda y, v: parts(me.relevance(lambda *q: me.frozen(net, *q), y)[1], v)
    lrp = rel(x, value(*x[:3])) - rel(near + far[3:], c).reshape(n, r, cm.H, A, -1).mean(1)
    return {k: v.reshape(n, r, *v.shape[1:]).mean(1).cpu().numpy() for k, v in path.items()}, lrp.cpu().numpy()


def tree_atoms(model, d, idx, back, steps):
    """Path parts [cases, inputs, atoms, horizons] of the trees, one atom at a time over a grid."""
    m, _, feat, s = model
    quick, c, L1 = [ft.fast(q) for q in m], len(OWNER), A - 1
    f = lambda x: np.column_stack([q(x) for q in quick])  # noqa: E731

    def coordinates(a):
        z = a[:, :L1 * c].reshape(-1, L1, c)
        _, move, seen = atoms(np.concatenate([z, np.zeros_like(z[:, :1])], 1))
        return np.concatenate([a[:, None, L1 * c:A * c], move], 1), seen[:, :-1]

    (u, su), (v, sv), ctx, out = coordinates(feat(idx)), coordinates(feat(back)), feat(idx)[:, A * c:], np.zeros((len(idx), K, A, cm.H))
    group = [(np.arange(A)[:, None] == g) & (OWNER == j)[None] for j in range(K) for g in range(A)]

    def features(at, seen, i):
        z = np.where(seen, -np.cumsum(at[:, :0:-1], 1)[:, ::-1], np.nan)
        return np.column_stack([z.reshape(len(at), -1), at[:, 0], np.repeat(ctx[i:i + 1], len(at), 0)])

    for i in range(len(idx)):
        grid = [(v + t * (u[i] - v), np.where(t < .5, sv, su[i])) for t in np.linspace(0, 1, steps + 1)]
        rows = [features(*g, i) for g in grid]
        for lo, hi in zip(grid, grid[1:]):
            for g in group:
                for p, q in ((lo, hi), (hi, lo)):
                    rows.append(features(np.where(g, q[0], p[0]), np.where(g[1:], q[1], p[1]), i))
        p = f(np.concatenate(rows)).reshape(-1, len(back), cm.H).mean(1)
        base, moved = p[:steps + 1], p[steps + 1:].reshape(steps, len(group), 2, cm.H)
        out[i] = .5 * ((moved[:, :, 0] - base[:-1, None]) + (base[1:, None] - moved[:, :, 1])).sum(0).reshape(K, A, cm.H)
    return out * s[d["country"][idx]][:, None, None, None]


def by_input(c):
    """[cases, horizons, atoms, series] to [cases, inputs, atoms, horizons]."""
    return np.moveaxis(np.stack([c[..., OWNER == j].sum(-1) for j in range(K)], 1), 2, 3)


def tree_forecaster(d, year, y=None):
    """The trees of `forecasters`."""
    model = me.tree_models(d, (cm.fold(d, year)["train"][0], y) if y is not None else cm.fold(d, year)["train"])
    m, _, feat, s = model
    quick = [ft.fast(q) for q in m]
    return "trees", lambda z: np.column_stack([q(a) for a in [feat(np.arange(len(z["end"])), z)] for q in quick]) * s[z["country"]][:, None], lambda i, b, steps: ({k: tree_atoms(model, d, i, b, k) for k in steps}, None)


def forecasters(d, year, y=None, seeds=None, device="cpu", only=None):
    """Functions of the windows, and the attributions of each model.  The networks are always fitted on the CPU, so they are the same everywhere;
    `device` only says where they are evaluated.  `only`: "trees" or "timexer", to fit no more than that."""
    import nets
    import torch

    if only != "timexer":
        yield tree_forecaster(d, year, y)
    if only == "trees":
        return
    for net, stats, s in me.nets_of(d, "x", year, y, seeds):
        net.to(device)
        put = lambda z, i, stats=stats: [a.to(device) for a in nets.tensors(z, i, stats, True)[0]]  # noqa: E731

        def f(z, net=net, s=s, put=put):
            with torch.no_grad():
                x = put(z, np.arange(len(z["end"])))
                return np.concatenate([net(*[a[i:i + 8192] for a in x])[:, 0].cpu().numpy() for i in range(0, len(x[0]), 8192)]) * s[z["country"]][:, None]

        def parts(i, b, steps, net=net, s=s, put=put):
            path, lrp = net_atoms(net, put(d, i), put(d, b), steps)
            c = s[d["country"][i]][:, None, None, None]
            return {k: by_input(v) * c for k, v in path.items()}, by_input(lrp) * c
        f.quick = fn.quick(net, stats, s, device)
        yield "timexer", f, parts


def passes(name, steps, r):
    """Forward passes; a backward pass counts two and each horizon needs one."""
    each = 1 + 2 * cm.H
    return (steps + 1 + 2 * steps * K * A) * r if name == "trees" else (steps * r + 1 + r) * each


def run(year):
    warnings.filterwarnings("ignore")
    file = STORE / f"{year}.npz"
    if file.exists():
        return
    d = cm.load()
    d["atoms"] = atoms(d["x"])
    idx, back, out, tables = sh.cases(d, year), sh.background(d, year), {}, {}
    pick = np.sort(np.random.default_rng(year).choice(len(idx), SAMPLE, replace=False))
    for name, f, parts in forecasters(d, year):
        n = 1 if name == "trees" else 3
        path, lrp = parts(idx, back, TREE_STEPS if name == "trees" else NET_STEPS)
        got = {f"{name}_owen": owen(f, d, idx, back, list(PIECES.values()))} | {f"{name}_path{k}": v for k, v in path.items()} | ({f"{name}_lrp": lrp} if lrp is not None else {})
        for k, v in got.items():
            out[k] = out.get(k, 0) + v / n
        for i in pick:
            for j in range(K):
                tables[name, i, j] = tables.get((name, i, j), 0) + table(f, d, idx[[i]], back, j, [[a] for a in range(A)])[0].astype(np.float32) / n
    o = np.array([w(k, K) for k in OUTER.sum(1)])
    for name, all_steps in (("trees", TREE_STEPS), ("timexer", NET_STEPS)):
        out[f"{name}_atoms"] = np.stack([[inside(np.tensordot(tables[name, i, j].mean(0), o, (0, 0))[None].astype(float), A)[0] for j in range(K)] for i in pick])
        for k in all_steps:
            n = -(-passes(name, k, len(back)) // (K * A + 1))
            out[f"{name}_sampled{k}"] = np.stack([[sampled([tables[name, i, j] for j in range(K)], n, np.random.default_rng((year, int(i), r))) for r in range(REPEATS)] for i in pick])
    np.savez(file, idx=idx, pick=pick, **out)
    print(file.name, flush=True)


def budget(year):
    """Small budgets in TimeXer (L60): path at several steps with exact totals, against nested sampling with the same passes."""
    warnings.filterwarnings("ignore")
    file = STORE / f"budget-{year}.npz"
    if file.exists():
        return
    d = cm.load()
    d["atoms"] = atoms(d["x"])
    idx, back, out, tables = sh.cases(d, year), sh.background(d, year), {}, {}
    pick = np.sort(np.random.default_rng(year).choice(len(idx), SAMPLE, replace=False))
    for name, f, parts in forecasters(d, year):
        if name == "timexer":
            for k, v in parts(idx[pick], back, BUDGET)[0].items():
                out[f"path{k}"] = out.get(f"path{k}", 0) + v / 3
            for i in pick:
                for j in range(K):
                    tables[i, j] = tables.get((i, j), 0) + table(f, d, idx[[i]], back, j, [[a] for a in range(A)])[0].astype(np.float32) / 3
    totals = (2**K - 1) * len(back)
    for k in BUDGET:
        cost = k * len(back) * (1 + 2 * cm.H)
        for n, c in (("whole", cost + totals), ("added", cost)):
            out[f"{n}{k}"] = np.stack([[sampled([tables[i, j] for j in range(K)], -(-c // (K * A + 1)), np.random.default_rng((year, int(i), r))) for r in range(REPEATS)] for i in pick])
    np.savez(file, idx=idx[pick], **out)


# a target whose parts are known
def truth(z):
    """Level, last-year and older terms of four inputs, two of them multiplied."""
    c = lambda n: cm.CHANNELS.index(n)
    last, move, _ = atoms(z["x"])
    last = np.nan_to_num(last)
    year, old = move[:, 3:].sum(1), move[:, :3].sum(1)
    high = np.tanh((last[:, c("une15")] - 8) / 4)
    return -.8 * high + np.tanh(year[:, c("une15")] / 1.5) * (1 + .6 * high) + .6 * np.tanh(old[:, c("une1524")] / 4) + .6 * np.tanh(year[:, c("une_bas")] / 2) - .6 * np.tanh(year[:, c("emp15")] / 1.5) * (1 + .6 * high)


def known(year):
    warnings.filterwarnings("ignore")
    file = STORE / f"known-{year}.npz"
    if file.exists():
        return
    d = cm.load()
    d["atoms"] = atoms(d["x"])
    f, tr = truth(d), cm.fold(d, year)["train"][0]
    y = f[:, None] + f[tr].std() * np.random.default_rng(200).normal(size=(len(f), cm.H))
    idx, back, pieces = sh.cases(d, year), sh.background(d, year), list(PIECES.values())
    out = {"real": owen(lambda z: np.repeat(truth(z)[:, None], cm.H, 1), d, idx, back, pieces)}
    for name, g, parts in forecasters(d, year, y, (0,)):
        path, lrp = parts(idx, back, (TREE_STEPS if name == "trees" else NET_STEPS)[1:])
        out |= {f"{name}_owen": owen(g, d, idx, back, pieces), f"{name}_path": next(iter(path.values()))} | ({f"{name}_lrp": lrp} if lrp is not None else {})
    np.savez(file, idx=idx, **out)
    print(file.name, flush=True)


if __name__ == "__main__":
    from joblib import Parallel, delayed

    STORE.mkdir(exist_ok=True)
    years = [int(q) for q in sys.argv[2:]]
    Parallel({"run": 12, "known": 7, "budget": 12}[sys.argv[1]])(delayed({"run": run, "known": known, "budget": budget}[sys.argv[1]])(y) for y in years or (me.YEARS if sys.argv[1] == "known" else YEARS))
