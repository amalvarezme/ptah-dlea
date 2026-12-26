"""Weights of the trees and the transformer learned for each observation, against the plain mean of PTAH.
Rule in the task log (L217), fixed before running.

weights.py left      forecasts of both members inside each training window, by blocks of years left out
weights.py chained   the three chained models
weights.py read      writes weights.json"""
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
import uncertainty as un

STORE, YEARS, BLOCKS = g.STORE, g.YEARS, 4
LINKS, PENALTIES = ("softmax", "sparsemax", "free"), ("L1", "L2", "L1 and L2")
SHRINK = (.0003, .001, .003, .01, .03, .1, .3)
KEEP = (0., .25, .5, 1.)  # how much of the distance to 1/2 is kept


# ---------------------------------------------------------------- forecasts inside the training window

def without(d, part, years):
    """The training part without the origins of `years` nor those within a year of them, whose targets or windows overlap."""
    idx, y = part
    e = d["end"][idx]
    return idx[(e < 4 * years[0] - cm.H) | (e > 4 * years[-1] + 3 + cm.H)], y


def blocks(d, part):
    """[(origins left out, training without them)]"""
    year = d["end"][part[0]] // 4
    return [(part[0][np.isin(year, b)], without(d, part, b)) for b in np.array_split(np.unique(year), BLOCKS)]


def left_out(d, part, fit):
    out = np.full(d["y"].shape, np.nan)
    for idx, train in blocks(d, part):
        out[idx] = fit(train, idx)
    return out


def trees(d, part, idx):
    import tables

    return tables.fit_predict("trees", True, d, part, idx)


def transformer(d, part, idx, seed, epochs):
    import torch

    net, _, stats, s = nets.train(d, "timexer", "x", seed, part, None, epochs)
    net.eval()
    with torch.no_grad():
        return net(*nets.tensors(d, idx, stats, True)[0])[:, 0].numpy() * s[d["country"][idx]][:, None]


def quiet():
    import torch

    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)


def job_left(year, seed):
    """Left-out forecasts of one member for the model of `year`; those of the trees also for the shorter window that chooses the epochs."""
    quiet()
    d = ip.data("D")
    p = cm.fold(d, year)
    if seed is None:
        return year, seed, left_out(d, p["train"], lambda t, i: trees(d, t, i)), left_out(d, p["inner"], lambda t, i: trees(d, t, i))
    chosen = nets.train(d, "timexer", "x", seed, p["inner"], p["valid"], nets.EPOCHS)[1]
    return year, seed, left_out(d, p["train"], lambda t, i: transformer(d, t, i, seed, chosen)), None


def store_left():
    from joblib import Parallel, delayed

    got = Parallel(16)(delayed(job_left)(y, s) for s in (*nets.SEEDS, None) for y in YEARS)
    of = {(y, s): (a, b) for y, s, a, b in got}
    np.savez(STORE / "left.npz", trees=[of[y, None][0] for y in YEARS], inner=[of[y, None][1] for y in YEARS], timexer=[np.mean([of[y, s][0] for s in nets.SEEDS], 0) for y in YEARS])


# ---------------------------------------------------------------- chained models

def joint(d, seed, part, first, valid, epochs, served=None):
    """A transformer with two outputs: its forecast and the weight of the trees, whose forecasts `first` are given."""
    import torch

    torch.manual_seed(seed)
    idx, y = part
    s = cm.scales(d, idx, y)
    x, stats = nets.tensors(d, idx, None, True)
    scaled = lambda a, i: torch.tensor(a[i] / s[d["country"][i]][:, None], dtype=torch.float32)  # noqa: E731
    t, f, ok = nets.targets(d, idx, y, s, False)[:, 0], scaled(first, idx), torch.tensor(np.isfinite(first[idx]) & np.isfinite(y[idx]))
    t, f = torch.nan_to_num(t), torch.nan_to_num(f)
    net = nets.Net("timexer", x[0].shape[2], len(d["names"]), len(d["regions"]), 2)
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.03)
    huber = lambda a, b: torch.nn.functional.smooth_l1_loss(a, b, reduction="none", beta=.5)  # noqa: E731

    def joined(out, f):
        w = torch.sigmoid(out[:, 1])
        return w * f + (1 - w) * out[:, 0], w
    best, chosen = np.inf, epochs
    for ep in range(1, epochs + 1):
        net.train()
        for b in torch.randperm(len(idx)).split(256):
            xb = [a[b] for a in x]
            keep = nets.shown(len(b), xb[0].shape[2])
            xb[0], xb[1], xb[2] = xb[0] * keep, xb[1] * keep, xb[2] * keep[:, 0]
            out = net(*xb)
            loss = ((huber(joined(out, f[b])[0], t[b]) + .5 * huber(out[:, 0], t[b]) + .01 * out[:, 1] ** 2) * ok[b]).sum() / ok[b].sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        if valid is not None and ep % 3 == 0:
            (i, v), fv = valid
            net.eval()
            with torch.no_grad():
                e = np.abs(joined(net(*nets.tensors(d, i, stats, True)[0]), scaled(fv, i))[0].numpy() - v[i] / s[d["country"][i]][:, None])
            if np.nanmean(e) < best:
                best, chosen = np.nanmean(e), ep
    if served is None:
        return chosen
    i, fs = served
    net.eval()
    with torch.no_grad():
        out, w = joined(net(*nets.tensors(d, i, stats, True)[0]), scaled(fs, i))
    return out.numpy() * s[d["country"][i]][:, None], w.numpy()


def placed(shape, idx, v):
    out = np.full(shape, np.nan)
    out[idx] = v
    return out


def job_chained(year, seed):
    quiet()
    d, k, z = ip.data("D"), list(YEARS).index(year), np.load(STORE / "left.npz")
    p, idx, n = cm.fold(d, year), un.served(d, year), d["y"].shape
    now = placed(n, idx, trees(d, p["train"], idx))
    if seed is None:  # trees on what the transformer leaves
        first = z["timexer"][k]
        q = p["train"][0], p["train"][1] - first
        return year, seed, idx, trees(d, q, idx), None, None
    inner, before = z["inner"][k], placed(n, p["valid"][0], trees(d, p["inner"], p["valid"][0]))
    rest = lambda part, f: (part[0], part[1] - f)  # noqa: E731
    fit = lambda a, i, e: nets.train(d, "timexer", "x", seed, a, i, e)  # noqa: E731
    chosen = fit(rest(p["inner"], inner), rest(p["valid"], before), nets.EPOCHS)[1]
    residual = now[idx] + transformer(d, rest(p["train"], z["trees"][k]), idx, seed, chosen)
    chosen = joint(d, seed, p["inner"], inner, (p["valid"], before), nets.EPOCHS)
    both, w = joint(d, seed, p["train"], z["trees"][k], None, chosen, (idx, now))
    return year, seed, idx, residual, both, w


def store_chained():
    from joblib import Parallel, delayed

    n = ip.data("D")["y"].shape
    out = {k: {s: np.full(n, np.nan) for s in (*nets.SEEDS, None)} for k in ("residual", "joint", "weight")}
    for _, seed, idx, *v in Parallel(16)(delayed(job_chained)(y, s) for s in (*nets.SEEDS, None) for y in YEARS):
        for k, a in zip(out, v):
            if a is not None:
                out[k][seed][idx] = a
    mean = lambda k: np.mean([out[k][s] for s in nets.SEEDS], 0)  # noqa: E731
    np.savez(STORE / "weights-chained.npz", trees=out["residual"][None], residual=mean("residual"), joint=mean("joint"), weight=mean("weight"))


# ---------------------------------------------------------------- the observation

def panel():
    """The two members, outcomes, widths of their own intervals and context of each origin."""
    p, z = g.panel(), np.load(un.STORE / "quantiles.npz")
    p["f"] = p["f"][:, :2]
    p["recent"] = g.recent(p)
    p["width"] = np.stack([np.abs(z[k][:, 1] - z[k][:, 0]) for k in ("trees", "timexer")], 1)[p["keep"]]
    return p


def context(p):
    s, f = p["s"][:, None], p["f"]
    gap = (f[:, 0] - f[:, 1]) / s
    one = np.column_stack([np.eye(4)[p["end"] % 4], p["strength"], np.log(p["s"]), p["move"] / p["s"], p["missing"], np.log(p["years"]), p["recent"]])
    two = [gap, np.abs(gap)] + ([np.log((p["width"][:, 0] + .01) / (p["width"][:, 1] + .01))] if "width" in p else [])
    return np.concatenate([np.repeat(np.eye(cm.H)[None], len(f), 0), np.repeat(one[:, None], cm.H, 1), np.stack(two, 2)], 2)


def flat(p, x, cells):
    """Context, trees less transformer, outcome less transformer, both in usual changes."""
    i, h = np.nonzero(cells)
    s = p["s"][i]
    return x[i, h], (p["f"][i, 0, h] - p["f"][i, 1, h]) / s, (p["y"][i, h] - p["f"][i, 1, h]) / s


# ---------------------------------------------------------------- the weight of the trees as a function of the observation

def linked(z, link):
    import torch

    return torch.sigmoid(z) if link == "softmax" else (z + .5).clamp(0, 1) if link == "sparsemax" else z + .5


def linear(x, gap, y, shrink, link="softmax", penalty="L2", hidden=0, seed=0, steps=400, rate=.02):
    """w(x) that lowers |w gap - y|, with a penalty towards 1/2; L1 by its proximal step."""
    import torch

    torch.manual_seed(seed)
    m, sd = x.mean(0), x.std(0) + 1e-6
    m[:cm.H], sd[:cm.H] = 0, 1
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    norm = lambda a: t(np.clip((a - m) / sd, -4, 4))  # noqa: E731
    net = torch.nn.Linear(x.shape[1], 1, bias=False)
    if hidden:
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1, bias=False))
    torch.nn.init.zeros_((net[2] if hidden else net).weight)
    X, D, Y = norm(x), t(gap), t(y)
    one, two = {"L1": (1, 0), "L2": (0, 1), "L1 and L2": (.5, .5)}[penalty]
    opt = torch.optim.SGD(net.parameters(), lr=rate, momentum=.9) if one else torch.optim.Adam(net.parameters(), lr=rate)
    for _ in range(steps):
        opt.zero_grad()
        z = net(X)[:, 0]
        inside = linked(z, link)
        if link == "sparsemax":  # the gradient also reaches the cases that are cut
            inside = inside + .1 * (z + .5 - inside) - (.1 * (z + .5 - inside)).detach()
        (inside * D - Y).abs().mean().add(shrink * two * sum((q ** 2).sum() for q in net.parameters())).backward()
        opt.step()
        if one:
            with torch.no_grad():
                for q in net.parameters():
                    q.copy_(q.sign() * (q.abs() - rate / (1 - .9) * shrink * one).clamp(min=0))

    def weight(a):
        with torch.no_grad():
            return linked(net(norm(a))[:, 0], link).numpy()
    weight.zeros = float(np.mean([(q.detach().abs() < 1e-6).float().mean().item() for q in net.parameters()]))
    return weight


def boosted(x, gap, y, keep):
    """Probability that the trees will be nearer, each case weighted by what the choice changes."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    a, b = np.abs(gap - y), np.abs(y)
    fit = HistGradientBoostingClassifier(max_iter=100, learning_rate=.05, max_leaf_nodes=4, min_samples_leaf=50, l2_regularization=10, random_state=0).fit(x, a < b, sample_weight=np.abs(a - b) + 1e-9)
    return lambda z: .5 + keep * (fit.predict_proba(z)[:, 1] - .5)


def similar(x, gap, y, keep, k=50):
    """The weight that would have been best over the k most similar past cases."""
    from sklearn.neighbors import NearestNeighbors

    m, sd, grid = x.mean(0), x.std(0) + 1e-6, np.linspace(0, 1, 21)
    near, e = NearestNeighbors(n_neighbors=min(k, len(x))).fit((x - m) / sd), np.abs(grid[None] * gap[:, None] - y[:, None])
    return lambda z: .5 + keep * (grid[e[near.kneighbors((z - m) / sd)[1]].mean(1).argmin(1)] - .5)


def served(p, fit, options, data=None, seeds=(0,), only=None):
    """Weight of the trees [origins, horizons]: before each year the option is chosen on the year before and the rule fitted again."""
    from joblib import Parallel, delayed

    def year(k, y):
        quiet()
        q = p if data is None else data[k]
        x, z = context(q), context(p) if data is None else context({a: v for a, v in p.items() if a != "width"})
        due = q["end"][:, None] + np.arange(1, cm.H + 1)
        seen = np.isfinite(q["y"]) & np.isfinite(q["f"]).all(1) & (True if only is None else np.isin(q["country"], only)[:, None])
        a, b, c = flat(q, x, seen & (due < 4 * y - 4)), flat(q, x, seen & (due >= 4 * y - 4) & (due < 4 * y)), flat(q, x, seen & (due < 4 * y))
        best = min(options, key=lambda o: np.abs(fit(*a, o, 0)(b[0]) * b[1] - b[2]).mean()) if len(options) > 1 else options[0]
        now = np.flatnonzero((p["end"] >= 4 * y - 1) & (p["end"] < 4 * y + 3))
        rules = [fit(*c, best, s) for s in seeds]
        return now, np.mean([r(z[now].reshape(-1, z.shape[2])) for r in rules], 0).reshape(len(now), -1), best, getattr(rules[0], "zeros", None)
    out, kept = np.full(p["y"].shape, np.nan), {}
    for y, (now, w, *how) in zip(YEARS, Parallel(12)(delayed(year)(k, y) for k, y in enumerate(YEARS))):
        out[now], kept[y] = w, how
    return out, kept


def by_horizon(x, gap, y, _, seed):
    grid, h = np.linspace(0, 1, 41), x[:, :cm.H].argmax(1)
    best = np.array([grid[np.abs(grid[None] * gap[h == j][:, None] - y[h == j][:, None]).mean(0).argmin()] for j in range(cm.H)])
    return lambda z: best[z[:, :cm.H].argmax(1)]


def windows(p):
    """For each year, both members inside its training window, with what was known at each origin."""
    d, z, out = ip.data("D"), np.load(STORE / "left.npz"), []
    past = g.pasts(d)
    base = {"end": d["end"], "country": d["country"], "strength": np.array([g.strength(v) for v in past]), "years": np.array([max(len(v), 1) / 4 for v in past]),
            "missing": np.isnan(d["x"]).mean((1, 2)), "move": np.nan_to_num(np.abs(d["x"][:, -1, 0] - d["x"][:, -5, 0]))}
    for k, y in enumerate(YEARS):
        idx, t = cm.fold(d, y)["train"]
        q = {a: v[idx] for a, v in base.items()} | {"f": np.stack([z["trees"][k][idx], z["timexer"][k][idx]], 1), "y": t[idx], "s": cm.scales(d, idx, t)[d["country"][idx]]}
        out.append(q | {"recent": g.recent(q)})
    return out


def rules(p, only=None):
    """{name: weights} of every alternative that joins the two members as they are."""
    w, kept = {}, {}
    add = lambda n, *a, **k: (lambda r: (w.__setitem__(n, r[0]), kept.__setitem__(n, r[1])))(served(p, *a, only=only, **k))  # noqa: E731
    for link in LINKS:
        for pen in PENALTIES:
            add(f"{link}, {pen}", lambda x, d, y, o, s, link=link, pen=pen: linear(x, d, y, o, link, pen), SHRINK)
    add("network, softmax", lambda x, d, y, o, s: linear(x, d, y, o, hidden=8, seed=s), SHRINK, seeds=range(3))
    add("boosted choice", lambda x, d, y, o, s: boosted(x, d, y, o), KEEP)
    add("similar cases", lambda x, d, y, o, s: similar(x, d, y, o), KEEP)
    return w, kept


def together(diff, a, b, draws=2000):
    """Mean differences [alternatives] with plain 95% intervals and with those that hold for all at once; economies and quarters resampled together."""
    r, (_, a), (_, b) = np.random.default_rng(0), np.unique(a, return_inverse=True), np.unique(b, return_inverse=True)
    pick = lambda v: np.bincount(r.integers(0, v.max() + 1, v.max() + 1), minlength=v.max() + 1)[v]  # noqa: E731
    boots = np.array([(w := pick(a) * pick(b)) @ diff / w.sum() for _ in range(draws)])
    m, sd = diff.mean(0), boots.std(0) + 1e-12
    c = np.quantile((np.abs(boots - m) / sd).max(1), .95)
    return [{"value": float(v), "plain": [float(q) for q in np.quantile(boots[:, j], [.025, .975])], "together": [float(v - c * sd[j]), float(v + c * sd[j])]} for j, v in enumerate(m)]


def says(p, w, at, halves):
    i, h = np.nonzero(at)
    e = np.abs(p["f"] - p["y"][:, None]) / p["s"][:, None, None]
    gain, c, due = (e[:, 1] - e[:, 0])[i, h], p["country"][i], p["end"][i] + h + 1
    out = {}
    for k, v in w.items():
        v = v[i, h]
        if v.std() < 1e-9:
            continue
        pick = ((v > .5) == (gain > 0)).astype(float)
        out[k] = {"mean": float(v.mean()), "sd": float(v.std()), "5% to 95%": np.quantile(v, [.05, .95]).tolist(), "picks the nearer member": g.boot(lambda q, z=pick: (q @ z) / q.sum(), c, due),
                  "weight with the real advantage": g.boot(g.corr(v, np.clip(gain, *np.quantile(gain, [.01, .99]))), c, due),
                  "two halves of the economies": [float(np.corrcoef(a[k][i, h], b[k][i, h])[0, 1]) for a, b in halves if k in a and a[k][i, h].std() > 1e-9 and b[k][i, h].std() > 1e-9]}
    return out


def read():
    p, q = panel(), un.sister()
    at = g.cells(p, q)
    w, kept = rules(p)
    w["one weight by horizon"], _ = served(p, by_horizon, (None,))
    w["inverse width"] = p["width"][:, 1] / p["width"].sum(1)
    w["softmax, L2, many more cases"], kept["softmax, L2, many more cases"] = served(p, lambda x, d, y, o, s: linear(x, d, y, o), SHRINK, windows(p))
    f = {"mean": p["f"].mean(1)} | {k: v * p["f"][:, 0] + (1 - v) * p["f"][:, 1] for k, v in w.items()}
    z = np.load(STORE / "weights-chained.npz")
    f |= {"chained, transformer on the trees": z["residual"][p["keep"]], "chained, trees on the transformer": p["f"][:, 1] + z["trees"][p["keep"]], "chained, weight inside the transformer": z["joint"][p["keep"]]}
    w["chained, weight inside the transformer"] = z["weight"][p["keep"]]
    err = {k: np.abs(v - p["y"]) for k, v in f.items()}
    names = [k for k in err if k != "mean"]
    diff = np.stack([err[k] - err["mean"] for k in names], 2)
    due = p["end"][:, None] + np.arange(1, cm.H + 1)
    out = {"kept": {k: {str(y): list(v) for y, v in r.items()} for k, r in kept.items()}}
    for n, c in at.items():
        full, first = c.all(1), c[:, 0]
        i, h = np.nonzero(c)
        views = {"all": (diff[i, h], p["country"][i], due[i, h]), "one quarter": (diff[first, 0], p["country"][first], due[first, 0]), "path": (diff[full].mean(1), p["country"][full], due[full, 0])}
        got = {v: together(*a) for v, a in views.items()}
        e = lambda k: {"all": float(err[k][c].mean()), "one quarter": float(err[k][first, 0].mean()), "path": float(err[k][full].mean()), "by horizon": [float(err[k][c[:, j], j].mean()) for j in range(cm.H)]}  # noqa: E731
        best = np.abs(p["f"] - p["y"][:, None]).min(1)
        out[n] = {"cells": int(c.sum()), "paths": int(full.sum()), "nearer member known afterwards": float(best[c].mean()), "mean": e("mean"), **{k: e(k) | {"minus the mean": {v: got[v][j] for v in got}} for j, k in enumerate(names)}}
    halves = []
    for r in range(3):
        x = np.random.default_rng(r).permutation(np.unique(p["country"]))
        halves.append(tuple(rules(p, s)[0] for s in (x[:14], x[14:])))
    out["what the weights say"] = {n: says(p, w, at[n], halves) for n in ("choice", "held out")}
    return out


def show(out):
    r3 = lambda v: np.round(v, 3).tolist()  # noqa: E731
    for n in ("choice", "choice without 2020 and 2021", "held out"):
        o = out[n]
        print(f"\n{n}: {o['cells']} cells, {o['paths']} paths; nearer member known afterwards {o['nearer member known afterwards']:.3f}; mean {r3(list(o['mean'].values())[:3])}")
        for k, v in sorted(((k, v) for k, v in o.items() if isinstance(v, dict) and "minus the mean" in v), key=lambda t: t[1]["all"]):
            m = v["minus the mean"]
            print(f"{k:40s} {v['all']:.3f} {v['one quarter']:.3f} {v['path']:.3f} | all {m['all']['value']:+.3f} {r3(m['all']['plain'])} together {r3(m['all']['together'])} | one {m['one quarter']['value']:+.3f} {r3(m['one quarter']['plain'])} | path {m['path']['value']:+.3f} {r3(m['path']['plain'])}")
    for n, o in out["what the weights say"].items():
        print("\n" + n)
        for k, v in o.items():
            print(f"{k:40s} mean {v['mean']:.2f} sd {v['sd']:.2f} {r3(v['5% to 95%'])} nearer {v['picks the nearer member']['value']:.3f} {r3(v['picks the nearer member']['both'])} advantage {v['weight with the real advantage']['value']:+.3f} {r3(v['weight with the real advantage']['both'])} halves {r3(v['two halves of the economies'])}")


if __name__ == "__main__":
    if sys.argv[1] == "left":
        store_left()
    elif sys.argv[1] == "chained":
        store_chained()
    else:
        out = read()
        (Path(__file__).resolve().parent / "weights.json").write_text(json.dumps(out, indent=1, default=float))
        show(out)
