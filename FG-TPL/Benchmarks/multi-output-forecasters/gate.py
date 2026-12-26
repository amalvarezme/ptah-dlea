"""Does PTAH gain from a seasonal member by economy, and from weights learned for each observation?
Rule in the task log (L213), fixed before running.

gate.py seasonal   forecasts of the seasonal members at every origin, in the cache
gate.py chained    trees and transformer trained on what the seasonal member leaves unexplained (candidate C7)
gate.py read       writes gate.json"""
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import common as cm
import inputs as ip
import nets
import numpy as np
import uncertainty as un

STORE = cm.CACHE / "multi-output-gate"
YEARS, START, SPLIT = range(2014, 2026), 4 * 2014, 4 * 2023
NAMES = {"C0": "PTAH", "C1": "Thirds", "C2": "Half PTAH, half seasonal", "C3": "Fixed weights by horizon", "C4": "Weights by economy from recent errors", "C5": "Linear gate by observation", "C6": "Network gate by observation", "C7": "Chained on the seasonal residual"}
SHRINK = (.003, .01, .03, .1, .3, 1.)
SHORT = 16  # quarters below which the seasonal member keeps the last value


# ---------------------------------------------------------------- seasonal members

def seasonal(v, kind):
    """Changes from the last value over the next four quarters."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    if len(v) < SHORT:
        return np.zeros(cm.H)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if kind == "smoothing":
                f = ExponentialSmoothing(v, trend="add", damped_trend=True, seasonal="add", seasonal_periods=4).fit().forecast(cm.H)
            else:
                order = {"sarima": ((1, 0, 0), (1, 0, 0, 4)), "airline": ((0, 1, 1), (0, 1, 1, 4))}[kind]
                f = SARIMAX(v, order=order[0], seasonal_order=order[1], enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=50).forecast(cm.H)
            f = np.asarray(f) - v[-1]
            return f if np.isfinite(f).all() and np.abs(f).max() < 20 else np.zeros(cm.H)
        except Exception:
            return np.zeros(cm.H)


def pasts(d):
    """The total rate of the economy of each origin, up to that origin."""
    import pandas as pd

    df = pd.read_csv(cm.CACHE / "ilostat/panel.csv")
    s = {c: g.set_index("quarter").sort_index()["une15"] for c, g in df.groupby("country")}
    return [s[d["names"][c]].loc[:e].dropna().values for c, e in zip(d["country"], d["end"])]


def store_seasonal():
    from joblib import Parallel, delayed

    v = pasts(ip.data("D"))
    STORE.mkdir(exist_ok=True)
    np.savez(STORE / "seasonal.npz", **{k: np.array(Parallel(14)(delayed(seasonal)(x, k) for x in v)) for k in ("sarima", "airline", "smoothing")})


# ---------------------------------------------------------------- chained: members trained on the seasonal residual

def chained(year, seed):
    import tables
    import torch

    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    d = ip.data("D")
    s = np.load(STORE / "seasonal.npz")["sarima"]
    d = d | {"y": d["y"] - s}
    p, idx = cm.fold(d, year), un.served(d, year)
    if seed is None:
        return year, seed, idx, tables.fit_predict("trees", True, d, p["train"], idx)
    chosen = nets.train(d, "timexer", "x", seed, p["inner"], p["valid"], nets.EPOCHS)[1]
    net, _, stats, scale = nets.train(d, "timexer", "x", seed, p["train"], None, chosen)
    net.eval()
    with torch.no_grad():
        out = net(*nets.tensors(d, idx, stats, True)[0])[:, 0].numpy()
    return year, seed, idx, out * scale[d["country"][idx]][:, None]


def store_chained():
    from joblib import Parallel, delayed

    n = len(cm.load()["y"])
    out = {k: np.full((n, cm.H), np.nan) for k in (None, *nets.SEEDS)}
    for _, seed, idx, p in Parallel(14)(delayed(chained)(y, s) for s in (*nets.SEEDS, None) for y in YEARS):
        out[seed][idx] = p
    np.savez(STORE / "chained.npz", trees=out[None], timexer=np.mean([out[s] for s in nets.SEEDS], 0))


# ---------------------------------------------------------------- members, outcomes and context of each origin

def panel(kind="sarima"):
    """Members [origins, 3, horizons], outcomes and what is known at each origin."""
    import wide as wd

    d, f, z = ip.data("D"), np.load(ip.FORECASTS / "D.npz"), np.load(wd.STORE / "D-last-quarter.npz")
    a, b, s = f["trees"].copy(), f["timexer"].copy(), np.load(STORE / "seasonal.npz")[kind]
    a[z["idx"]], b[z["idx"]] = z["trees"], z["timexer"]
    size = np.full(len(a), np.nan)
    for y in range(2012, 2026):
        i = un.served(d, y)
        size[i] = cm.scales(d, *cm.fold(d, y)["train"])[d["country"][i]]
    keep = np.isfinite(a).all(1) & np.isfinite(b).all(1) & np.isfinite(size)
    past = pasts(d)
    p = {"f": np.stack([a, b, s], 1)[keep], "y": d["y"][keep], "s": size[keep], "end": d["end"][keep], "country": d["country"][keep], "keep": keep,
         "strength": np.array([strength(v) for v in past])[keep], "years": np.array([len(v) / 4 for v in past])[keep],
         "missing": np.isnan(d["x"]).mean((1, 2))[keep], "move": np.abs(d["x"][:, -1, 0] - d["x"][:, -5, 0])[keep]}
    p["move"] = np.nan_to_num(p["move"], nan=0.)
    p["key"] = [f"{d['names'][c]}|{e}" for c, e in zip(p["country"], p["end"])]
    p["recent"] = recent(p)
    return p


def strength(v):
    """Share of the variance of the quarterly changes that the quarter of the year explains."""
    x = np.diff(v)
    if len(x) < 8:
        return 0.
    q = np.arange(len(x)) % 4
    fit = np.array([x[q == k].mean() for k in range(4)])[q]
    return float(max(0., 1 - (x - fit).var() * (len(x) - 1) / (len(x) - 4) / x.var())) if x.var() > 0 else 0.


def recent(p, half=8):
    """Discounted mean absolute error of each member in the economy, scaled, over the targets observed by the origin [origins, members]."""
    e = np.abs(p["f"] - p["y"][:, None]) / p["s"][:, None, None]
    due = p["end"][:, None] + np.arange(1, cm.H + 1)
    out = np.full(e.shape[:2], np.nan)
    for i in range(len(e)):
        m = (due <= p["end"][i]) & np.isfinite(p["y"])
        own = m & (p["country"] == p["country"][i])[:, None]
        m = own if own.any() else m  # an economy without a target yet takes the errors of the panel up to that date
        if m.any():
            w = m * .5 ** ((p["end"][i] - due) / half)
            out[i] = (np.nan_to_num(e) * w[:, None]).sum((0, 2)) / w.sum()
    return np.where(np.isnan(out), 1., out)


def context(p):
    """[origins, horizons, features]: the horizon and what describes the observation."""
    s, f = p["s"][:, None], p["f"]
    one = np.column_stack([p["strength"], np.log(p["s"]), p["move"] / p["s"], p["missing"], np.log(p["years"]), p["recent"]])
    two = np.stack([np.abs(f[:, 0] - f[:, 1]) / s, np.abs(f[:, 2] - f[:, :2].mean(1)) / s], 2)
    return np.concatenate([np.repeat(np.eye(cm.H)[None], len(f), 0), np.repeat(one[:, None], cm.H, 1), two], 2)


# ---------------------------------------------------------------- weights

def gate(x, f, y, shrink, hidden=0, seed=0, steps=300):
    """Softmax weights of the members as a function of x, trained for the absolute error and shrunk to equal weights."""
    import torch

    torch.manual_seed(seed)
    m, sd = x.mean(0), x.std(0) + 1e-6
    m[:cm.H], sd[:cm.H] = 0, 1
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    norm = lambda a: t(np.clip((a - m) / sd, -4, 4))  # noqa: E731
    net = torch.nn.Linear(x.shape[1], f.shape[1], bias=False) if not hidden else torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, f.shape[1], bias=False))
    last = net if not hidden else net[2]
    torch.nn.init.zeros_(last.weight)
    X, F, Y = norm(x), t(f), t(y)
    opt = torch.optim.Adam(net.parameters(), lr=.03)
    for _ in range(steps):
        opt.zero_grad()
        w = torch.softmax(net(X), 1)
        loss = ((w * F).sum(1) - Y).abs().mean() + shrink * sum((q ** 2).sum() for q in net.parameters()) / f.shape[1]
        loss.backward()
        opt.step()

    def weights(z):
        with torch.no_grad():
            return torch.softmax(net(norm(z)), 1).numpy()
    return weights


def flat(p, x, cells):
    i, h = np.nonzero(cells)
    s = p["s"][i]
    return x[i, h], p["f"][i, :, h] / s[:, None], p["y"][i, h] / s


def learned(p, hidden=0, only=None, seeds=(0,), fixed=False):
    """Weights [origins, members, horizons] of a gate fitted again before each year; `only` keeps the training to some economies."""
    from joblib import Parallel, delayed

    x = context(p)[:, :, :cm.H] if fixed else context(p)
    due = p["end"][:, None] + np.arange(1, cm.H + 1)
    seen = np.isfinite(p["y"]) & (True if only is None else np.isin(p["country"], only)[:, None])
    err = lambda w, f, y: np.abs((w * f).sum(1) - y).mean()  # noqa: E731

    def year(y):
        import torch

        torch.set_num_threads(1)
        cut, now = 4 * y, np.flatnonzero((p["end"] >= 4 * y - 1) & (p["end"] < 4 * y + 3))
        a, b, c = flat(p, x, seen & (due < cut - 4)), flat(p, x, seen & (due >= cut - 4) & (due < cut)), flat(p, x, seen & (due < cut))
        best = min(SHRINK, key=lambda r: err(gate(*a, r, hidden)(b[0]), b[1], b[2]))
        w = np.mean([gate(*c, best, hidden, k)(x[now].reshape(-1, x.shape[2])) for k in seeds], 0)
        return now, w.reshape(len(now), cm.H, -1).transpose(0, 2, 1), best
    out, kept = np.full(p["f"].shape, np.nan), {}
    for y, (now, w, best) in zip(YEARS, Parallel(12)(delayed(year)(y) for y in YEARS)):
        out[now], kept[y] = w, best
    return out, kept


def followed(p, rates=(0, 1, 2, 4, 8, 16)):
    """Exponential weights from the recent errors of the economy; the rate is the one that did best before each year."""
    due = p["end"][:, None] + np.arange(1, cm.H + 1)
    w = {r: np.exp(-r * (p["recent"] - p["recent"].min(1, keepdims=True))) for r in rates}
    w = {r: (v / v.sum(1, keepdims=True))[:, :, None].repeat(cm.H, 2) for r, v in w.items()}
    e = {r: np.abs((v * p["f"]).sum(1) - p["y"]) / p["s"][:, None] for r, v in w.items()}
    out, kept = np.full(p["f"].shape, np.nan), {}
    for y in YEARS:
        now, past = (p["end"] >= 4 * y - 1) & (p["end"] < 4 * y + 3), np.isfinite(p["y"]) & (due < 4 * y)
        kept[y] = min(rates, key=lambda r: e[r][past].mean())
        out[now] = w[kept[y]][now]
    return out, kept


def candidates(p):
    same = lambda *v: np.broadcast_to(np.array(v, float)[None, :, None], p["f"].shape)  # noqa: E731
    w = {"C0": same(.5, .5, 0), "C1": same(1 / 3, 1 / 3, 1 / 3), "C2": same(.25, .25, .5)}
    kept = {}
    w["C3"], kept["C3"] = learned(p, fixed=True)
    w["C4"], kept["C4"] = followed(p)
    w["C5"], kept["C5"] = learned(p)
    w["C6"], kept["C6"] = learned(p, 8, seeds=range(5))
    return w, kept


# ---------------------------------------------------------------- reading

def boot(stat, a, b, draws=2000):
    """Value and 95% interval of stat(weights of the cells), with economies and target quarters resampled together."""
    r, (_, a), (_, b) = np.random.default_rng(0), np.unique(a, return_inverse=True), np.unique(b, return_inverse=True)
    pick = lambda v: np.bincount(r.integers(0, v.max() + 1, v.max() + 1), minlength=v.max() + 1)[v]  # noqa: E731
    return {"value": float(stat(np.ones(len(a)))), "both": np.nanquantile([stat(pick(a) * pick(b)) for _ in range(draws)], [.025, .975]).tolist()}


def corr(u, v):
    def of(w):
        x, y = u - w @ u / w.sum(), v - w @ v / w.sum()
        return (w @ (x * y)) / np.sqrt((w @ x ** 2) * (w @ y ** 2))
    return of


def cells(p, q=None):
    due = p["end"][:, None] + np.arange(1, cm.H + 1)
    ok = np.isfinite(p["y"])
    out = {"choice": ok & (p["end"][:, None] >= START - 1) & (due < SPLIT)}
    out["choice without 2020 and 2021"] = out["choice"] & ~np.isin(due // 4, (2020, 2021))
    if q is not None:
        of, held = {n: i for i, n in enumerate(p["key"])}, np.isfinite(q["y"]) & (q["end"][:, None] >= SPLIT - 1)
        out["held out"] = np.zeros(ok.shape, bool)
        for n, h in zip(q["key"], held):
            if h.any():
                out["held out"][of[n]] = h
    return out


def compare(p, err, cells, base):
    """Errors over the cells, at one quarter and over the whole path, each with its difference from the forecasters of `base`."""
    due, full = p["end"][:, None] + np.arange(1, cm.H + 1), cells.all(1)
    views = {"cells": lambda e: e[cells], "one quarter": lambda e: e[cells[:, 0], 0], "path": lambda e: e[full].mean(1)}
    unit = {"cells": (np.repeat(p["country"][:, None], cm.H, 1)[cells], due[cells]), "one quarter": (p["country"][cells[:, 0]], due[cells[:, 0], 0]), "path": (p["country"][full], due[full, 0])}
    out = {}
    for k, e in err.items():
        out[k] = {"error": float(e[cells].mean()), "by horizon": [float(e[cells[:, j], j].mean()) for j in range(cm.H)], "path": float(e[full].mean()),
                  "minus": {b: {n: boot(lambda w, v=of(e - err[b]): (w @ v) / w.sum(), *unit[n]) for n, of in views.items()} for b in base if b != k}}
    return out


def weights_read(p, w, at, halves):
    """What the weights say about each cell of `at`."""
    i, h = np.nonzero(at)
    e = np.abs(p["f"] - p["y"][:, None]) / p["s"][:, None, None]
    ptah = np.abs(p["f"][:, :2].mean(1) - p["y"]) / p["s"][:, None]
    c, due = p["country"][i], p["end"][i] + h + 1
    best, gain, out = e[i, :, h].argmin(1), (ptah - e[:, 2])[i, h], {}
    for k in ("C3", "C4", "C5", "C6"):
        v = w[k][i, :, h]
        out[k] = {"mean weights": v.mean(0).tolist(), "sd of the weights": v.std(0).tolist(), "range of the seasonal weight, 5% to 95%": np.quantile(v[:, 2], [.05, .95]).tolist(),
                  "heaviest is the best": boot(lambda q, z=(v.argmax(1) == best).astype(float): (q @ z) / q.sum(), c, due),
                  "seasonal weight with its advantage": boot(corr(v[:, 2], np.clip(gain, *np.quantile(gain, [.01, .99]))), c, due)}
        if k in halves:
            out[k]["halves of the economies, correlation of the seasonal weight"] = [float(np.corrcoef(a[i, 2, h], b[i, 2, h])[0, 1]) for a, b in halves[k]]
    return out


def read():
    p, q = panel(), un.sister()
    at = cells(p, q)
    w, kept = candidates(p)
    f = {k: (v * p["f"]).sum(1) for k, v in w.items()}
    z = np.load(STORE / "chained.npz")
    f["C7"] = (z["trees"] + z["timexer"])[p["keep"]] / 2 + p["f"][:, 2]
    alone = {"trees": p["f"][:, 0], "transformer": p["f"][:, 1], "seasonal": p["f"][:, 2]}
    err = {k: np.abs(v - p["y"]) for k, v in (f | alone).items()}
    choice = compare(p, err, at["choice"], ("C0",))
    fixed = min(("C1", "C2", "C3"), key=lambda k: choice[k]["error"])
    out = {"names": NAMES, "best fixed": fixed, "penalties": kept}
    of = {n: i for i, n in enumerate(p["key"])}
    err["PSANH"] = np.full(p["y"].shape, np.nan)
    for n, v, last in zip(q["key"], q["point"], q["last"]):
        if n in of:
            err["PSANH"][of[n]] = np.abs(v - last - p["y"][of[n]])
    for n, c in at.items():
        r = err if np.isfinite(err["PSANH"][c]).all() else {k: v for k, v in err.items() if k != "PSANH"}
        out[n] = {"cells": int(c.sum()), "paths": int(c.all(1).sum())} | compare(p, r, c, ("C0", fixed) + (("PSANH",) if "PSANH" in r else ()))
    e = np.stack([err[k] for k in alone], 1)
    out["best member known afterwards"] = {n: float(e.min(1)[c].mean()) for n, c in at.items()}
    economies, halves = np.unique(p["country"]), {"C5": [], "C6": []}
    for r in range(3):
        x = np.random.default_rng(r).permutation(economies)
        for k, hidden in (("C5", 0), ("C6", 8)):
            halves[k].append(tuple(learned(p, hidden, g, range(3) if hidden else (0,))[0] for g in (x[:14], x[14:])))
    out["weights"] = {n: weights_read(p, w, c, halves) for n, c in at.items() if "without" not in n}
    out["other seasonal members"] = {}
    for kind in ("airline", "smoothing"):
        v = panel(kind)
        ww, _ = candidates(v)
        er = {k: np.abs((a * v["f"]).sum(1) - v["y"]) for k, a in ww.items()} | {"seasonal": np.abs(v["f"][:, 2] - v["y"])}
        out["other seasonal members"][kind] = {n: compare(v, er, c, ("C0",)) for n, c in cells(v, q).items()}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "seasonal":
        store_seasonal()
    elif sys.argv[1] == "chained":
        store_chained()
    else:
        out = read()
        (Path(__file__).resolve().parent / "gate.json").write_text(json.dumps(out, indent=1, default=float))
        for n in ("choice", "choice without 2020 and 2021", "held out"):
            print("\n" + n, out[n]["cells"], out[n]["paths"], "best member known afterwards", round(out["best member known afterwards"][n], 3))
            for k, r in out[n].items():
                if isinstance(r, dict):
                    print(f"{NAMES.get(k, k):40s} {r['error']:.3f} path {r['path']:.3f}", np.round(r["by horizon"], 3), {f"{b}, {n}": [round(m["value"], 3), *np.round(m["both"], 3).tolist()] for b, v in r["minus"].items() for n, m in v.items()})
        print("\nbest fixed", out["best fixed"])
        print(json.dumps(out["weights"], indent=1))
        for kind, v in out["other seasonal members"].items():
            for n, r in v.items():
                print(kind, n, {k: (round(x["error"], 3), np.round(x["minus"]["C0"]["cells"]["both"], 3).tolist() if "C0" in x["minus"] else None) for k, x in r.items()})
