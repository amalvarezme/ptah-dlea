"""Boosted trees whose forecast is an exact sum by group of inputs: no split joins two groups.

PYTHONPATH=../../../src python additive.py     Rule fixed in the task log (L25) before any value was computed.

Each path of a tree may use one group of inputs and the context (quarter, region, breaks, scale).  Given the context the forecast is a sum of one
function per group, so its Shapley values need one evaluation per group and background window instead of all sets, and hold without sampling sets."""
import json
from pathlib import Path

import common as cm
import numpy as np
import tables

HERE = Path(__file__).resolve().parent
OWNER = np.array([i for i, v in enumerate(cm.GROUPS.values()) for _ in v])


def columns(width):
    """Feature indices of each group and of the context, in the order of common.tabular."""
    c = len(cm.CHANNELS)
    lag, level = np.arange((cm.L - 1) * c), (cm.L - 1) * c + np.arange(c)
    own = [np.concatenate([lag[lag % c == k] for k in np.flatnonzero(OWNER == j)] + [level[OWNER == j]]) for j in range(len(cm.GROUPS))]
    return own, np.arange(cm.L * c, width)


def fit(d, part, drop=()):
    """Trees additive by group, trained without the groups in `drop`."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    tr, y = part
    s = cm.scales(d, tr, y)
    a, stats = tables.features(d, tr, None, True, s)
    own, context = columns(a.shape[1])
    gone = np.concatenate([own[j] for j in drop]).astype(int) if len(drop) else np.empty(0, int)
    a[:, gone] = 0
    allowed = [set(map(int, [*g, *context])) for g in own]
    t, models = y[tr] / s[d["country"][tr]][:, None], []
    for h in range(cm.H):
        ok = ~np.isnan(t[:, h])
        models.append(HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=1, random_state=0, interaction_cst=allowed).fit(a[ok], t[ok, h]))

    def run(at, idx):
        b = tables.features(at, idx, stats, True, s)[0]
        b[:, gone] = 0
        return np.column_stack([m.predict(b) for m in models]) * s[at["country"][idx]][:, None]

    return run


def explain(run, d, idx, back):
    """Forecast [cases, horizons], contributions [cases, groups, horizons] and base, against whole background windows."""
    at, other = np.repeat(idx, len(back)), np.tile(back, len(idx))
    mean = lambda x: run({k: d[k][at] for k in ("brk", "country", "region", "end")} | {"x": x, "names": d["names"], "regions": d["regions"]}, np.arange(len(at))).reshape(len(idx), len(back), -1).mean(1)
    base = mean(d["x"][other])
    parts = np.stack([mean(np.where(OWNER == j, d["x"][at], d["x"][other])) - base for j in range(len(cm.GROUPS))], 1)
    return run(d, idx), parts, base


def fit_explain(d, part, idx, back):
    return explain(fit(d, part), d, idx, back)


def one(year):
    import warnings

    import shapley as sh

    warnings.filterwarnings("ignore")
    d = cm.load()
    p, back = cm.fold(d, year), sh.background(d, year)
    idx = p["test"][0]
    return (idx, *fit_explain(d, p["train"], idx, back))


if __name__ == "__main__":
    import choose
    import score as sc
    from joblib import Parallel, delayed

    d, pred = cm.load(), choose.with_combinations(sc.predictions(cm.CACHE / "multi-output"))
    f, phi, base = np.full(d["y"].shape, np.nan), np.full((len(d["y"]), len(cm.GROUPS), cm.H), np.nan), np.full(d["y"].shape, np.nan)
    for idx, a, b, c in Parallel(10)(delayed(one)(y) for y in [*cm.DEV, *cm.TEST]):
        f[idx], phi[idx], base[idx] = a, b, c
    gap = float(np.nanmax(np.abs(base + phi.sum(1) - f)))
    pred["additive/x"], pred["mean3a/x"] = f, np.mean([pred["tabicl/x"], f, pred["timexer/x"]], 0)
    np.savez(cm.CACHE / "multi-output-additive.npz", forecast=f, phi=phi, base=base)
    names, res = ["additive/x", "trees/x", "trees/u", "mean3/x", "mean3a/x", "tabicl/x", "ridge/u", "sarima", "no_change"], {"largest_gap_of_the_sum": gap}
    pairs = [("additive/x", b) for b in ("trees/x", "trees/u", "mean3/x", "ridge/u", "sarima", "no_change")] + [("mean3a/x", "mean3/x")]
    for part, years in (("2012-2021", cm.DEV), ("2022-2025", cm.TEST)):
        out, err, n = sc.table(pred, d, years, names)
        res[part] = {"origins": n, "mae": {k: v["mae"] for k, v in out.items()}, "differences": {f"{a} - {b}": {h: sc.interval(err[a][:, j] - err[b][:, j]) for h, j in (("h1", 0), ("h2", 1), ("h3", 2), ("h4", 3), ("path", 4))} for a, b in pairs}}
        print("##", part, n, "origins; gap of the sum", gap)
        for k, v in res[part]["mae"].items():
            print(f"{k:12}", " ".join(f"{e:.3f}" for e in v))
        for k, v in res[part]["differences"].items():
            print(f"{k:24}", {h: [round(q, 3) for q in e] for h, e in v.items() if h in ("h1", "h4", "path")})
    (HERE / "additive.json").write_text(json.dumps(res, indent=1) + "\n")
