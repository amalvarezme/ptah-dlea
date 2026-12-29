"""Prediction intervals for PTAH: candidates, choice on the earlier targets and one reading on the held-out ones.
Rule in the task log (L205), fixed before running.

uncertainty.py quantiles   both members trained for the 5% and 95% quantiles (candidate U6), in the cache
uncertainty.py read        writes uncertainty.json"""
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
import psanh as ps
import wide as wd

STORE = cm.CACHE / "multi-output-uncertainty"
YEARS, LEVEL, FLOOR, START, SPLIT = range(2012, 2026), .9, 20, 4 * 2014, 4 * 2023
NAMES = {"U1": "Horizon and group", "U2": "Usual change", "U3": "Usual change and disagreement", "U4": "Usual change, recent errors weigh more", "U5": "Usual change, adapted level", "U6": "Quantile training"}


# ---------------------------------------------------------------- the two members for the 5% and 95% quantiles

def pinball(e, q):
    return np.maximum(q * e, (q - 1) * e) if isinstance(e, np.ndarray) else (q * e).maximum((q - 1) * e)


def quantile_net(d, seed, tr, va, epochs):
    """The transformer of nets.train with two outputs, one for each quantile, and the pinball loss."""
    import torch

    torch.manual_seed(seed)
    idx, y = tr
    s, (x, stats) = cm.scales(d, idx, y), nets.tensors(d, idx, None, True)
    t, q = nets.targets(d, idx, y, s, False)[:, 0], torch.tensor([.05, .95])[None, :, None]
    net = nets.Net("timexer", x[0].shape[2], len(d["names"]), len(d["regions"]), 2)
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.03)
    loss = lambda out, t: pinball(torch.nan_to_num(t)[:, None] - out, q).mul(~torch.isnan(t)[:, None]).sum() / (~torch.isnan(t)).sum().clamp(min=1)  # noqa: E731
    best, chosen = np.inf, epochs
    if va is not None:
        xv, tv = nets.tensors(d, va[0], stats, True)[0], nets.targets(d, va[0], va[1], s, False)[:, 0]
    for ep in range(1, epochs + 1):
        net.train()
        for b in torch.randperm(len(idx)).split(256):
            xb = [a[b] for a in x]
            keep = nets.shown(len(b), xb[0].shape[2])
            xb[0], xb[1], xb[2] = xb[0] * keep, xb[1] * keep, xb[2] * keep[:, 0]
            opt.zero_grad()
            loss(net(*xb), t[b]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        if va is not None and ep % 3 == 0:
            net.eval()
            with torch.no_grad():
                v = loss(net(*xv), tv).item()
            if v < best:
                best, chosen = v, ep
    return net.eval(), chosen, stats, s


def served(d, year):
    """Origins of the model fitted before `year`: the last quarter of the year before and the first three of the year."""
    return np.flatnonzero((d["end"] >= 4 * year - 1) & (d["end"] < 4 * year + 3))


def quantiles(year, seed):
    import tables
    import torch

    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    d = ip.data("D")
    p, idx = cm.fold(d, year), served(d, year)
    if seed is None:
        from sklearn.ensemble import HistGradientBoostingRegressor

        tr, y = p["train"]
        s = cm.scales(d, tr, y)
        a, stats = tables.features(d, tr, None, True, s)
        b, t = tables.features(d, idx, stats, True, s)[0], y[tr] / s[d["country"][tr]][:, None]
        fit = lambda h, q: HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=200, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=1, random_state=0).fit(a[(ok := ~np.isnan(t[:, h]))], t[ok, h]).predict(b)  # noqa: E731
        return year, seed, idx, np.stack([np.column_stack([fit(h, q) for h in range(cm.H)]) for q in (.05, .95)], 1) * s[d["country"][idx]][:, None, None]
    chosen = quantile_net(d, seed, p["inner"], p["valid"], nets.EPOCHS)[1]
    net, _, stats, s = quantile_net(d, seed, p["train"], None, chosen)
    with torch.no_grad():
        out = net(*nets.tensors(d, idx, stats, True)[0]).numpy()
    return year, seed, idx, out * s[d["country"][idx]][:, None, None]


def run():
    from joblib import Parallel, delayed

    n = len(cm.load()["y"])
    out = {k: np.full((n, 2, cm.H), np.nan) for k in (None, *nets.SEEDS)}
    for _, seed, idx, p in Parallel(14)(delayed(quantiles)(y, s) for s in (*nets.SEEDS, None) for y in YEARS):
        out[seed][idx] = p
    STORE.mkdir(exist_ok=True)
    np.savez(STORE / "quantiles.npz", trees=out[None], timexer=np.mean([out[s] for s in nets.SEEDS], 0))


# ---------------------------------------------------------------- the panel of forecasts and errors

def panel():
    """Origins with a forecast: the two members with the cut of the sister paper, outcomes, usual change and group."""
    d, f, z = ip.data("D"), np.load(ip.FORECASTS / "D.npz"), np.load(wd.STORE / "D-last-quarter.npz")
    a, b, scale = f["trees"].copy(), f["timexer"].copy(), np.full(len(d["end"]), np.nan)
    a[z["idx"]], b[z["idx"]] = z["trees"], z["timexer"]
    for y in YEARS:
        i = served(d, y)
        scale[i] = cm.scales(d, *cm.fold(d, y)["train"])[d["country"][i]]
    keep = np.isfinite(a).all(1) & np.isfinite(scale)
    p = {"point": (a + b) / 2, "gap": np.abs(a - b), "y": d["y"], "s": scale, "end": d["end"], "country": d["country"], "group": d["region"]}
    p = {k: v[keep] for k, v in p.items()}
    p["key"] = [f"{d['names'][c]}|{e}" for c, e in zip(p["country"], p["end"])]
    if (STORE / "quantiles.npz").exists():
        q = np.load(STORE / "quantiles.npz")
        p["low"], p["high"] = (((q["trees"] + q["timexer"]) / 2)[keep][:, k] for k in (0, 1))
    return p


def sister():
    """The same panel for PSANH, from the forecasts and outcomes stored by its paper."""
    s, d = json.loads((ps.STORE / "sister.json").read_text()), cm.load()
    group = {str(n): int(d["region"][d["country"] == k][0]) for k, n in enumerate(d["names"])}
    last = {f"{d['names'][c]}|{e}": v for c, e, v in zip(d["country"], d["end"], d["x"][:, -1, 0])}
    rows = {**{k: (v, s["development outcomes"][k]) for k, v in s["development"][ps.PSANH].items()}, **{k: (v, s["outcomes"][k]) for k, v in s["path"][ps.PSANH].items()}}
    keys = sorted(rows)
    point, y = (np.array([[np.nan if v is None else v for v in rows[k][j]] for k in keys], float) for j in (0, 1))
    return {"point": point, "y": y, "s": np.ones(len(keys)), "gap": np.zeros_like(y), "end": np.array([int(k.split("|")[1]) for k in keys]), "country": np.array([k.split("|")[0] for k in keys]), "group": np.array([group[k.split("|")[0]] for k in keys]), "key": keys, "last": np.array([[last.get(k, np.nan)] for k in keys])}


# ---------------------------------------------------------------- the candidates

def rank(e, level=LEVEL, w=None):
    """The conformal quantile: the smallest error that leaves room for the new one; infinite when there are too few."""
    if not len(e) or level >= 1:
        return np.inf
    i = np.argsort(e)
    w = np.ones(len(e)) if w is None else w[i]
    c = np.cumsum(w) / (w.sum() + 1)
    k = np.searchsorted(c, level - 1e-12)
    return e[i][k] if k < len(e) else np.inf


def intervals(p, kind):
    """Lower and upper limit of every origin and horizon, each from the errors observed by that origin."""
    from scipy.optimize import nnls

    e = p["y"] - p["point"]
    miss, end, g, s = np.abs(e), p["end"], p["group"], p["s"][:, None]
    half, lo, hi = np.full(e.shape, np.inf), p["point"], p["point"]
    if kind == "U6":
        lo, hi = np.minimum(p["low"], p["high"]), np.maximum(p["low"], p["high"])
        miss = np.where(np.isfinite(e), np.maximum(lo - p["y"], p["y"] - hi), np.nan)
    level = np.full(cm.H, LEVEL)
    for t in np.unique(end):
        now = np.flatnonzero(end == t)
        for h in range(cm.H):
            past = np.flatnonzero((end + h + 1 <= t) & np.isfinite(miss[:, h]))
            if len(past) < FLOOR:
                continue
            if kind in ("U1", "U6"):
                for k in np.unique(g[now]):
                    cell = past[g[past] == k]
                    half[now[g[now] == k], h] = rank(miss[cell if len(cell) >= FLOOR else past, h])
                continue
            size, new = s[past, 0], s[now, 0]
            if kind == "U3":
                w, _ = nnls(np.column_stack([np.ones(len(past)), p["gap"][past, h] / size]), miss[past, h] / size)
                size, new = size * w[0] + w[1] * p["gap"][past, h], new * w[0] + w[1] * p["gap"][now, h]
            if kind == "U5":
                due = np.flatnonzero(end + h + 1 == t)
                due = due[np.isfinite(miss[due, h]) & np.isfinite(half[due, h])]
                if len(due):
                    level[h] = np.clip(level[h] + .05 * (LEVEL - (miss[due, h] <= half[due, h]).mean()), .5, .995)
            half[now, h] = new * rank(miss[past, h] / size, level[h], .5 ** ((t - end[past]) / 12) if kind == "U4" else None)
    return lo - half, hi + half


def band(p, kind):
    """Limits that aim at the four outcomes at once: the largest miss of each earlier path, in units of the mean absolute error of its horizon and group."""
    e, end, g = np.abs(p["y"] - p["point"]), p["end"], p["group"]
    lo, hi = (np.minimum(p["low"], p["high"]), np.maximum(p["low"], p["high"])) if kind == "U6" else (p["point"], p["point"])
    miss, out = np.maximum(lo - p["y"], p["y"] - hi), np.full((2, *e.shape), np.nan)
    for t in np.unique(end):
        size = np.full((g.max() + 1, cm.H), np.nan)
        for h in range(cm.H):
            past = np.flatnonzero((end + h + 1 <= t) & np.isfinite(e[:, h]))
            for k in range(len(size)):
                cell = past[g[past] == k]
                size[k, h] = e[cell if len(cell) >= FLOOR else past, h].mean() if len(past) >= FLOOR else np.nan
        done = np.flatnonzero((end + cm.H <= t) & np.isfinite(miss).all(1))
        now = np.flatnonzero(end == t)
        if len(done) >= FLOOR and np.isfinite(size).all():
            q = rank((miss[done] / size[g[done]]).max(1))
            out[:, now] = lo[now] - q * size[g[now]], hi[now] + q * size[g[now]]
    return out


def rho(a, b):
    """Spearman rank correlation."""
    from scipy.stats import spearmanr
    return spearmanr(a, b)[0]


def score(lo, hi, y):
    """Interval score: width plus 2/alpha times the distance of an outcome that falls outside."""
    a = 1 - LEVEL
    return hi - lo + 2 / a * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def resampled(v, a, b, draws=2000):
    """95% interval of a mean with economies and target quarters resampled together."""
    r, (_, a), (_, b) = np.random.default_rng(0), np.unique(a, return_inverse=True), np.unique(b, return_inverse=True)
    out = []
    for _ in range(draws):
        w = np.bincount(r.integers(0, a.max() + 1, a.max() + 1), minlength=a.max() + 1)[a] * np.bincount(r.integers(0, b.max() + 1, b.max() + 1), minlength=b.max() + 1)[b]
        out.append((w @ v) / w.sum())
    return np.quantile(out, [.025, .975]).tolist()


def summary(p, lim, cells, base=None):
    (lo, hi), y = lim, p["y"]
    i, h = np.nonzero(cells)
    inside, sc, wide = ((lo <= y) & (y <= hi))[i, h], score(lo, hi, y)[i, h], (hi - lo)[i, h]
    due = p["end"][i] + h + 1
    out = {"cells": len(i), "coverage": inside.mean(), "coverage interval": resampled(inside.astype(float), p["country"][i], due), "width": wide.mean(), "score": sc.mean(),
           "by horizon": [{"coverage": inside[h == k].mean(), "width": wide[h == k].mean(), "score": sc[h == k].mean()} for k in range(cm.H)],
           "by group": {str(k): {"cells": int((p["group"][i] == k).sum()), "coverage": inside[p["group"][i] == k].mean(), "width": wide[p["group"][i] == k].mean()} for k in np.unique(p["group"])}}
    e = {c: inside[p["country"][i] == c].mean() for c in np.unique(p["country"][i])}
    out["economies"] = {"lowest": min(e.values()), "highest": max(e.values()), "below 0.8": int(sum(v < .8 for v in e.values())), "mean distance to 0.9": float(np.mean([abs(v - LEVEL) for v in e.values()]))}
    if base is not None:
        d = sc - score(*base, y)[i, h]
        out["score minus U1"] = {"value": d.mean(), "both": resampled(d, p["country"][i], due)}
    return out


def read():
    p, q = panel(), sister()
    kinds = [k for k in NAMES if k != "U6" or "low" in p]
    lim = {k: intervals(p, k) for k in kinds}
    due = p["end"][:, None] + np.arange(1, cm.H + 1)
    done = np.isfinite(p["y"]) & np.all([np.isfinite(b).all(0) for b in [np.stack(v) for v in lim.values()]], 0)
    held = np.isfinite(q["y"]) & (q["end"][:, None] >= SPLIT - 1)
    of = {n: i for i, n in enumerate(p["key"])}
    row, mine = np.array([of[n] for n, h in zip(q["key"], held) if h.any()]), held.any(1)
    same = np.zeros(done.shape, bool)
    same[row] = held[mine]
    assert (done[same.any(1)] >= same[same.any(1)]).all() and np.nanmax(np.abs(p["y"][row] - (q["y"][mine] - q["last"][mine]))[held[mine]]) < .02
    views = {"choice": done & (p["end"][:, None] >= START) & (due < SPLIT), "held out": same}
    views["choice without 2020 and 2021"] = views["choice"] & ~np.isin(due // 4, (2020, 2021))
    out = {n: {NAMES[k]: summary(p, lim[k], c, lim["U1"]) for k in kinds} for n, c in views.items()}
    sl = intervals(q, "U1")
    out["held out"]["PSANH, its own rule"] = summary(q, sl, held)
    a, b, n, h = score(*lim["U6"], p["y"])[row], score(*sl, q["y"])[mine], *np.nonzero(held[mine])
    out["PTAH minus PSANH, score"] = {"value": float((a - b)[n, h].mean()), "both": resampled((a - b)[n, h], p["country"][row][n], p["end"][row][n] + h + 1)}
    out["2020 and 2021"] = {NAMES[k]: summary(p, lim[k], views["choice"] & np.isin(due // 4, (2020, 2021))) for k in ("U1", "U6")}
    lo, hi = lim["U6"]
    out["point inside the interval"] = float(((lo <= p["point"]) & (p["point"] <= hi))[views["choice"] | same].mean())
    out["limits crossed"] = int((lo > hi)[views["choice"] | same].sum())
    out["held out without zero inside"] = {"by horizon": [int(((lo > 0) | (hi < 0))[same[:, k], k].sum()) for k in range(cm.H)], "cells": [int(same[:, k].sum()) for k in range(cm.H)]}
    out["held out, rank correlation of forecast and outcome across economies"] = [float(np.mean([rho(p["point"][m, k], p["y"][m, k]) for m in (same[:, k] & (p["end"] == t) for t in np.unique(p["end"][same[:, k]]))])) for k in range(cm.H)]
    paths = {}
    for name, v, kind, sel in (("PTAH, choice", p, "U6", (p["end"] >= START) & (p["end"] + cm.H < SPLIT)), ("PTAH, held out", p, "U6", same.all(1)), ("PSANH, held out", q, "U1", held.all(1))):
        x, y = band(v, kind)[:, sel], v["y"][sel]
        ok = np.isfinite(y).all(1) & np.isfinite(x).all((0, 2))
        paths[name] = {"paths": int(ok.sum()), "held": float(((x[0] <= y) & (y <= x[1])).all(1)[ok].mean()), "width": float((x[1] - x[0])[ok].mean())}
        if v is p:  # the limits of PSANH are rates and not changes
            paths[name]["without zero inside at some quarter"] = int(((x[0] > 0) | (x[1] < 0)).any(1)[ok].sum())
    out["band"] = paths
    ex = {}
    b = band(p, "U6")
    for c in ("DEU", "CYP"):
        i = of[f"{c}|{4 * 2024 + 2}"]
        ex[c] = {"point": p["point"][i].tolist(), "low": lo[i].tolist(), "high": hi[i].tolist(), "band low": b[0, i].tolist(), "band high": b[1, i].tolist(), "outcome": p["y"][i].tolist()}
    out["example"] = ex
    return out, p, q, lim, sl, views, held


if __name__ == "__main__":
    if sys.argv[1] == "quantiles":
        run()
    else:
        out = read()[0]
        (Path(__file__).resolve().parent / "uncertainty.json").write_text(json.dumps(out, indent=1, default=float))
        for n, v in out.items():
            print("\n" + n if isinstance(v, dict) else (n, v))
            for k, r in v.items() if isinstance(v, dict) else ():
                if not isinstance(r, dict) or "cells" not in r:
                    print("  ", k, r)
                    continue
                m = r.get("score minus U1")
                print(f"{k:42s} n {r['cells']:5d} cov {r['coverage']:.3f} {np.round(r['coverage interval'], 3)} width {r['width']:.2f} score {r['score']:.3f}", "" if m is None else f"{m['value']:+.3f} {np.round(m['both'], 3)}", [f"{x['coverage']:.2f}" for x in r["by horizon"]], [f"{x['coverage']:.2f}" for x in r["by group"].values()], {a: round(b, 2) for a, b in r["economies"].items()})
