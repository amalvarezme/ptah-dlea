"""GDP and consumer prices as inputs of the forecaster, for its explanation.  Rule in the task log (L279), fixed before running.

macro.py run ARM [ARM...]  forecasts: G GDP, P prices, GP both, L both with GDP one quarter late
macro.py shapley           exact values of the groups without the two inputs (A) and with both (GP), third-quarter origins
macro.py read              writes macro.json"""
import itertools
import json
import math
import sys
import warnings

import gdp
import common as cm
import hybrid as hy
import nets
import numpy as np
import score as sc
import tables
import torch
from joblib import Parallel, delayed

STORE, RAW, JOBS = cm.CACHE / "multi-output-macro", cm.CACHE / "prices/raw", 10
WORLD_BANK = ("COL", "CHL", "MEX", "PER", "URY", "DOM", "MKD")
month = lambda t: int(t[:4]) * 12 + int(t[-2:]) - 1  # noqa: E731


def imf(name, at):
    r = json.loads((RAW / f"{name}.json").read_text())["series"]["docs"][0]
    return {at(p): float(v) for p, v in zip(r["period"], r["value"]) if v not in (None, "NA")}


def output():
    """Four-quarter growth of real GDP by economy; the Dominican Republic from the IMF."""
    return gdp.series() | {"DOM": gdp.growth(imf("dom_gdp_imf", gdp.quarter))}


def quarterly(level):
    """Mean of the three months; a quarter with a missing month stays missing."""
    return {q: float(np.mean([level[3 * q + i] for i in range(3)])) for q in {m // 3 for m in level} if all(3 * q + i in level for i in range(3))}


def prices():
    """Four-quarter growth of consumer prices by economy."""
    j = json.loads((RAW / "hicp_minr.json").read_text())
    geo, time = (j["dimension"][k]["category"]["index"] for k in ("geo", "time"))
    level = {c: {month(t): j["value"][str(geo[g] * len(time) + i)] for t, i in time.items() if str(geo[g] * len(time) + i) in j["value"]} for c, g in gdp.GEO.items()}
    bank = {}
    for r in json.loads((RAW / "wb_cpi.json").read_text())[1]:
        if r["value"] is not None:
            bank.setdefault(r["country"]["id"], {})[month(r["date"])] = r["value"]
    level |= {c: bank[c] for c in WORLD_BANK} | {"MNE": imf("mne_cpi_imf", month)}
    return {c: gdp.growth(quarterly(v)) for c, v in level.items()}


def data(arm):
    d = cm.load()
    if "G" in arm or arm == "L":
        d = gdp.add(d, output(), lag=int(arm == "L"))
    return gdp.add(d, prices()) if "P" in arm or arm == "L" else d


def job(arm, kind, year, seed=0):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    d = data(arm)
    p = cm.fold(d, year)
    idx = p["test"][0]
    if kind == "timexer":
        return kind, seed, idx, gdp.apply(gdp.net(d, year, seed), gdp.take(d, idx))
    return kind, 0, idx, tables.fit_predict(kind, True, d, p["train"], idx, None)


def run(arms):
    n = len(cm.load()["y"])
    for arm in arms:
        jobs = [("timexer", y, s) for y in gdp.YEARS[::-1] for s in nets.SEEDS] + [("trees", y) for y in gdp.YEARS]
        out = {k: np.full((3 if k == "timexer" else 1, n, cm.H), np.nan) for k in ("timexer", "trees")}
        for kind, seed, idx, p in Parallel(JOBS)(delayed(job)(arm, *j) for j in jobs):
            out[kind][seed, idx] = p
        np.savez(STORE / f"{arm}.npz", **{k: v.mean(0) for k, v in out.items()})
        print(arm, "done", flush=True)


def sets(n):
    return np.array(list(itertools.product((0, 1), repeat=n)), bool)


def shapley(v):
    """Exact Shapley values [groups, horizons] from the value of every set [2**groups, horizons]."""
    n = int(math.log2(len(v)))
    s, size = sets(n), sets(n).sum(1)
    out = np.zeros((n, v.shape[1]))
    for j in range(n):
        without = np.flatnonzero(~s[:, j])
        w = np.array([math.factorial(k) * math.factorial(n - 1 - k) / math.factorial(n) for k in size[without]])
        out[j] = w @ (v[without + 2 ** (n - 1 - j)] - v[without])
    return out


def explain(arm, year, member):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    d = data(arm)
    extra = d["x"].shape[2] - sum(map(len, cm.GROUPS.values()))
    owner = np.append(np.repeat(np.arange(len(cm.GROUPS)), [len(v) for v in cm.GROUPS.values()]), len(cm.GROUPS) + np.arange(extra)).astype(int)
    s = sets(len(cm.GROUPS) + extra)
    train, y = cm.fold(d, year)["train"]
    cases = np.flatnonzero((d["end"] // 4 == year) & (d["end"] % 4 == 2))
    both = data("GP")["x"][train][:, -1, -2:]
    pool = train[(d["end"][train] % 4 == 2) & np.isfinite(both).all(1)]
    back = np.random.default_rng(year).choice(pool, 16, replace=False)
    z = gdp.take(d, np.repeat(cases, len(s) * len(back)))
    z["x"] = np.concatenate([np.where(np.repeat(s[:, owner], len(back), 0)[:, None], d["x"][i], np.tile(d["x"][back], (len(s), 1, 1))) for i in cases])
    if member == "trees":
        v = tables.fit_predict("trees", True, d, (train, y), np.arange(len(z["end"])), at=z)
    else:
        v = np.mean([gdp.apply(gdp.net(d, year, k), z) for k in nets.SEEDS], 0)
    return cases, np.array([shapley(q) for q in v.reshape(len(cases), len(s), len(back), cm.H).mean(2)])


def explain_all():
    for arm in ("A", "GP"):
        got = Parallel(JOBS)(delayed(explain)(arm, y, k) for k in ("timexer", "trees") for y in gdp.YEARS)
        n = len(gdp.YEARS)
        np.savez(STORE / f"shapley-{arm}.npz", idx=np.concatenate([c for c, _ in got[:n]]), timexer=np.concatenate([v for _, v in got[:n]]), trees=np.concatenate([v for _, v in got[n:]]))
        print(arm, "explained", flush=True)


def read():
    d, out = data("GP"), {}
    m = np.isin(d["end"] // 4, gdp.YEARS)
    out["share of windows with the value at the origin"] = {k: float(np.isfinite(d["x"][m][:, -1, j]).mean()) for k, j in (("GDP", -2), ("prices", -1))}
    f = {"A": np.load(cm.CACHE / "multi-output-gdp/A.npz")} | {a: np.load(STORE / f"{a}.npz") for a in ("G", "P", "GP", "L")}
    p = {f"{n} {a}": (v["trees"] + v["timexer"]) / 2 if n == "mean" else v[n] for a, v in f.items() for n in ("mean", "trees", "timexer")}
    for name, ys in (("2012-2021", cm.DEV), ("2022-2025", cm.TEST)):
        t, err, n = sc.table(p, d, ys)
        out[name] = {"origins": n, "mae": {k: np.round(v["mae"], 4).tolist() for k, v in t.items()}, "minus A": {k: {h: sc.interval(e[:, j] - err[k.split()[0] + " A"][:, j]) for h, j in (("one", 0), ("four", 3), ("path", 4))} for k, e in err.items() if not k.endswith(" A")}}
    a, b = np.load(STORE / "shapley-A.npz"), np.load(STORE / "shapley-GP.npz")
    i = b["idx"]
    assert (a["idx"] == i).all()
    who, year = d["country"][i], d["end"][i] // 4
    mean = {"A": (a["trees"] + a["timexer"]) / 2, "GP": (b["trees"] + b["timexer"]) / 2}
    out["cases explained"] = len(i)
    for name, j in (("GDP", -2), ("prices", -1)):
        sd = float(np.nanstd(d["x"][m][:, -1, j]))
        g = d["x"][i][:, -1, j] / sd
        ok = np.isfinite(g)

        def slope(v, ok=ok, g=g):
            x, y = g[ok], v[ok]
            return hy.interval(lambda w: ((w @ (x * y)) / w.sum() - (w @ x) * (w @ y) / w.sum() ** 2) / ((w @ x**2) / w.sum() - ((w @ x) / w.sum()) ** 2), who[ok], year[ok])
        out[name] = {"s.d. of growth": sd, "share of the size of the eight parts": [float((np.abs(mean["GP"][:, j, h]) / np.abs(mean["GP"][..., h]).sum(1)).mean()) for h in range(cm.H)], "slope of the part, points for each s.d.": {k: [slope(b[k][:, j, h]) for h in range(cm.H)] for k in ("trees", "timexer")}}
    big = np.abs(mean["A"][:, :6]) >= 0.05
    same = np.sign(mean["A"][:, :6]) == np.sign(mean["GP"][:, :6])
    out["labor parts with the same sign in A and GP"] = {"all": same.mean((0, 1)).tolist(), "of 0.05 points or more in A": [float(same[..., h][big[..., h]].mean()) for h in range(cm.H)]}
    out["size of the parts over the net change, median"] = {k: np.median(np.abs(v).sum(1) / np.abs(v.sum(1)), 0).tolist() for k, v in mean.items()}
    (gdp.HERE / "macro.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    STORE.mkdir(exist_ok=True)
    {"run": lambda: run(sys.argv[2:]), "shapley": explain_all, "read": read}[sys.argv[1]]()
