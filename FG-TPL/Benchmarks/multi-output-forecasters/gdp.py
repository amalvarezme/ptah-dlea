"""Is real GDP growth worth a seventh input of the forecaster?  Rule in the task log (L117), fixed before running.

gdp.py download          quarterly real GDP of Eurostat and of the World Bank, in the cache
gdp.py run ARM [ARM...]  forecasts of trees, transformer and ridge: A none, B GDP, C GDP one quarter late, D1 D2 GDP of another economy
gdp.py shapley           exact values of the seven groups in arm B, third-quarter origins
gdp.py read              writes gdp.json"""
import itertools
import json
import math
import os
import sys
import urllib.request
import warnings
from pathlib import Path
from urllib.parse import urlencode

os.environ.setdefault("OMP_NUM_THREADS", "1")
import common as cm
import hybrid as hy
import nets
import numpy as np
import score as sc
import tables
import torch
from joblib import Parallel, delayed

HERE, STORE, JOBS = Path(__file__).resolve().parent, cm.CACHE / "multi-output-gdp", 12
GEO = dict(zip("AUT BEL CHE CYP CZE DEU FIN GRC HUN ITA LTU NLD NOR POL PRT ROU SVN SWE TUR SRB MNE MKD".split(), "AT BE CH CY CZ DE FI EL HU IT LT NL NO PL PT RO SI SE TR RS ME MK".split()))
LATIN, INDICATOR, UNITS, SEASON = ("COL", "CHL", "MEX", "PER", "URY", "DOM"), "NYGDPMKTPSAKD", ("CLV_I10", "CLV_I15", "CLV_I20"), ("NSA", "SCA", "SA")
YEARS, PLAYERS = [*cm.DEV, *cm.TEST], 7
quarter = lambda t: int(t.replace("-", "")[:4]) * 4 + int(t[-1]) - 1  # noqa: E731


def download():
    raw = STORE / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    urls = {c: "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/namq_10_gdp?" + urlencode([("format", "JSON"), ("na_item", "B1GQ"), ("geo", g), *(("s_adj", a) for a in SEASON), *(("unit", u) for u in UNITS), ("sinceTimePeriod", "1997-Q1")]) for c, g in GEO.items()}
    urls["worldbank"] = f"https://api.worldbank.org/v2/country/{';'.join(LATIN)}/indicator/{INDICATOR}?source=15&format=json&per_page=5000&date=1997Q1:2026Q3"
    for name, url in urls.items():
        if not (raw / f"{name}.json").exists():
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=60) as r:
                (raw / f"{name}.json").write_bytes(r.read())


def eurostat(j):
    """The first adjustment with data, and its unit with most quarters: {quarter: level}."""
    index = {k: j["dimension"][k]["category"]["index"] for k in j["id"]}

    def cell(**at):
        i = 0
        for k, n in zip(j["id"], j["size"]):
            i = i * n + (index[k][at[k]] if k in at else 0)
        return j["value"].get(str(i))
    for a in SEASON:
        got = [{quarter(t): v for t in index["time"] if (v := cell(s_adj=a, unit=u, time=t)) is not None} for u in UNITS if a in index["s_adj"] and u in index["unit"]]
        if any(got):
            return max(got, key=len)
    return {}


def growth(level):
    """Four-quarter growth, 100 times the difference of logarithms."""
    return {q: 100 * math.log(v / level[q - 4]) for q, v in level.items() if q - 4 in level}


def series():
    out = {c: eurostat(json.loads((STORE / f"raw/{c}.json").read_text())) for c in GEO}
    for r in json.loads((STORE / "raw/worldbank.json").read_text())[1]:
        if r["value"] is not None:
            out.setdefault(r["country"]["id"], {})[quarter(r["date"])] = r["value"]
    return {c: growth(v) for c, v in out.items() if v}


def swap(names, seed):
    """Each economy takes the series of another: a permutation without fixed points."""
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(len(names))
        if (p != np.arange(len(names))).all():
            return {a: names[k] for a, k in zip(names, p)}


def add(d, s, lag=0, take=None):
    """The samples with the growth of the quarter `lag` before each quarter of the window as last channel."""
    take = take or {}
    z = np.array([[s.get(take.get(d["names"][c], d["names"][c]), {}).get(e - cm.L + 1 + t - lag, np.nan) for t in range(cm.L)] for c, e in zip(d["country"], d["end"])])
    return d | {"x": np.concatenate([d["x"], z[..., None]], 2)}


def data(arm):
    d = cm.load()
    if arm == "A":
        return d
    s = series()
    return add(d, s, lag=int(arm == "C"), take=swap(sorted(s), int(arm[1:])) if arm[0] == "D" else None)


def net(d, year, seed):
    p = cm.fold(d, year)
    chosen = nets.train(d, "timexer", "x", seed, p["inner"], p["valid"], nets.EPOCHS)[1]
    model, _, stats, s = nets.train(d, "timexer", "x", seed, p["train"], None, chosen)
    model.eval()
    return model, stats, s


def apply(fit, z):
    """Forecasts of a fitted net for the samples z."""
    model, stats, s = fit
    with torch.no_grad():
        return model(*nets.tensors(z, np.arange(len(z["end"])), stats, True)[0])[:, 0].numpy() * s[z["country"]][:, None]


def take(d, idx):
    return {k: d[k][idx] for k in ("x", "brk", "end", "country", "region")} | {"names": d["names"], "regions": d["regions"]}


def job(arm, kind, year, seed=0):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    d = data(arm)
    p = cm.fold(d, year)
    idx = p["test"][0]
    if kind == "timexer":
        return kind, seed, idx, apply(net(d, year, seed), take(d, idx))
    lam = None
    if kind == "ridge":
        va, yv = p["valid"]
        lam = min(tables.PENALTIES, key=lambda q: np.nanmean(np.abs(tables.fit_predict(kind, True, d, p["inner"], va, q) - yv[va])))
    return kind, 0, idx, tables.fit_predict(kind, True, d, p["train"], idx, lam)


def run(arms):
    n = len(cm.load()["y"])
    for arm in arms:
        jobs = [("timexer", y, s) for y in YEARS[::-1] for s in nets.SEEDS] + [(k, y) for y in YEARS for k in ("trees", "ridge")]
        out = {k: np.full((3 if k == "timexer" else 1, n, cm.H), np.nan) for k in ("timexer", "trees", "ridge")}
        for kind, seed, idx, p in Parallel(JOBS)(delayed(job)(arm, *j) for j in jobs):
            out[kind][seed, idx] = p
        np.savez(STORE / f"{arm}.npz", **{k: v.mean(0) for k, v in out.items()})
        print(arm, "done", flush=True)


SETS = np.array(list(itertools.product((0, 1), repeat=PLAYERS)), bool)


def mixed(d, case, back):
    """The windows of one case with every set of the seven groups kept and the rest taken from each past origin."""
    owner = np.append(np.repeat(np.arange(len(cm.GROUPS)), [len(v) for v in cm.GROUPS.values()]), PLAYERS - 1)
    z = take(d, np.full(len(SETS) * len(back), case))
    z["x"] = np.where(np.repeat(SETS[:, owner], len(back), 0)[:, None], d["x"][case], np.tile(d["x"][back], (len(SETS), 1, 1)))
    return z


def shapley(v):
    """Exact Shapley values [groups, horizons] from the value of every set [sets, horizons]."""
    at, out = {tuple(s): k for k, s in enumerate(SETS.tolist())}, np.zeros((PLAYERS, v.shape[1]))
    for s, k in at.items():
        for j in np.flatnonzero(~np.array(s)):
            n = sum(s)
            out[j] += math.factorial(n) * math.factorial(PLAYERS - 1 - n) / math.factorial(PLAYERS) * (v[at[(*s[:j], True, *s[j + 1:])]] - v[k])
    return out


def explain(year, member):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    d = data("B")
    train, y = cm.fold(d, year)["train"]
    cases = np.flatnonzero((d["end"] // 4 == year) & (d["end"] % 4 == 2))
    pool = train[(d["end"][train] % 4 == 2) & np.isfinite(d["x"][train][:, -1, -1])]
    back = np.random.default_rng(year).choice(pool, 16, replace=False)
    z = [mixed(d, i, back) for i in cases]
    z = z[0] | {k: np.concatenate([q[k] for q in z]) for k in ("x", "brk", "end", "country", "region")}
    if member == "trees":
        v = tables.fit_predict("trees", True, d, (train, y), np.arange(len(z["end"])), at=z)
    else:
        v = np.mean([apply(net(d, year, s), z) for s in nets.SEEDS], 0)
    return cases, np.array([shapley(q) for q in v.reshape(len(cases), len(SETS), len(back), cm.H).mean(2)])


def read():
    d, f, out = data("B"), {a: np.load(STORE / f"{a}.npz") for a in ("A", "B", "C", "D1", "D2")}, {}
    stored = sc.predictions(cm.CACHE / "multi-output")
    m = np.isin(d["end"] // 4, YEARS)
    out["largest distance of arm A to the stored forecasts"] = {k: float(np.nanmax(np.abs(f["A"][k] - stored[f"{k}/x"])[m])) for k in ("trees", "timexer", "ridge")}
    out["share of windows with GDP at the origin"] = float(np.isfinite(d["x"][m][:, -1, -1]).mean())
    p = {f"{n} {a}": (v["trees"] + v["timexer"]) / 2 if n == "mean" else v[n] for a, v in f.items() for n in ("mean", "trees", "timexer", "ridge")}
    calm = [y for y in cm.DEV if y not in (2020, 2021)]
    for name, ys in (("2012-2021", cm.DEV), ("2022-2025", cm.TEST), ("2012-2019", calm), ("2020-2021", (2020, 2021))):
        t, err, n = sc.table(p, d, ys)
        out[name] = {"origins": n, "mae": {k: np.round(v["mae"], 4).tolist() for k, v in t.items()}, "minus A": {k: {h: sc.interval(e[:, j] - err[k.split()[0] + " A"][:, j]) for h, j in (("one", 0), ("four", 3), ("path", 4))} for k, e in err.items() if not k.endswith(" A")}}
        q = np.isin(d["end"] // 4, [*ys])
        z = (np.abs(p["mean B"] - d["y"]) - np.abs(p["mean A"] - d["y"]))[q]
        ok = np.isfinite(z).all(1)
        out[name]["mean B minus A, economies and years"] = hy.interval(lambda w: (w @ z[ok].mean(1)) / w.sum(), d["country"][q][ok], d["end"][q][ok] // 4)
    e = np.load(STORE / "shapley.npz")
    i, sd = e["idx"], np.nanstd(d["x"][m][:, -1, -1])
    g = d["x"][i][:, -1, -1] / sd
    ok = np.isfinite(g)
    slope = lambda v: hy.interval(lambda w: ((w @ (g[ok] * v[ok])) / w.sum() - (w @ g[ok]) * (w @ v[ok]) / w.sum() ** 2) / ((w @ g[ok] ** 2) / w.sum() - ((w @ g[ok]) / w.sum()) ** 2), d["country"][i][ok], d["end"][i][ok] // 4)  # noqa: E731
    out["GDP part"] = {k: {"slope on growth, points for each s.d.": [slope(e[k][:, -1, h]) for h in range(cm.H)], "share of the size of the seven parts": [float((np.abs(e[k][:, -1, h]) / np.abs(e[k][..., h]).sum(1)).mean()) for h in range(cm.H)]} for k in ("trees", "timexer")}
    out["GDP part"]["cases"], out["GDP part"]["s.d. of growth"] = int(ok.sum()), float(sd)
    (HERE / "gdp.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    STORE.mkdir(exist_ok=True)
    if sys.argv[1] == "download":
        download()
    elif sys.argv[1] == "run":
        run(sys.argv[2:])
    elif sys.argv[1] == "shapley":
        got = Parallel(JOBS)(delayed(explain)(y, k) for k in ("timexer", "trees") for y in YEARS)
        n = len(YEARS)
        np.savez(STORE / "shapley.npz", idx=np.concatenate([c for c, _ in got[:n]]), timexer=np.concatenate([v for _, v in got[:n]]), trees=np.concatenate([v for _, v in got[n:]]))
    else:
        read()
