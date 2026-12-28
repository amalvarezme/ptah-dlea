"""The forecaster of the text beside PSANH and its seven comparators, on the cells and with the tests of the sister paper.
Rule in the task log (L120), fixed before running.

psanh.py export SISTER [YEAR ...] [--only WHAT ...]   refits with GDP and prices (sister_macro.py) the forecasters that read several series, by the code of
                        the sister repository (read only); WHAT of psanh, rivals (LSTNet and ridge), boosting, local.  JOBS processes; a file on disk
                        is kept.  Then `join`, if every year is there
psanh.py join SISTER    sister.json of the cache oe1-r06: that of the first version with the refitted forecasts, at the same cells
psanh.py check SISTER YEAR   without GDP and prices, one fold of each (one seed): distance to the stored forecasts of the first version
psanh.py run             fourth-quarter origins again, by the model of the year of their first target
psanh.py read            writes psanh.json"""
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import sister_macro as sm

HERE = Path(__file__).resolve().parent
STORE = sm.CACHE / "multi-output-psanh"
OURS, PSANH, DRAWS = "Trees and transformer", "PSANH", 2000
VIEWS = {"one quarter": lambda e: e[0], "path": lambda e: e.mean()}
REFITTED = (PSANH, "Pooled LSTNet", "Pooled ridge", "Gradient boosting", "Local linear")
WHAT, YEARS = ("psanh", "rivals", "boosting", "local"), range(2012, 2026)


# ---------------------------------------------------------------- forecasts of the sister paper, refitted with GDP and prices

def origins(q, idx):
    return np.array([f"{q.d['keys'][k][0]}|{q.d['keys'][k][1]}" for k in idx])


def boosting(root, year, on=True):
    """Its pooled gradient boosting at the origins whose first target is in `year`, fitted as in the run that stored it."""
    with sm.fold(root, year, on) as q:
        ns, d = q.ns, q.d
        if q.pilot is None:  # the held-out folds: those of `families.fold`
            first = np.array([o + 1 for _, o in d["keys"]])
            tr, y_tr, ev = np.flatnonzero(first < 4 * year), ns.sz.labels(d, year)[0], np.flatnonzero((first >= 4 * year) & (first < 4 * year + 4))
            stats = ns.m.fit_stats(d, tr)
        else:
            tr, y_tr, ev, stats = (q.s[k] for k in ("tr", "y_tr", "ev", "stats"))
        p = q.F.predict_boosting(ns, d, ev, stats, q.F.fit_boosting(ns, d, tr, y_tr, stats))
        return {"key": origins(q, ev), "forecast": p, "base": d["base"][ev]}


def local(root, year, on=True):
    """Its local linear model, held-out years only: `mixed.evaluate` fits it on every origin with a target in `year`."""
    with sm.fold(root, year, on) as q:
        m, d = q.ns.m, q.d
        o = np.array([o for _, o in d["keys"]])
        due = o[:, None] + np.array(m.H)
        tr, ev = np.flatnonzero(o + 1 < 4 * year), np.flatnonzero(((due >= 4 * year) & (due < 4 * year + 4)).any(1))
        fit = sm.local_linear if on else (lambda m, *a: m.local_linear(*a))
        p = fit(m, d | {"y": np.where(due < 4 * year, d["y"], np.nan)}, tr, ev)
        keep = (o[ev] + 1) // 4 == year
        return {"key": origins(q, ev[keep]), "forecast": p[keep], "base": d["base"][ev[keep]]}


def one(root, what, year):
    """One refit on disk."""
    import adopted as ad
    import others as ot

    start = time.time()
    if what == "psanh":
        ad.export(root, year)
    elif what == "rivals":
        ot.export(root, year)
    else:
        file = STORE / f"{what}-{year}.npz"
        if file.exists():
            return
        sm.save(file, **(boosting if what == "boosting" else local)(root, year))
    print(f"{what} {year}: {time.time() - start:.0f} s", flush=True)


def export(root, years=YEARS, what=WHAT):
    import adopted as ad

    sm.parallel([(one, root, w, y) for w in what for y in years if w != "local" or y >= 2023])
    ad.traced()
    if not missing():
        join(root)


def missing():
    """Refits that `join` still lacks."""
    import adopted as ad

    files = [ad.STORE / f"{k}-{y}.npz" for k in ("model", "rivals") for y in YEARS] + [STORE / f"boosting-{y}.npz" for y in YEARS] + [STORE / f"local-{y}.npz" for y in YEARS if y >= 2023]
    return [f.name for f in files if not f.exists()]


def refitted():
    """{forecaster: {"economy|origin": levels}} of the refits on disk, each origin by the fold of its first target."""
    import adopted as ad

    out = {m: {} for m in REFITTED}
    for year in YEARS:
        a, b = (dict(np.load(ad.STORE / f"{k}-{year}.npz")) for k in ("model", "rivals"))
        keys, base = [f"{c}|{o}" for c, o in zip(a["economy"], a["end"])], a["base"][:, None]
        net, line = np.mean([a[f"forecast|{k}"] for k in ad.SEEDS], 0) + base, a["sarima path"]
        # half SARIMA where it forecasts: the held-out paper needs the four quarters, the pilot took each quarter it had
        use = np.isfinite(line).all(1, keepdims=True) if year >= 2023 else np.isfinite(line)
        add = {PSANH: np.where(use, (net + line) / 2, net), "Pooled LSTNet": np.mean([b[f"forecast|{k}"] for k in ad.SEEDS], 0) + base, "Pooled ridge": b["forecast|ridge"] + base}
        for m, v in add.items():
            out[m] |= dict(zip(keys, v))
        for what, m in (("boosting", "Gradient boosting"), ("local", "Local linear")):
            if what == "boosting" or year >= 2023:
                z = np.load(STORE / f"{what}-{year}.npz")
                out[m] |= dict(zip(z["key"].tolist(), z["forecast"] + z["base"][:, None]))
    return out


def replaced(old, new):
    """The stored forecasts of the first version with those of `new` at the same cells; what was absent stays absent."""
    out = json.loads(json.dumps(old))
    for m in REFITTED:
        for k in old["path"][m]:
            out["path"][m][k] = new[m][k].tolist()
        for k in old["one quarter"][m]:
            out["one quarter"][m][k] = float(new[m][k][0])
        for k, v in old["development"].get(m, {}).items():
            out["development"][m][k] = [x if x is None or not np.isfinite(x) else float(new[m][k][h]) for h, x in enumerate(v)]
        cells = [out["path"][m][k] for k in out["path"][m]] + [[out["one quarter"][m][k]] for k in out["one quarter"][m]]
        cells += [[x for x, y in zip(v, old["development"].get(m, {})[k]) if y is not None and np.isfinite(y)] for k, v in out["development"].get(m, {}).items()]
        assert all(np.isfinite(v).all() for v in cells), f"{m}: a cell of the first version has no forecast"
    return out


def join(root):
    old = sm.FIRST / "multi-output-psanh/sister.json"
    out = replaced(json.loads(old.read_text()), refitted())
    git = lambda p: subprocess.run(["git", "-C", str(p), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    out["source"] = {"workspace": git(root), "code": git(Path(root) / "implementations/unemployment-forecast")}
    STORE.mkdir(parents=True, exist_ok=True)
    (STORE / "sister.json").write_text(json.dumps(out))
    print("sister.json written", flush=True)


def check(root, year):
    """Without GDP and prices the refits of one fold must give the stored forecasts of the first version (one seed of each network)."""
    import adopted as ad
    import others as ot

    old, seed = json.loads((sm.FIRST / "multi-output-psanh/sister.json").read_text()), ad.SEEDS[:1]
    for what in WHAT:
        start = time.time()
        if what in ("psanh", "rivals"):
            got = ad.fit(root, year, False, seed, parts=False) if what == "psanh" else ot.fit(root, year, False, seed)
            z = np.load(sm.FIRST / "multi-output-adopted" / f"{'model' if what == 'psanh' else 'rivals'}-{year}.npz")
            off = {k: float(np.abs(got[k] - z[k]).max()) for k in got if k.startswith("forecast|")}
        elif what == "local" and year < 2023:
            continue
        else:
            got = (boosting if what == "boosting" else local)(root, year, False)
            m = "Gradient boosting" if what == "boosting" else "Local linear"
            new = dict(zip(got["key"].tolist(), got["forecast"] + got["base"][:, None]))
            cells = [(new[k][h], v) for k, f in old["path" if year >= 2023 else "development"][m].items() if k in new for h, v in enumerate(f) if v is not None and np.isfinite(v)]
            if year >= 2023:
                cells += [(new[k][0], v) for k, v in old["one quarter"][m].items() if k in new]
            a = np.array(cells)
            off = {"cells": len(a), "forecast": float(np.abs(a[:, 0] - a[:, 1]).max())}
        print(what, year, f"{time.time() - start:.0f} s, largest distance", off, flush=True)


def arguments(args):
    """SISTER [YEAR ...] [--only WHAT ...]"""
    root, rest = args[0], args[1:]
    at = rest.index("--only") if "--only" in rest else len(rest)
    what = tuple(rest[at + 1:]) or WHAT
    assert set(what) <= set(WHAT), f"--only takes {WHAT}"
    return root, [int(y) for y in rest[:at]] or YEARS, what


# ---------------------------------------------------------------- our forecaster with the cut of the sister paper

def last_quarter(year):
    """Trees and transformer (mean of its seeds) fitted before `year`, at the fourth-quarter origins of the year before."""
    import common as cm
    import gdp
    import nets
    import tables
    import torch

    torch.set_num_threads(1)
    d = cm.load()
    idx = np.flatnonzero(d["end"] == 4 * year - 1)
    trees = tables.fit_predict("trees", True, d, cm.fold(d, year)["train"], idx)
    z = gdp.take(d, idx)
    return idx, trees, np.mean([gdp.apply(gdp.net(d, year, s), z) for s in nets.SEEDS], 0)


def run():
    from joblib import Parallel, delayed

    got = Parallel(12)(delayed(last_quarter)(y) for y in range(2012, 2026))
    STORE.mkdir(parents=True, exist_ok=True)
    np.savez(STORE / "last-quarter.npz", idx=np.concatenate([g[0] for g in got]), trees=np.concatenate([g[1] for g in got]), timexer=np.concatenate([g[2] for g in got]))


def ours():
    """{"economy|origin": levels} with the cut of the sister paper and as stored, and the outcomes of our panel."""
    import common as cm
    import score as sc

    d, p = cm.load(), sc.predictions(cm.CACHE / "multi-output")
    stored = (p["trees/x"] + p["timexer/x"]) / 2
    z, same = np.load(STORE / "last-quarter.npz"), stored.copy()
    same[z["idx"]] = (z["trees"] + z["timexer"]) / 2
    last = d["x"][:, -1, :1]
    keys = [f"{d['names'][c]}|{e}" for c, e in zip(d["country"], d["end"])]
    table = lambda v: dict(zip(keys, v + last))  # noqa: E731
    return table(same), table(stored), table(d["y"])


# ---------------------------------------------------------------- the tests of the sister paper

def economies(diff):
    """Mean of each economy from {"economy|origin": value}, in alphabetical order."""
    acc = defaultdict(list)
    for k, v in diff.items():
        acc[k.split("|")[0]].append(v)
    return np.array([np.mean(acc[c]) for c in sorted(acc)])


def resampled(diff, unit):
    """95% interval of the mean difference that resamples whole economies (0) or whole origins (1)."""
    acc = defaultdict(list)
    for k, v in diff.items():
        acc[k.split("|")[unit]].append(v)
    s, n = np.array([[sum(v), len(v)] for _, v in sorted(acc.items())]).T
    i = np.random.default_rng(0).integers(0, len(s), (DRAWS, len(s)))
    return np.quantile(s[i].sum(1) / n[i].sum(1), [.025, .975]).tolist()


def holm(p):
    """Holm's corrected values, in the order given."""
    p, out, top = np.asarray(p, float), np.empty(len(p)), 0.
    for r, i in enumerate(np.argsort(p)):
        top = max(top, min(1., (len(p) - r) * p[i]))
        out[i] = top
    return out.tolist()


def against(errors, name):
    """Every forecaster against `name`, on the cells that both forecast."""
    from scipy import stats

    out = {}
    for m in errors:
        if m != name:
            diff = {k: errors[name][k] - errors[m][k] for k in sorted(set(errors[name]) & set(errors[m]))}
            x = economies(diff)
            out[m] = {"cells": len(diff), "difference": float(np.mean(list(diff.values()))), "economies resampled": resampled(diff, 0), "quarters resampled": resampled(diff, 1),
                      "lower in": int((x < 0).sum()), "wilcoxon": float(stats.wilcoxon(x).pvalue), "t": float(stats.ttest_1samp(x, 0).pvalue)}
    for test in ("wilcoxon", "t"):
        for m, p in zip(out, holm([v[test] for v in out.values()])):
            out[m][test + " holm"] = p
    return out


def ranks(errors):
    from scipy import stats

    keys = sorted(set.intersection(*[set(e) for e in errors.values()]))
    X = np.array([economies({k: e[k] for k in keys}) for e in errors.values()]).T
    r = np.apply_along_axis(stats.rankdata, 1, X)
    return {"cells": len(keys), "friedman": float(stats.friedmanchisquare(*X.T).pvalue), "mean rank": dict(zip(errors, r.mean(0).tolist()))}


def view(errors, names):
    e = {m: errors[m] for m in names}
    return {"mae": {m: float(np.mean(list(v.values()))) for m, v in e.items()}, "cells": {m: len(v) for m, v in e.items()}, **ranks(e), "against " + names[0]: against(e, names[0])}


def complete(f, y):
    f = np.array([np.nan if v is None else v for v in f], float)
    return np.abs(f - np.array(y, float))


def read(mine=None, file="psanh.json"):
    """`mine` gives the levels of another forecaster as `ours` does."""
    s = json.loads((STORE / "sister.json").read_text())
    same, stored, seen = (mine or ours)()
    y = s["outcomes"]
    out = {"sister": s["source"] | {"sha256 of the export": hashlib.sha256((STORE / "sister.json").read_bytes()).hexdigest()}}
    gap = [abs(a - b) for k, v in y.items() for a, b in zip(v, seen[k]) if np.isfinite(a)]
    out["largest distance between the outcomes of both papers"] = max(gap)
    out["held-out cells"] = len(gap)
    full = [k for k, v in y.items() if np.isfinite(np.array(v, float)).all()]
    one = {m: {k: abs(v - y[k][0]) for k, v in f.items() if k in y and np.isfinite(y[k][0])} for m, f in s["one quarter"].items()}
    path = {m: {k: complete(f[k], y[k]) for k in full if k in f and np.isfinite(np.array(f[k], float)).all()} for m, f in s["path"].items()}
    for name, mine in (("same cut", same), ("as stored", stored)):
        e1 = {OURS: {k: float(complete(mine[k], y[k])[0]) for k in one[PSANH]}, **one}
        ep = {OURS: {k: complete(mine[k], y[k]) for k in full}, **path}
        whole = {m: {k: float(v.mean()) for k, v in e.items()} for m, e in ep.items()}
        out[name] = {"one quarter": view(e1, [OURS, *one]), "path": view(whole, [OURS, *path]) | {"by horizon": {m: np.mean(list(e.values()), 0).tolist() for m, e in ep.items()}}}
        if name == "same cut":
            half = {m: {k: float(np.abs((mine[k] + np.array(s["path"][PSANH][k])) / 2 - y[k]).mean()) for k in full} if m == "mean of both" else whole[m] for m in ("mean of both", OURS, PSANH)}
            out["mean of the forecaster and PSANH, path, after seeing the table"] = {m: float(np.mean(list(v.values()))) for m, v in half.items()}
            region = {}
            for c, a, b in zip(sorted({k.split("|")[0] for k in full}), economies(whole[OURS]), economies(whole[PSANH])):
                region[c] = [float(a), float(b)]
            out["path by economy, forecaster and PSANH"] = region
    out["published there"] = {"one quarter": view(one, [PSANH, *[m for m in one if m != PSANH]]), "path": view({m: {k: float(v.mean()) for k, v in e.items()} for m, e in path.items()}, [PSANH, *[m for m in path if m != PSANH]])}
    dev, yd = s["development"], s["development outcomes"]
    ok = lambda f, k: k in f and k in same and np.isfinite(complete(f[k], yd[k])).all()  # noqa: E731
    keys = [k for k in yd if all(ok(f, k) for m, f in dev.items())]
    e = {OURS: {k: complete(same[k], yd[k]) for k in keys}, **{m: {k: complete(f[k], yd[k]) for k in keys} for m, f in dev.items()}}
    out["development, targets 2012-2022"] = {"origins": len(keys), "by horizon": {m: np.mean(list(v.values()), 0).tolist() for m, v in e.items()}, "path": {m: float(np.mean(list(v.values()))) for m, v in e.items()},
                                            "forecaster minus": {m: [float(np.mean([e[OURS][k].mean() - e[m][k].mean() for k in keys])), *resampled({k: float(e[OURS][k].mean() - e[m][k].mean()) for k in keys}, 0)] for m in dev}}
    (HERE / file).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    {"export": lambda: export(*arguments(sys.argv[2:])), "join": lambda: join(sys.argv[2]), "check": lambda: check(sys.argv[2], int(sys.argv[3])),
     "run": run, "read": read}[sys.argv[1]]()
