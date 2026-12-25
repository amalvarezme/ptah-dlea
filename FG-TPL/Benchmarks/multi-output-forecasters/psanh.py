"""The forecaster of the text beside PSANH and its seven comparators, on the cells and with the tests of the sister paper.
Rule in the task log (L120), fixed before running.

psanh.py export SISTER   in the environment of the sister repository (read only): its stored forecasts, in the cache
psanh.py run             fourth-quarter origins again, by the model of the year of their first target
psanh.py read            writes psanh.json"""
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
STORE = Path(__file__).resolve().parents[5] / ".papersmith/cache/oe1-r05/multi-output-psanh"
OURS, PSANH, DRAWS = "Trees and transformer", "PSANH", 2000
VIEWS = {"one quarter": lambda e: e[0], "path": lambda e: e.mean()}
PILOT = {"SARIMA": "SARIMA", "Persistence": "Persistence", "Ridge": "Pooled ridge", "LSTNet": "Pooled LSTNet", "Local linear": "Local linear", "Seasonal naive": "Seasonal naive", "Gradient boosting": "Gradient boosting"}


# ---------------------------------------------------------------- forecasts of the sister paper, as stored there

def export(root):
    """{forecaster: {"economy|origin": levels}} of the held-out years and of the development folds, with their outcomes."""
    root = Path(root)
    code = root / "implementations/unemployment-forecast"
    sys.path.insert(0, str(code / "src"))
    from Unemployment_Forecast import adopted as A
    from Unemployment_Forecast import combined as B
    from Unemployment_Forecast import comparison as C
    from Unemployment_Forecast import heldout as H

    paths, _ = C.paths()
    one = defaultdict(dict)
    for model, name in C.STORED.items():
        one[name] = {(c, o): f for (c, o, h), (f, _) in H.forecasts("comparators.csv", model).items() if h == 1}
    for y in H.FOLDS:
        pred, scored = C.new_forecasts(y)
        for m, by in pred.items():
            one[m].update({k: v[1] for k, v in by.items() if (*k, 1) in scored})
    for f in map(B.load, H.FOLDS):  # the final version of that paper refits these two with the cut by origin
        for m in ("LSTNet", "Ridge"):
            one[m] = {**{k: v for k, v in one[m].items() if k not in f["keys"]}, **{k: float(v[0]) for k, v in zip(f["keys"], f[m])}}
            paths[m] = {**paths[m], **{k: v for k, v in zip(f["keys"], f[m]) if k in paths[m]}}
    held = A.heldout_paths(A.PSANH)
    key = lambda k: f"{k[0]}|{k[1]}"  # noqa: E731
    names = [m for m in C.RANKED if m != C.PSANH]
    out = {"outcomes": {key(k): y.tolist() for k, (_, y) in held.items()},
           "path": {PSANH: {key(k): f.tolist() for k, (f, _) in held.items()}, **{PILOT[m]: {key(k): f.tolist() for k, f in paths[m].items()} for m in names}},
           "one quarter": {PSANH: {key(k): float(f[0]) for k, (f, _) in held.items()}, **{PILOT[m]: {key(k): float(f) for k, f in one[m].items()} for m in names}}}
    dev, runs = {PSANH: {}}, root / "datasets/path-pilot/runs"
    seen = {}
    for (c, o), (f, y) in A.pilot_paths(A.PSANH).items():
        if 4 * 2012 <= o + 1 < 4 * 2023:
            dev[PSANH][key((c, o))], seen[key((c, o))] = f.tolist(), y.tolist()
    for path in [*sorted(runs.glob("comparators-20*.csv")), *sorted(runs.glob("lstnet-20*.csv"))]:
        for r in csv.DictReader(open(path)):
            if r["model"] in PILOT and r["pred"] not in ("", "nan"):
                dev.setdefault(PILOT[r["model"]], {}).setdefault(key((r["country"], r["origin"])), {}).setdefault(int(r["h"]), []).append(float(r["pred"]))
    for m in dev:
        if m != PSANH:
            dev[m] = {k: [float(np.mean(v[h])) if h in v else None for h in (1, 2, 3, 4)] for k, v in dev[m].items()}
    out["development"], out["development outcomes"] = dev, seen
    git = lambda p: subprocess.run(["git", "-C", str(p), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    out["source"] = {"workspace": git(root), "code": git(code)}
    STORE.mkdir(exist_ok=True)
    (STORE / "sister.json").write_text(json.dumps(out))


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
    {"export": lambda: export(sys.argv[2]), "run": run, "read": read}[sys.argv[1]]()
