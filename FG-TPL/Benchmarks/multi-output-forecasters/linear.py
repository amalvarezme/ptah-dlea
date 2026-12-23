"""Does a linear forecaster hold the relations that the trees and the transformer share?  Rule in the task log (L104).

linear.py run [YEAR ...]     exact nested values of a ridge on the features of the trees, in the readings of robust.py; one file for each year
linear.py read               writes linear.json          PYTHONPATH=../../../src"""
import json
import sys
import warnings
from pathlib import Path

import common as cm
import numpy as np
import quarters as qu
import quarters_read as qr
import robust as rb
import robust_read as rr
import tables

HERE, STORE, NAME = Path(__file__).resolve().parent, cm.CACHE / "multi-output-linear", "linear"
READINGS = ("stored", *rb.DRAWS, "near", "quarters")


def penalty(d, year):
    """The penalty of tables.run: least error on the targets of the year before."""
    p = cm.fold(d, year)
    va, yv = p["valid"]
    return min(tables.PENALTIES, key=lambda q: np.nanmean(np.abs(tables.fit_predict("ridge", True, d, p["inner"], va, q) - yv[va])))


def model(d, part, lam):
    """The ridge of tables.fit_predict, fitted once: a function of the windows."""
    tr, y = part
    s = cm.scales(d, tr, y)
    a, stats = tables.features(d, tr, None, True, s)
    t, fits = y[tr] / s[d["country"][tr]][:, None], []
    for h in range(cm.H):
        ok = ~np.isnan(t[:, h])
        u, w = np.nan_to_num(a[ok]), np.clip(t[ok, h], -4, 4)
        m, sd = u.mean(0), u.std(0) + 1e-6
        u = (u - m) / sd
        fits.append((m, sd, np.linalg.solve(u.T @ u + lam * np.eye(u.shape[1]), u.T @ (w - w.mean())), w.mean()))

    def f(z):
        v = np.nan_to_num(tables.features(z, np.arange(len(z["end"])), stats, True, s)[0])
        return np.column_stack([(v - m) / sd @ b + c for m, sd, b, c in fits]) * s[z["country"]][:, None]
    return f


def run(year):
    warnings.filterwarnings("ignore")
    file = STORE / f"{year}.npz"
    if file.exists():
        return
    d = cm.load()
    d["atoms"] = qu.atoms(d["x"])
    lam = penalty(d, year)
    f, out = model(d, cm.fold(d, year)["train"], lam), {"penalty": np.array([lam])}
    for reading, idx, fill in rb.readings(d, year):
        got = [rb.parts(f, d, i, fill(i)) for i in idx]
        out[f"{reading}_idx"] = idx
        for key, v in zip(("owen", "base", "forecast"), zip(*got)):
            out[f"{reading}_{NAME}_{key}"] = np.stack(v)
    np.savez(file, **out)
    print(file.name, lam, flush=True)


def load():
    f = [np.load(STORE / f"{y}.npz") for y in qu.YEARS]
    return {k: np.concatenate([a[k] for a in f]) for k in f[0].files}


def sign(b):
    """Sign of a slope at each horizon where its interval leaves zero out."""
    return [int(np.sign(lo)) if lo * hi > 0 else 0 for lo, hi in b["both"]]


def main():
    d, s, v = cm.load(), load(), json.loads((HERE / "robust.json").read_text())
    firm, out = v["verdict"]["survive both"], {}
    for name in READINGS:
        idx, z, t = rr.reading(s, name, d, (NAME,))
        co, year, t = d["country"][idx], d["end"][idx] // 4, t[NAME]
        out[name] = {"cases": len(idx), "relations": {p: {x: rr.slopes(z[k][:, j], t["owen"][:, j, k], co, year) for j, x in enumerate(rr.V)} for k, p in enumerate(rr.P)},
                     "level and last-year change together": rr.joint(z[0][:, 0], z[1][:, 0], t["forecast"], co, year)}
        if name == "quarters":
            out[name]["the same within economies, unit of the panel"] = rr.inner(z[0][:, 0], z[1][:, 0], t["forecast"], co, year)
            out[name]["three rates together, last year"] = rr.slopes(z[1][:, 0], t["owen"][:, rr.RATES, 1].sum(1), co, year)
    want = lambda p, x, h: int(np.sign(v["readings"]["stored"]["relations"][p][x]["trees"]["value"][h - 1]))
    held = {p: {x: {h: [n for n in READINGS if sign(out[n]["relations"][p][x])[h - 1] == want(p, x, h)] for h in hs} for x, hs in r.items()} for p, r in firm.items()}
    every = {p: {x: [h for h, n in r.items() if len(n) == len(READINGS)] for x, r in q.items()} for p, q in held.items()}
    count = {p: [sum(map(len, every[p].values())), sum(map(len, firm[p].values()))] for p in firm}
    idx = s["stored_idx"]
    gap = float(np.abs(s[f"stored_{NAME}_owen"].sum((1, 2)) + s[f"stored_{NAME}_base"] - s[f"stored_{NAME}_forecast"]).max())
    res = {"penalty by year": dict(zip(map(str, qu.YEARS), s["penalty"].tolist())), "largest gap of the sum": gap, "third-quarter cases": len(idx),
           "firm relations clear with the same sign in every reading, of the firm ones": count, "by relation": every, "readings that hold each": held, "accuracy": qr.accuracy(d, ("ridge/x", "ridge/u")), "readings": out}
    (HERE / "linear.json").write_text(json.dumps(res, indent=1) + "\n")
    show = lambda r: " ".join("%+.2f [%.2f, %.2f]" % (a, *b) for a, b in zip(r["value"], r["both"]))
    print("gap", gap, "firm held", count, every)
    for n, r in res["accuracy"].items():
        print(n, {k: v for k, v in r["mae by horizon and path"].items()}, {b: r["minus"][b] for b in ("ridge/x", "sarima")})
    for n in ("stored", "quarters"):
        for k, r in out[n]["level and last-year change together"].items():
            print(n, k, show(r))
    for k, r in out["quarters"]["the same within economies, unit of the panel"].items():
        print("within", k, show(r))


if __name__ == "__main__":
    from joblib import Parallel, delayed

    if sys.argv[1] == "read":
        main()
    else:
        STORE.mkdir(exist_ok=True)
        Parallel(12)(delayed(run)(y) for y in [int(q) for q in sys.argv[2:]] or qu.YEARS)
