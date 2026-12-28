"""PTAH beside each of its two members alone, on the held-out cells of the sister paper, with the cut of `wide.py`.  Rule of L186, fixed before running.

PYTHONPATH=../../../src:. python members.py     writes members.json"""
import json
from pathlib import Path

import common as cm
import inputs as ip
import numpy as np
import psanh as ps
import wide as wd

HERE = Path(__file__).resolve().parent
FIRST = cm.CACHE.parent / "oe1-r05/multi-output-inputs-equal/D.npz"  # forecasts of the first version, read only


def distance(new, old):
    """Largest difference between the forecasts of two stores; infinite when one has a forecast that the other lacks."""
    return max(float(np.where(np.isnan(new[k]) & np.isnan(old[k]), 0, np.nan_to_num(np.abs(new[k] - old[k]), nan=np.inf)).max()) for k in ("trees", "timexer", "ridge"))


def levels(arm="D"):
    """{"PTAH", "trees", "transformer": {"economy|origin": levels}}; the origins of the fourth quarter use the model of the year of their first target."""
    d, f, z = cm.load(), np.load(ip.FORECASTS / f"{arm}.npz"), np.load(wd.STORE / f"{arm}-last-quarter.npz")
    out, keys = {}, [f"{d['names'][c]}|{e}" for c, e in zip(d["country"], d["end"])]
    for name, key in (("trees", "trees"), ("transformer", "timexer")):
        p = f[key].copy()
        p[z["idx"]] = z[key]
        out[name] = p + d["x"][:, -1, :1]
    return {m: dict(zip(keys, v)) for m, v in {"PTAH": (out["trees"] + out["transformer"]) / 2, **out}.items()}


def compared(f, y):
    """Mean absolute error of the three, and PTAH minus each member with whole economies or whole origins resampled."""
    out = {}
    for view, reduce in (("one quarter", lambda e: e[0]), ("path", np.mean)):
        keys = [k for k, v in y.items() if np.isfinite(np.array(v, float)[:1 if view == "one quarter" else 4]).all()]
        e = {m: {k: float(reduce(ps.complete(v[k], y[k]))) for k in keys} for m, v in f.items()}
        less = {m: {k: e["PTAH"][k] - e[m][k] for k in keys} for m in e if m != "PTAH"}
        steps = {"along the path": {m: np.mean([ps.complete(v[k], y[k]) for k in keys], 0).tolist() for m, v in f.items()}} if view == "path" else {}
        out[view] = {"cells": len(keys), "mae": {m: float(np.mean(list(v.values()))) for m, v in e.items()},
                     "PTAH minus": {m: {"value": float(np.mean(list(v.values()))), "economies": ps.resampled(v, 0), "quarters": ps.resampled(v, 1), "lower in": int((ps.economies(v) < 0).sum())} for m, v in less.items()}} | steps
    return out


if __name__ == "__main__":
    gap = distance(np.load(ip.FORECASTS / "W.npz"), np.load(FIRST))
    assert gap < 1e-6, f"arm W does not repeat the forecasts of the first version: {gap}"
    out = compared(levels(), json.loads((ps.STORE / "sister.json").read_text())["outcomes"])
    (HERE / "members.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
