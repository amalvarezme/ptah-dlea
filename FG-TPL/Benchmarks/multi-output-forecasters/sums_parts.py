"""Do three exact sums of similar error give the same reasons?  Fixed in the task log (L31).   PYTHONPATH=../../../src python sums_parts.py"""
import json
import warnings
from pathlib import Path

import additive as ad
import common as cm
import exact
import exact_read
import numpy as np
import tables
from sums import gam_model

V = list(cm.GROUPS)


def one(kind, year):
    warnings.filterwarnings("ignore")
    d = cm.load()
    p, back = cm.fold(d, year), exact.background(d, year)
    idx = p["test"][0]
    if kind == "ridge":
        va, yv = p["valid"]
        penalty = min(tables.PENALTIES, key=lambda q: np.nanmean(np.abs(tables.fit_predict("ridge", True, d, p["inner"], va, q) - yv[va])))
        run = lambda at, i: tables.fit_predict("ridge", True, d, p["train"], i, penalty, at)
    else:
        run = gam_model(d, p["train"])
    f, parts, base = np.empty((len(idx), cm.H)), np.empty((len(idx), len(V), cm.H)), np.empty((len(idx), cm.H))
    for q in np.unique(d["end"][idx] % 4):
        m = d["end"][idx] % 4 == q
        f[m], parts[m], base[m] = ad.explain(run, d, idx[m], back[q])
    return idx, f, parts, base


if __name__ == "__main__":
    from joblib import Parallel, delayed

    d, e, total = cm.load(), exact.load(), exact.load(("tabicl", "timexer"))
    at, res = {i: k for k, i in enumerate(e["idx"])}, {"largest_gap": {}}
    phi, base = {"trees": e["phi"]}, {"trees": e["base"]}
    for kind in ("ridge", "gam"):
        a, b, gap = np.empty_like(e["phi"]), np.empty_like(e["base"]), 0
        for idx, f, parts, bs in Parallel(8)(delayed(one)(kind, y) for y in exact.YEARS):
            j = [at[i] for i in idx]
            a[j], b[j], gap = parts, bs, max(gap, np.abs(bs + parts.sum(1) - f).max())
        phi[kind], base[kind] = (2 * total["phi"] + a) / 3, (2 * total["base"] + b) / 3
        res["largest_gap"][kind] = float(gap)
    np.savez(cm.CACHE / "multi-output-exact/sums-parts.npz", ridge=phi["ridge"], gam=phi["gam"])
    c = np.unique(e["country"])
    for h in range(4):
        r = res[f"h{h + 1}"] = {}
        for k in phi:
            q = dict(e, phi=phi[k], base=base[k])
            s = exact_read.saved(q, np.ones(len(e["idx"]), bool), h, 1000)
            r[k] = {"weight": exact_read.by_economy(phi[k][..., h], e["country"], c).mean(0).tolist(), "saved_all_but_total": s["all_but_total"], "saved": {v: s[v] for v in V}}
        for a, b in (("trees", "ridge"), ("trees", "gam"), ("ridge", "gam")):
            x, y = phi[a][..., h], phi[b][..., h]
            size = np.abs(x) + np.abs(y)
            big = size > np.median(size, 0)
            r[f"{a} and {b}"] = {"correlation": {v: float(np.corrcoef(x[:, j], y[:, j])[0, 1]) for j, v in enumerate(V)}, "same_sign_larger_half": {v: float((x[big[:, j], j] * y[big[:, j], j] > 0).mean()) for j, v in enumerate(V)}}
        print(f"h{h + 1}", *(f"\n  {k:16} " + str({n: np.round(list(z.values()) if isinstance(z, dict) and n != 'saved_all_but_total' else (z if isinstance(z, list) else [z['mean'], *z['both']]), 2 if n != 'saved_all_but_total' else 3).tolist() for n, z in v.items() if n != 'saved'}) for k, v in r.items()))
    print(res["largest_gap"])
    (Path(__file__).resolve().parent / "sums_parts.json").write_text(json.dumps(res, indent=1) + "\n")
