"""How far the full models join their inputs: what one input adds depends on which others are present.

joined.py run trees|timexer|tabicl       forecasts with no group, one group, all but one group and all of them (third-quarter origins, 2012-2025)
joined.py score                          writes joined.json.  Quantities fixed in the task log (L29) before computing them.

joint share   mean |f - b - sum_j (v(j) - b)| over mean |f - b|: the part of the movement that no sum of single effects explains
order gap     for each input, mean |(v(j) - b) - (f - v(all but j))| over the mean size of its Shapley value
Both are zero for a forecaster that is a sum by group."""
import json
import sys
import warnings
from pathlib import Path

import common as cm
import numpy as np
import shapley as sh

K, STORE, YEARS = sh.K, cm.CACHE / "multi-output-joined", range(2012, 2026)
KEEP = [tuple(False for _ in range(K)), *(tuple(i == j for i in range(K)) for j in range(K)), *(tuple(i != j for i in range(K)) for j in range(K)), tuple(True for _ in range(K))]


def shares(p, n, phi=None):
    """`p` holds the forecasts of `rows` in order; returns joint residual, movement and order gap per case."""
    p = p.reshape(n, -1, p.shape[-1])
    m = (p.shape[1] - 1) // (len(KEEP) - 1)
    v = np.stack([p[:, j * m:(j + 1) * m].mean(1) for j in range(len(KEEP) - 1)], 1)
    f, b, one, but = p[:, -1], v[:, 0], v[:, 1:K + 1], v[:, K + 1:]
    return f - b - (one - b[:, None]).sum(1), f - b, (one - b[:, None]) - (f[:, None] - but)


def rows(d, idx, back):
    sets, sh.SETS = sh.SETS, KEEP
    try:
        return sh.mixtures(d, idx, back)
    finally:
        sh.SETS = sets


def run(kind, year):
    warnings.filterwarnings("ignore")
    file = STORE / f"{kind}-{year}.npz"
    if file.exists():
        return
    d = cm.load()
    idx, back = sh.cases(d, year), sh.background(d, year)
    np.savez(file, idx=idx, p=sh.predict(kind, d, year, rows(d, idx, back)))
    print(file.name, flush=True)


if __name__ == "__main__":
    STORE.mkdir(exist_ok=True)
    if sys.argv[1] == "run":
        from joblib import Parallel, delayed

        Parallel({"trees": 7, "timexer": 7, "tabicl": 2}[sys.argv[2]])(delayed(run)(sys.argv[2], y) for y in YEARS)
        sys.exit()
    from exact_checks import boot

    d, res = cm.load(), {}
    for kind in ("trees", "timexer", "tabicl", "mean") if all((STORE / f"tabicl-{y}.npz").exists() for y in YEARS) else ("trees", "timexer"):
        parts = ("trees", "timexer", "tabicl") if kind == "mean" else (kind,)
        q = [np.concatenate(a) for a in zip(*[(lambda z: (z[0]["idx"], *shares(np.mean([k["p"] for k in z], 0), len(z[0]["idx"])), np.mean([np.load(cm.CACHE / f"multi-output-shapley/{k}-{y}.npz")["phi"] for k in parts], 0)))([np.load(STORE / f"{k}-{y}.npz") for k in parts]) for y in YEARS])]
        idx, left, move, gap, phi = q
        co = d["country"][idx]
        r = res[kind] = {}
        for h in range(4):
            a = np.column_stack([np.abs(left[:, h]), np.abs(move[:, h]), np.abs(gap[..., h]), np.abs(phi[..., h])])
            per = np.array([a[co == c].mean(0) for c in np.unique(co)])
            i = np.random.default_rng(0).integers(len(per), size=(4000, len(per)))
            s = per[i].mean(1)
            m = per.mean(0)
            ci = lambda x: np.percentile(x, [2.5, 97.5]).tolist()
            r[f"h{h + 1}"] = {"joint_share": [float(m[0] / m[1]), *ci(s[:, 0] / s[:, 1])], "order_gap": {v: [float(m[2 + j] / m[2 + K + j]), *ci(s[:, 2 + j] / s[:, 2 + K + j])] for j, v in enumerate(cm.GROUPS)}}
        print(kind, {h: ([round(x, 2) for x in v["joint_share"]], {k: round(g[0], 2) for k, g in v["order_gap"].items()}) for h, v in r.items()})
    (Path(__file__).resolve().parent / "joined.json").write_text(json.dumps(res, indent=1) + "\n")
