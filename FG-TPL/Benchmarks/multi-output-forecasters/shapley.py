"""Exact Shapley values by group of inputs for the adopted forecaster: the mean of TabICLv2, trees and TimeXer.

python shapley.py OUT trees|timexer|tabicl [YEAR...]     tabicl runs on the GPU when there is one; two processes with 10 threads need about 90 minutes.

A case is an economy at a third quarter.  The value of a set of groups is the mean forecast when the series of the other groups are replaced by
those of BACKGROUND past third quarters, whole windows at a time, the same ones for every economy and model.  Economy, region, quarter, breaks and
scale stay those of the case, so its base value is what the models say of that economy without looking at its series.  The values of a mean of
models are the mean of their values."""
import itertools
import math
import sys
from pathlib import Path

import common as cm
import numpy as np

K, BACKGROUND, YEARS = len(cm.GROUPS), 16, range(2005, 2026)
SETS = [s for s in itertools.product([False, True], repeat=K)]
OWNER = np.array([i for i, v in enumerate(cm.GROUPS.values()) for _ in v])


def cases(d, year):
    return np.flatnonzero(d["end"] == 4 * year + 2)


def background(d, year):
    """Past third quarters whose first targets were already known when the models of the year were trained."""
    known = np.array([i for i in cm.fold(d, year)["train"][0] if d["end"][i] % 4 == 2])
    return np.random.default_rng(year).choice(known, min(BACKGROUND, len(known)), replace=False)


def mixtures(d, idx, back):
    """One row for the whole set of each case and one for every other set and background sample."""
    rows = [(i, s, b) for i in idx for s in SETS for b in (back if not all(s) else back[:1])]
    at, on, other = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])[:, OWNER], np.array([r[2] for r in rows])
    z = {k: d[k][at] for k in ("brk", "y", "country", "region", "end", "future")}
    return z | {"x": np.where(on[:, None], d["x"][at], d["x"][other]), "names": d["names"], "regions": d["regions"]}


def values(p, n, m):
    """Shapley values [cases, groups, horizons] and base values from the forecasts of `mixtures`."""
    p = p.reshape(n, (len(SETS) - 1) * m + 1, -1)
    at = {s: (p[:, j * m:(j + 1) * m] if not all(s) else p[:, -1:]).mean(1) for j, s in enumerate(SETS)}
    phi = np.zeros((n, K, p.shape[2]))
    for s in SETS:
        for j in (j for j in range(K) if not s[j]):
            t = tuple(v or i == j for i, v in enumerate(s))
            phi[:, j] += math.factorial(sum(s)) * math.factorial(K - sum(s) - 1) / math.factorial(K) * (at[t] - at[s])
    return phi, at[(False,) * K]


def predict(kind, d, year, z):
    if kind == "timexer":
        import nets

        return np.mean([nets.run("timexer/x", year, seed, z)[3] for seed in nets.SEEDS], 0)
    import tables

    options = {}
    if kind == "tabicl":
        import torch

        options = {"kv_cache": True} | ({"device": "cuda:0", "n_jobs": 6} if torch.cuda.is_available() else {"n_jobs": 10})
    return tables.fit_predict(kind, True, d, cm.fold(d, year)["train"], np.arange(len(z["end"])), None, z, **options)


def run(kind, year, out):
    file = Path(out) / f"{kind}-{year}.npz"
    if file.exists():
        return
    d = cm.load()
    idx, back = cases(d, year), background(d, year)
    p = predict(kind, d, year, mixtures(d, idx, back))
    phi, base = values(p, len(idx), len(back))
    full = p.reshape(len(idx), -1, cm.H)[:, -1]
    assert np.allclose(base + phi.sum(1), full, atol=1e-5)
    half = [values(p.reshape(len(idx), -1, cm.H)[:, [*(j * len(back) + b for j in range(len(SETS) - 1) for b in part), p.shape[0] // len(idx) - 1]], len(idx), len(part))[0] for part in np.array_split(np.arange(len(back)), 2)]
    np.savez(file, idx=idx, back=back, phi=phi, base=base, forecast=full, half=np.array(half))
    print(file.name, len(idx), flush=True)


if __name__ == "__main__":
    out, kind, years = sys.argv[1], sys.argv[2], [int(y) for y in sys.argv[3:]] or list(YEARS)
    Path(out).mkdir(parents=True, exist_ok=True)
    if kind == "tabicl":
        for y in years:
            run(kind, y, out)
    else:
        from joblib import Parallel, delayed

        Parallel(8)(delayed(run)(kind, y, out) for y in years)
