"""Do the relations of the exact parts depend on the past origins, on how an input is replaced, or on the third quarter?  Rule in the task log (L81).

robust.py run [YEAR ...]     PYTHONPATH=../../../src; one file for each year; robust_read.py reads them

Readings: `stored` (the sample of quarters.py, to check), `draw1` to `draw3` (other samples of past origins), `near` (the pieces left out come from the
past origins nearest to the case in the pieces kept), `own` (past origins of the same economy) and `q0`, `q1`, `q3` (origins of the other quarters)."""
import sys
import warnings

import common as cm
import methods as me
import numpy as np
import quarters as qu
import shapley as sh

STORE, PIECES, LEAST = cm.CACHE / "multi-output-robust", list(qu.PIECES.values()), 3
DRAWS, QUARTERS = ("draw1", "draw2", "draw3"), ("q0", "q1", "q3")


def masks(j):
    """Atoms of the case kept for every set of other inputs and of pieces of input `j`: [32, 8, atoms, series]."""
    s = np.arange(2 ** len(PIECES))
    on = np.empty((len(qu.OUTER), len(s), qu.A, len(qu.OWNER)), bool)
    for c, k in enumerate(qu.OWNER):
        if k == j:
            for g, q in enumerate(PIECES):
                on[:, :, q, c] = (s >> g & 1 > 0)[None, :, None]
        else:
            on[..., c] = qu.OUTER[:, None, None, k - (k > j)]
    return on


def past(d, year, quarter):
    """Origins of that quarter whose first targets were known when the models of the year were trained."""
    return np.array([i for i in cm.fold(d, year)["train"][0] if d["end"][i] % 4 == quarter])


def nearest(d, i, known, on, r, empty):
    """For each mask [sets, atoms, series], the `r` known origins nearest to case `i` in the atoms kept; `empty` when none is."""
    last, move = d["atoms"][0], d["atoms"][1]
    z = np.concatenate([last[:, None], move], 1)
    sd = np.nanstd(z[known], 0) + 1e-6
    far = np.nan_to_num(((z[known] - z[i]) / sd) ** 2, nan=1.0)
    dist = on.reshape(len(on), -1).astype(float) @ far.reshape(len(known), -1).T
    out = np.argsort(dist, 1, kind="stable")[:, :r]
    return np.where(on.any((1, 2))[:, None], known[out], empty[None, :])


def parts(f, d, i, source):
    """Nested values [inputs, pieces, horizons], base and forecast of case `i`; `source(on)` gives the origins [sets, r] that fill each mask."""
    out, outer = [], np.array([qu.w(k, qu.K) for k in qu.OUTER.sum(1)])
    for j in range(qu.K):
        on = masks(j)
        o, s = on.shape[:2]
        flat = on.reshape(o * s, qu.A, -1)
        src = source(flat)
        r = src.shape[1]
        at, b, m = np.full(o * s * r, i), src.ravel(), np.repeat(flat, r, 0)
        x = qu.build([q[at] for q in d["atoms"]], [q[b] for q in d["atoms"]], m)
        v = f({k: d[k][at] for k in ("brk", "country", "region", "end")} | {"x": x, "names": d["names"], "regions": d["regions"]}).reshape(o, s, r, cm.H).mean(2)
        out.append(qu.inside(np.tensordot(outer, v, (0, 0))[None], len(PIECES))[0])
    return np.stack(out), v[0, 0], v[-1, -1]


def readings(d, year):
    """Name, cases and, for each case, the function that fills its masks."""
    fixed = lambda b: lambda on: np.repeat(b[None], len(on), 0)
    third, known, stored = sh.cases(d, year), past(d, year, 2), sh.background(d, year)
    take = lambda pool, seed: np.random.default_rng(seed).choice(pool, min(sh.BACKGROUND, len(pool)), replace=False)
    yield "stored", third, lambda i: fixed(stored)
    for k, name in enumerate(DRAWS, 1):
        b = take(known, (year, k))
        yield name, third, lambda i, b=b: fixed(b)
    yield "near", third, lambda i: lambda on: nearest(d, i, known, on, len(stored), stored)
    mine = {i: known[d["country"][known] == d["country"][i]] for i in third}
    yield "own", np.array([i for i in third if len(mine[i]) >= LEAST]), lambda i: fixed(mine[i])
    for name in QUARTERS:
        q = int(name[1])
        b = take(past(d, year, q), (year, 10 + q))
        yield name, np.flatnonzero(d["end"] == 4 * year + q), lambda i, b=b: fixed(b)


def run(year):
    warnings.filterwarnings("ignore")
    file = STORE / f"{year}.npz"
    if file.exists():
        return
    d = cm.load()
    d["atoms"] = qu.atoms(d["x"])
    out = {}
    for name, f, _ in qu.forecasters(d, year):
        n = 1 if name == "trees" else 3
        for reading, idx, fill in readings(d, year):
            out[f"{reading}_idx"] = idx
            got = [parts(f, d, i, fill(i)) for i in idx]
            for key, v in zip(("owen", "base", "forecast"), zip(*got)):
                k = f"{reading}_{name}_{key}"
                out[k] = out.get(k, 0) + np.stack(v) / n
    np.savez(file, **out)
    print(file.name, flush=True)


if __name__ == "__main__":
    from joblib import Parallel, delayed

    STORE.mkdir(exist_ok=True)
    Parallel(12)(delayed(run)(y) for y in [int(q) for q in sys.argv[2:]] or qu.YEARS)
