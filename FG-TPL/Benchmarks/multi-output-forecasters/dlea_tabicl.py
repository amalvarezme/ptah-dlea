"""Trial of DLEA on TabICLv2: nested parts and path of the forecasts issued in 2024Q3.  Rule in the task log (L268, L269; estimators changed in L272, after a first reading; other horizons in L274).

dlea_tabicl.py plan                   main environment; windows to forecast for each case
dlea_tabicl.py run ESTIMATOR DEVICE [HORIZON]   0 to 3, in an environment with `tabicl`; cpu or cuda:0; horizon 1 to 4, by default 4; one file for each case, so a stopped run goes on
dlea_tabicl.py read                   main environment; writes dlea_tabicl.json

The value of a set of kept pieces is the mean over 16 past origins; each estimator takes four of them, so the parts add up to the mean of the four.
The estimators are the four members of the ensemble of the accuracy table: two orders of the columns, each with two normalizations."""
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
import common as cm
import modern as mo
import numpy as np

HERE, STORE = Path(__file__).parent, cm.CACHE / "multi-output-dlea-tabicl-members"
YEAR, H, STEPS, BATCH = 2024, 3, 32, 2000
PIECES = [[0], [4, 5, 6, 7], [1, 2, 3]]  # level, last year, older, as in wide.py
ESTIMATORS = (("none", 0), ("power", 0), ("none", 1), ("power", 1))  # normalization and order of the columns


def build(a, b, on):
    """`quarters.build`, here so that `run` needs neither that file nor what it imports."""
    last = np.where(on[:, 0], a[0], b[0])
    move, seen = np.where(on[:, 1:], a[1], b[1]), np.where(np.concatenate([on[:, 1:], on[:, :1]], 1), a[2], b[2])
    back = np.concatenate([np.cumsum(move[:, ::-1], 1)[:, ::-1], np.zeros_like(move[:, :1])], 1)
    return np.where(seen, last[:, None] - back, np.nan)


def data():
    import quarters as qu

    d = mo.samples()
    d["atoms"] = qu.atoms(d["x"])
    return d


def plan(d):
    """For each case: its data, its 16 past origins and the groups of inputs in play."""
    import wide as wd

    names, owner, unions, _ = wd.layout("D")
    idx, out = np.flatnonzero(d["end"] == 4 * YEAR + 2), {}
    known = wd.rb.past(d, YEAR, 2)
    for q, cases, pool in wd.split(d, idx, len(wd.FLOWS), known):
        first = wd.sources(q, YEAR, 2, cases, pool, ("stored",))[0]
        played = [u for u in unions if q is d or names[u[0]] not in wd.FLOWS.values()]
        out |= {int(i): (q, first, played) for i in cases}
    return names, owner, out


def sets(owner, played):
    """The different masks of a case and, for each input, the place of its masks among them with their weights."""
    import wide as wd

    flat, at, start = [], {}, 0
    for j in sorted(k for u in played for k in u):
        on, w1, w2 = wd.masks(j, owner, played)
        flat.append(on.reshape(-1, cm.L * len(owner)))
        at[j] = (slice(start, start := start + len(flat[-1])), on.shape[:3], w1, w2)
    one, back = np.unique(np.packbits(np.concatenate(flat), axis=1), axis=0, return_inverse=True)
    return np.unpackbits(one, axis=1, count=cm.L * len(owner)).astype(bool).reshape(-1, cm.L, len(owner)), back.ravel(), at


def nested(v, back, at, n):
    """Parts [inputs, pieces] from the value of every different mask."""
    import quarters as qu

    out = np.zeros((n, len(PIECES)))
    for j, (where, shape, w1, w2) in at.items():
        u = v[back[where]].reshape(*shape, 1)
        out[j] = qu.inside(np.einsum("o,s,osph->ph", w1, w2, u)[None], len(PIECES))[0, :, 0]
    return out


def grid(near, far, owner, n):
    """Windows of the path from the origins `b` to the case, moving one input and piece at a time, forwards and backwards."""
    (la, ma, sa), (lb, mb, sb) = far, near
    points = [(lb + t * (np.where(np.isnan(la), lb, la) - lb), mb + t * (ma - mb), sb if t < .5 else np.repeat(sa, len(lb), 0)) for t in np.linspace(0, 1, STEPS + 1)]
    points = [(np.where(np.isnan(p[0]), la if t >= STEPS / 2 else lb, p[0]), *p[1:]) for t, p in enumerate(points)]
    moves = np.zeros((n * len(PIECES), cm.L, len(owner)), bool)
    for j in range(n):
        for p, atoms in enumerate(PIECES):
            moves[j * len(PIECES) + p][np.ix_(atoms, np.flatnonzero(owner == j))] = True
    rows = [build(p, p, np.ones((len(lb), cm.L, len(owner)), bool)) for p in points]
    for lo, hi in zip(points, points[1:]):
        for g in moves:
            on = np.repeat(g[None], len(lb), 0)
            rows += [build(hi, lo, on), build(lo, hi, on)]
    return np.concatenate(rows)


def along(p, r, n):
    """Parts [inputs, pieces] of the path from the forecasts of `grid`."""
    p = p.reshape(-1, r).mean(1)
    base, moved = p[:STEPS + 1], p[STEPS + 1:].reshape(STEPS, -1, 2)
    return (.5 * ((moved[..., 0] - base[:-1, None]) + (base[1:, None] - moved[..., 1])).sum(0)).reshape(n, -1)


def place(case, estimator, h):
    return STORE / (f"{case}-{estimator}.npz" if h == H else f"{case}-{estimator}-h{h + 1}.npz")


def forecaster(d, estimator, device, h=H):
    """Change at horizon `h` (3: four quarters ahead) of windows with the context of one case."""
    import tables
    import torch
    from tabicl import TabICLRegressor

    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    tr, y = cm.fold(d, YEAR)["train"]
    s = cm.scales(d, tr, y)
    a, stats = tables.features(d, tr, None, True, s)
    t = y[tr, h] / s[d["country"][tr]]
    ok = ~np.isnan(t)
    norm, order = ESTIMATORS[estimator]
    # use_amp=False: in half precision, the default on a GPU, the forecast of one estimator moves by 0.015 points
    members = TabICLRegressor(n_estimators=len(ESTIMATORS), random_state=0, device=device, n_jobs=1).fit(a[ok], t[ok]).ensemble_generator_
    assert members.n_features_in_ == a.shape[1]
    columns = np.array(members.feature_shuffles_[norm][order])  # a single estimator never shuffles them, whatever its seed
    fit = TabICLRegressor(n_estimators=1, norm_methods=[norm], random_state=0, device=device, kv_cache=True, use_amp=False, n_jobs=1).fit(a[ok][:, columns], t[ok])

    def f(c, x):
        z = {k: np.repeat(c[k], len(x), 0) for k in ("brk", "country", "region", "end")} | {"x": x, "names": d["names"], "regions": d["regions"]}
        b = tables.features(z, np.arange(len(x)), stats, True, s)[0][:, columns]
        return np.concatenate([fit.predict(b[k:k + BATCH], output_type="median") for k in range(0, len(b), BATCH)]) * s[c["country"][0]]
    return f


def store_plan():
    """What `run` needs of each case: its window, its atoms and those of its past origins, and the masks."""
    STORE.mkdir(exist_ok=True)
    d = data()
    names, owner, cases = plan(d)
    for i, (q, first, played) in cases.items():
        atoms = {f"{side}{k}": a[at] for side, at in (("far", [i]), ("near", first)) for k, a in enumerate(q["atoms"])}
        np.savez(STORE / f"plan-{i}.npz", x=q["x"][[i]], on=sets(owner, played)[0], owner=owner, inputs=len(names), **atoms, **{k: d[k][[i]] for k in ("brk", "country", "region", "end")})


def keep(file, **values):
    """Stores one case, or stops: a GPU that hangs goes on giving values, and a stored file is never computed again."""
    if bad := [k for k, v in values.items() if not np.isfinite(v).all()]:
        raise RuntimeError(f"{file.name}, not finite: {', '.join(bad)}")
    np.savez(file, **values)


def run(estimator, device, h=H):
    warnings.filterwarnings("ignore")
    d, f = mo.samples(), None
    for plan_file in sorted(STORE.glob("plan-*.npz"), key=lambda p: int(p.stem[5:])):
        file = place(plan_file.stem[5:], estimator, h)
        if file.exists():
            continue
        f, began, c = f or forecaster(d, estimator, device, h), time.time(), dict(np.load(plan_file))
        far, near = [c[f"far{k}"] for k in range(3)], [c[f"near{k}"][estimator::len(ESTIMATORS)] for k in range(3)]
        on, n = c["on"], int(c["inputs"])
        r, u = len(near[0]), len(on)
        x = build([np.repeat(a, u * r, 0) for a in far], [np.tile(a, (u, *[1] * (a.ndim - 1))) for a in near], np.repeat(on, r, 0))
        v = f(c, x).reshape(u, r)
        line = f(c, grid(near, far, c["owner"], n))
        keep(file, value=v, path=along(line, r, n), curve=line[:(STEPS + 1) * r].reshape(-1, r).mean(1), forecast=f(c, c["x"]), seconds=time.time() - began)
        print(file.name, u * r, "rows", round(time.time() - began), "s", flush=True)


WHO = ("PTAH", "trees", "transformer", "PSANH", "LSTNet", "ridge", "SARIMA", "TabICLv2")


def attributions(d, h=H):
    """{forecaster: exact and path parts [cases, inputs, pieces], base and forecast} with the first draw of past origins, and the origins."""
    import adopted as ad

    names, owner, cases = plan(d)
    idx, at = np.array(sorted(cases)), {}
    one = lambda file: dict(np.load(file))  # noqa: E731

    def member(files, has=None):
        q = [one(f) for f in files]
        order = np.searchsorted(q[0]["idx"], idx)
        assert (q[0]["idx"][order] == idx).all()
        out = {k: np.mean([z[n] for z in q], 0)[order][..., h] for k, n in (("exact", "stored"), ("path", "path"), ("base", "base"), ("forecast", "forecast"))}
        return out | ({"has": q[0]["has"][order]} if has else {})
    at["trees"] = member([wd_store() / f"D-{YEAR}-trees-third.npz"])
    at["transformer"] = member([wd_store() / f"D-{YEAR}-net{k}-third.npz" for k in range(3)])
    at["PTAH"] = {k: (at["trees"][k] + at["transformer"][k]) / 2 for k in at["trees"]}
    network, line = member([ad.STORE / f"{YEAR}-{k}-third.npz" for k in ad.SEEDS]), member([ad.STORE / f"{YEAR}-sarima-third.npz"], True)
    has = line.pop("has")
    at["PSANH"] = {k: ad.whole(network[k], line[k], has) for k in network}
    at["SARIMA"] = {k: np.where(has.reshape(-1, *[1] * (v.ndim - 1)), v, np.nan) for k, v in line.items()}
    at["LSTNet"] = member([ad.STORE / f"{YEAR}-lstnet{k}-third.npz" for k in ad.SEEDS])
    at["ridge"] = member([ad.STORE / f"{YEAR}-ridge-third.npz"])
    got, seconds, curves, alone = {k: [] for k in ("exact", "path", "base", "forecast")}, [], [], []
    for i in idx:
        q, first, played = cases[i]
        on, back, where = sets(owner, played)
        runs = [one(place(i, e, h)) for e in range(len(ESTIMATORS))]
        v = np.mean([r["value"].mean(1) for r in runs], 0)
        got["exact"].append(nested(v, back, where, len(names)))
        got["path"].append(np.mean([r["path"] for r in runs], 0))
        got["base"].append(v[on.sum((1, 2)).argmin()])  # erased flows stay on in every mask
        got["forecast"].append(v[on.all((1, 2)).argmax()])
        alone.append([float(r["forecast"][0]) for r in runs])
        seconds.append(sum(float(r["seconds"]) for r in runs))
        curves.append([r["curve"] for r in runs])
    at["TabICLv2"] = {k: np.array(v) for k, v in got.items()}
    return idx, names, at, {"seconds": np.array(seconds), "curves": np.array(curves), "alone": np.array(alone)}


def wd_store():
    import wide as wd

    return wd.STORE


def lines(d, idx, h=H):
    """Forecasts of one tree model and of one network over the points of the same paths [cases, four sets of past origins, points], and seconds for a case."""
    import wide as wd

    names, owner, cases = plan(d)
    out, spent = {}, {}
    for name in ("trees", "net0"):
        f, rows, began = wd.forecaster("D", YEAR, name)[2], [], 0.
        for i in idx:
            q, first, _ = cases[i]
            for e in range(len(ESTIMATORS)):
                b = first[e::len(ESTIMATORS)]
                x = grid([a[b] for a in q["atoms"]], [a[[i]] for a in q["atoms"]], owner, 0)
                rows.append(f({k: np.repeat(q[k][[i]], len(x), 0) for k in ("brk", "country", "region", "end")} | {"x": x, "names": d["names"], "regions": d["regions"]})[:, h].reshape(STEPS + 1, -1).mean(1))
        i = idx[0]
        q, first, played = cases[i]
        on, r = sets(owner, played)[0], len(first)
        x = build([a[np.full(len(on) * r, i)] for a in q["atoms"]], [a[np.tile(first, len(on))] for a in q["atoms"]], np.repeat(on, r, 0))
        began = time.time()
        for k in range(0, len(x), 512 if name == "trees" else 4096):
            z = x[k:k + (512 if name == "trees" else 4096)]
            f({k: np.repeat(q[k][[i]], len(z), 0) for k in ("brk", "country", "region", "end")} | {"x": z, "names": d["names"], "regions": d["regions"]})
        out[name], spent[name] = np.array(rows).reshape(len(idx), len(ESTIMATORS), -1), {"rows": len(x), "seconds, one thread, four horizons": time.time() - began}
    return out, spent


def detour(c):
    """How much a forecast moves along the path beyond its net change, mean of the four sets of origins for each case."""
    return (np.abs(np.diff(c, axis=-1)).sum(-1) - np.abs(c[..., -1] - c[..., 0])).mean(1)


def reading(d, h=H):
    import wide as wd  # not in the environment of TabICLv2

    from scipy import stats

    idx, names, at, more = attributions(d, h)
    who, last = [str(d["names"][c]) for c in d["country"][idx]], 1
    draws = np.random.default_rng(0).integers(0, len(idx), (2000, len(idx)))

    def mean(v):
        """Mean over the cases and its interval over economies."""
        v = np.asarray(v, float)
        with np.errstate(all="ignore"):
            return [float(np.nanmean(v)), *np.nanquantile(np.nanmean(v[draws], 1), [.025, .975]).tolist()]
    said = {(r["case"], r["input"]) for part in wd.answers() for r in part if r["class"] == "documented"}
    said = np.array([[(f"{c}-{YEAR}", n) in said for n in names] for c in who])
    out = {"cases": len(idx), "economies": who, "inputs": names}
    table = np.load(mo.STORE / "tabicl.npz")["x"][idx, h]
    apart = np.abs(at["TabICLv2"]["forecast"] - table)
    out["distance to the forecast of the accuracy table"] = {"mean": float(apart.mean()), "largest": float(apart.max())}
    out["smallest distance between two estimators"] = float(min(np.abs(more["alone"][:, a] - more["alone"][:, b]).mean() for a in range(len(ESTIMATORS)) for b in range(a)))
    flat = {k: v["exact"].reshape(len(idx), -1) for k, v in at.items()}
    rank = lambda a, b: [stats.spearmanr(x[(x != 0) | (y != 0)], y[(x != 0) | (y != 0)])[0] if np.isfinite(x).all() and np.isfinite(y).all() else np.nan for x, y in zip(a, b)]  # noqa: E731

    def same(a, b, on):
        """Share of the parts of `a` with the sign that `b` gives, case by case; zeros of `a` or `b` do not count."""
        keep = (a != 0) & (b != 0) & on & np.isfinite(a + b)
        return np.where(keep.any(1), (keep & (np.sign(a) == np.sign(b))).sum(1) / np.maximum(keep.sum(1), 1), np.nan)
    piece = np.tile(np.arange(len(PIECES)), len(names))[None]
    table = {}
    for k in WHO:
        q, v = at[k], flat[k]
        size, net, p = np.abs(v).sum(1), np.abs(v.sum(1)), q["path"].reshape(len(idx), -1)
        recent = np.abs(q["exact"][:, :, last])
        table[k] = {"gap of the exact parts": float(np.nanmax(np.abs(v.sum(1) + q["base"] - q["forecast"]))), "gap of the path": mean(np.abs(p.sum(1) + q["base"] - q["forecast"])),
                    "size": mean(size), "net": mean(net), "ratio": float(np.nanmean(size) / np.nanmean(net)),
                    "one sign in both methods, last year": mean(same(v, p, piece == last)), "one sign in both methods, level": mean(same(v, p, piece == 0)),
                    "weight with one sign in both methods": mean((np.abs(v) * (np.sign(v) == np.sign(p))).sum(1) / size),
                    "documented weight of the last year": mean((recent * said).sum(1) / recent.sum(1))}
        for other in ("PTAH", "TabICLv2"):
            if k != other:
                table[k][f"rank correlation with {other}"] = mean(rank(v, flat[other]))
                table[k][f"same sign as {other}"] = mean(same(v, flat[other], True))
    out["forecasters"] = table
    out["rank correlation of the trees and the transformer"] = mean(rank(flat["trees"], flat["transformer"]))
    out["same sign, trees and transformer"] = mean(same(flat["trees"], flat["transformer"], True))
    curves, spent = lines(d, idx, h)
    curves["TabICLv2"] = more["curves"]
    out["movement along the path beyond the net change"] = {k: mean(detour(v)) for k, v in curves.items()}
    out["same, TabICLv2 minus"] = {k: mean(detour(curves["TabICLv2"]) - detour(curves[k])) for k in ("trees", "net0")}
    out["seconds"] = spent | {"TabICLv2, one horizon, GPU, exact and path, mean of a case": float(more["seconds"].mean()), "all cases, minutes": float(more["seconds"].sum() / 60)}
    out["contrast"] = {k: {c: dict(zip(names, at[k]["exact"][who.index(c)].round(4).tolist())) | {"forecast": float(at[k]["forecast"][who.index(c)])} for c in ("DEU", "CYP")} for k in ("PTAH", "PSANH", "TabICLv2")}
    y = d["y"][idx, h]
    out["error of these forecasts"] = {k: mean(np.abs(at[k]["forecast"] - y)) for k in WHO}
    return out


def read():
    """The reading four quarters ahead and, under "other horizons", those of the horizons with every file."""
    warnings.filterwarnings("ignore")
    d = data()
    cases = [p.stem[5:] for p in STORE.glob("plan-*.npz")]
    full = [h for h in range(cm.H) if all(place(i, e, h).exists() for i in cases for e in range(len(ESTIMATORS)))]
    out = reading(d) | {"other horizons": {f"{h + 1}": reading(d, h) for h in full if h != H}}
    (HERE / "dlea_tabicl.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]) - 1 if len(sys.argv) > 4 else H)
    elif sys.argv[1] == "plan":
        store_plan()
    elif sys.argv[1] == "read":
        read()
    else:
        raise SystemExit(__doc__)
