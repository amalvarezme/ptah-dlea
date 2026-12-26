"""PSANH, the hybrid of the sister paper, explained with the method of this one.  Rule in the task log (L143), fixed before running.

adopted.py export SISTER YEAR [YEAR ...]   in the environment of the sister repository (read only): refits by its own code; weights and equations in the cache
adopted.py run                             parts of the network (three seeds) and of SARIMA.  PYTHONPATH=../../../src
adopted.py paths                           paths of these networks, of LSTNet and of ridge from the other three draws of past origins
adopted.py read                            writes adopted.json

PSANH is half a network with a linear term and half a SARIMA by economy with its equations held fixed; the network alone where SARIMA has no forecast.
Both read the windows of `inputs.py`, arm D, so an absent input is replaced here as in wide.py.  Economy, season and regime flags stay those of the
case.  SARIMA is linear, so its integrated gradients are its Shapley values."""
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

STORE = Path(__file__).resolve().parents[5] / ".papersmith/cache/oe1-r05/multi-output-adopted"
SEEDS, YEARS, STEPS = (801, 802, 803), range(2012, 2026), 24


# ---------------------------------------------------------------- in the environment of the sister repository

def refit(pilot, d, s, seed):
    o = pilot.options("ridge-line")
    _, n = pilot.fit(d, s["itr"], s["y_in"], s["iva"], s["y_tr"], s["istats"], seed, s["Wi"], 300, s["icw"], **o)
    return pilot.fit(d, s["tr"], s["y_tr"], None, None, s["stats"], seed, s["W"], n, s["cw"], **o)[0]


def export(root, year):
    """Weights, scales and equations of the fold, and its forecasts; they must repeat the stored ones."""
    import csv

    root = Path(root)
    sys.path.insert(0, str(root / "implementations/unemployment-forecast/src"))
    from Unemployment_Forecast import combined as C
    from Unemployment_Forecast import families as F
    from Unemployment_Forecast import heldout as H

    ns = H.pipeline(F.cutoff_of(year))
    ns.torch.set_num_threads(1)
    d, panel = ns.sz.prepare(), ns.m.load()
    if year < 2023:  # the development folds were run by the pilot's file: the same function, but its rounding moves the epoch chosen in some fits
        sys.path.insert(0, str(root / "datasets/path-pilot"))
        import pilot
    s = C.setup(ns, d, year) if year >= 2023 else pilot.setup(d, year)
    ev, base = s["ev"], d["base"][s["ev"]][:, None]
    keys = [d["keys"][k] for k in ev]
    out = {"economy": np.array([c for c, _ in keys]), "end": np.array([o for _, o in keys]), "country": d["country"][ev], "group": d["group"][ev], "flags": d["x"][ev][:, :, -3:], "x": d["x"][ev][:, :, :-3],
           "features": np.array(ns.ph.FEATURES), "mean": s["stats"][0][:-3], "scale": s["stats"][1][:-3]}
    for seed in SEEDS:
        net = C.fit_network(ns, d, s, C.NETWORK, seed) if year >= 2023 else refit(pilot, d, s, seed)
        with ns.torch.no_grad():
            out[f"forecast|{seed}"] = net.forward_all(*ns.ph.tensors(d, ev, s["stats"], d["y"])[:7]).numpy()
        out |= {f"{seed}|{k}": v.numpy() for k, v in net.state_dict().items()}
    n = len(ev)
    q = {"sarima": np.full((n, 4), np.nan), "rows": np.full((n, 9, 3), np.nan), "constant": np.zeros((n, 4)), "slopes": np.zeros((n, 4, 2)), "centre": np.zeros((n, 4, 2)), "spread": np.ones((n, 4, 2)), "errors": np.zeros((n, 4, 3))}
    for i, k in enumerate(keys):
        series, e = F.country_series(panel, *k), []
        path = F.sarima_path(series, k[1], trace=e)
        if np.isfinite(path).all():
            start = e[0]["start"]
            rows = np.array([series[t][0] for t in range(start, k[1] + 1)])[-9:]
            q["sarima"][i], q["rows"][i, -len(rows):] = path - rows[-1, 2], rows
            for h, z in enumerate(e):
                q["constant"][i, h], q["slopes"][i, h], q["centre"][i, h], q["spread"][i, h], q["errors"][i, h] = z["level"] + z["coef"][0], z["coef"][1:], z["centre"], z["spread"], z["weights"][1:]
    out |= q
    # against the forecasts stored there
    if year >= 2023:
        z = np.load(H.RESULTS / "e30" / "folds" / f"{year}.npz")
        off = [np.abs(z[f"network|{seed}"] - base - out[f"forecast|{seed}"]).max() for seed in SEEDS]
    else:
        at, off = {k: i for i, k in enumerate(keys)}, []
        for r in csv.DictReader(open(root / f"datasets/path-pilot/runs/ridge-line-{year}.csv")):
            i = at[r["country"], int(r["origin"])]
            off.append(abs(float(r["pred"]) - base[i, 0] - out[f"forecast|{r['seed']}"][i, int(r["h"]) - 1]))
    out["largest distance to the stored forecasts"] = np.max(off)
    np.savez(STORE / f"model-{year}.npz", **out)
    print(year, len(ev), "cases,", int(np.isfinite(q["sarima"]).all(1).sum()), "with SARIMA, distance", float(np.max(off)), flush=True)


# ---------------------------------------------------------------- its two halves as functions of the windows

def tables(d, m):
    """Row of the fold for each economy and quarter of our samples (-1: not a case), the series of arm D and their order there."""
    import common as cm
    import inputs as ip

    names = [str(n) for n in d["names"]]
    row = np.full((len(names), int(d["end"].max()) + 1), -1)
    for k, (c, e) in enumerate(zip(m["economy"], m["end"])):
        row[names.index(str(c)), e] = k
    channels = [*cm.CHANNELS, *ip.ARMS["D"]]
    return row, channels, [channels.index(str(f)) for f in m["features"]]


def recurrent(w, before):
    """Convolution, recurrent layer and its seasonal twin of LSTNet from stored weights: windows [n, 8, series] to states."""
    import torch

    gru = {}
    for g in ("gru", "skip"):
        gru[g] = torch.nn.GRU(w[f"{before}conv.weight"].shape[0], w[f"{before}{g}.weight_hh_l0"].shape[1], batch_first=True)
        gru[g].load_state_dict({k.rsplit(".", 1)[1]: v for k, v in w.items() if k.startswith(f"{before}{g}.")})
        gru[g].requires_grad_(False)

    def states(z):
        c = torch.relu(torch.nn.functional.conv1d(z.transpose(1, 2), w[f"{before}conv.weight"], w[f"{before}conv.bias"], padding=1)).transpose(1, 2)
        return torch.cat([gru["gru"](c)[1][-1], gru["skip"](c.reshape(len(z), 2, 4, -1).transpose(1, 2).reshape(len(z) * 4, 2, -1))[1][-1].reshape(len(z), -1)], 1)
    return states


def network(d, m, seed):
    """Forecasts of windows and parts by atom along the straight path, for one seed."""
    import torch

    torch.set_num_threads(1)
    w = {k.split("|")[1]: torch.tensor(m[k]) for k in m if k.startswith(f"{seed}|")}
    states = recurrent(w, "lst.")
    level = w["G"][torch.tensor(m["group"])] + w["D"][torch.tensor(m["country"])]
    season = torch.tensor(m["end"] % 4)
    turn = torch.stack([level.gather(1, ((season + h) % 4)[:, None])[:, 0] - level.gather(1, season[:, None])[:, 0] for h in range(1, 5)], 1)
    known = torch.cat([w["country.weight"][torch.tensor(m["country"])], w["group.weight"][torch.tensor(m["group"])]], 1)
    fixed = torch.cat([torch.nn.functional.one_hot(season, 4), torch.nn.functional.one_hot(torch.tensor(m["country"]), len(w["country.weight"]))], 1).float()

    def net(z, r):
        line = torch.cat([torch.ones(len(z), 1), z.reshape(len(z), -1), fixed[r]], 1) @ w["skip.weight"].T
        return line + torch.cat([states(z), known[r]], 1) @ w["head.weight"].T + w["head.bias"] + turn[r]
    return along(d, m, net)


def along(d, m, inner):
    """Forecasts of windows and parts by atom along the straight path of a differentiable model of the sister paper: `inner(z, r)` takes its design
    (scaled series, regime flags, presence of each series; in its order) and the rows of the fold."""
    import common as cm
    import inputs as ip
    import quarters as qu
    import torch

    torch.set_num_threads(1)
    row, channels, order = tables(d, m)
    unit = np.array([100. if c in ip.FLOWS else 1. for c in channels])  # flows are shares there and percentages here
    mean, scale = np.empty(len(order)), np.empty(len(order))
    mean[order], scale[order] = m["mean"], m["scale"]
    mean, scale = mean * unit, scale * unit
    flags = torch.tensor(np.nan_to_num(m["flags"]), dtype=torch.float32)

    def net(z, seen, r):
        """Scaled series and their presence [n, 8, series], in our order, for the rows `r` of the fold."""
        return inner(torch.cat([z[..., order], flags[r], seen[..., order]], 2), r)

    tensor = lambda q: torch.tensor(q, dtype=torch.float32)  # noqa: E731

    def f(z):
        seen = ~np.isnan(z["x"])
        r = row[z["country"], z["end"]]
        with torch.no_grad():
            return net(tensor(np.where(seen, (np.nan_to_num(z["x"]) - mean) / scale, 0)), tensor(seen), r).numpy().astype(float)

    def shares(x):
        """How much of each scaled cell belongs to the last value [n, 8, series] and to each change [n, change, 8, series], and the presence."""
        last, move, seen = qu.atoms(x)
        before = np.tril(np.ones((qu.A - 1, qu.A)))  # change s moves the quarters t <= s
        return np.where(seen, (np.nan_to_num(last)[:, None] - mean) / scale, 0), -before[None, :, :, None] * seen[:, None] * (move / scale)[:, :, None], seen.astype(float)

    def path(cases, back, data):
        import wide as wd

        owner, out = wd.layout("D")[1], []
        lb, mb, sb = shares(data["x"][back])
        t = (np.arange(STEPS) + .5) / STEPS
        for i in cases:
            la, ma, sa = shares(data["x"][[i]])
            (za, zb), n = (la + ma.sum(1), lb + mb.sum(1)), len(back) * STEPS
            mix = lambda a, b: tensor((b[:, None] + t[None, :, None, None] * (a - b)[:, None]).reshape(n, *b.shape[1:])).requires_grad_()  # noqa: E731, B023
            z, seen = mix(za, zb), mix(sa, sb)
            y, got = net(z, seen, np.full(n, row[data["country"][i], data["end"][i]])), []
            for h in range(cm.H):
                gz, gs = (q.reshape(len(back), STEPS, qu.A, -1).mean(1).double().numpy() for q in torch.autograd.grad(y[:, h].sum(), (z, seen), retain_graph=True))
                on = gs * (sa - sb)  # the presence of quarter t goes with the change that follows it, that of the last quarter with the level
                got.append(np.concatenate([((gz * (la - lb)).sum(1) + on[:, -1])[:, None], (gz[:, None] * (ma - mb)).sum(2) + on[:, :-1]], 1).mean(0))
            got = np.stack(got, 2)  # atoms, series, horizons
            out.append(np.stack([got[:, owner == j].sum(1) for j in range(owner.max() + 1)]))
        return np.stack(out)
    return f, path


def sarima(d, m):
    """Forecast change of the windows by the equations of each case, held fixed; nothing for a case without them."""
    row, channels, _ = tables(d, m)
    at = [channels.index(c) for c in ("part15", "emp15", "une15")]
    own = np.nan_to_num(m["rows"][:, 1] - m["rows"][:, 0])  # the quarter before the window keeps its change to the next one
    long = np.isfinite(m["rows"][:, 0]).all(1)
    has = np.isfinite(m["sarima"]).all(1)

    def f(z):
        x, r = z["x"][:, :, at], row[z["country"], z["end"]]
        full, after = np.empty((len(x), 9, 3)), np.full((len(x), 3), np.nan)
        for t in range(8):  # the last value seen, then the next value seen for what is missing
            after = np.where(np.isnan(x[:, t]), after, x[:, t])
        for t in reversed(range(8)):
            after = full[:, t + 1] = np.where(np.isnan(x[:, t]), after, x[:, t])
        full[:, 0] = full[:, 1] - own[r]
        work, u = full[:, :, :2], [*full[:, :, 2].T]
        for h in range(4):
            fitted = lambda t: m["constant"][r, h] + ((work[:, t - 4] - m["centre"][r, h]) / m["spread"][r, h] * m["slopes"][r, h]).sum(1)  # noqa: E731, B023
            n = len(u)
            errors = np.stack([u[n - k] - fitted(n - k) if n - k > 4 else np.where(long[r], u[n - k] - fitted(n - k), 0) for k in (1, 4, 5)], 1)
            u.append(fitted(n) - (m["errors"][r, h] * errors).sum(1))
        return np.where(has[r][:, None], np.stack(u[9:], 1) - u[8][:, None], 0)
    return f


def model(year):
    return dict(np.load(STORE / f"model-{year}.npz"))


def samples():
    import inputs as ip
    import quarters as qu

    d = ip.data("D")
    return d | {"atoms": qu.atoms(d["x"])}


def cases(d, m, year, third):
    """Our samples of the third quarters of a year, or of the first and second, that the sister paper also forecasts."""
    idx = np.flatnonzero((d["end"] // 4 == year) & np.isin(d["end"] % 4, (2,) if third else (0, 1)))
    return idx[tables(d, m)[0][d["country"][idx], d["end"][idx]] >= 0]


def run(year, member, third):
    """Parts of one half of PSANH at the third quarters of a year, or at the first and second."""
    import wide as wd

    warnings.filterwarnings("ignore")
    file = STORE / f"{year}-{member}-{'third' if third else 'others'}.npz"
    if file.exists():
        return
    d, m, plan = samples(), model(year), wd.layout("D")
    quarters, row, idx = (2,) if third else (0, 1), tables(d, m)[0], cases(d, m, year, third)
    f, path = network(d, m, int(member)) if member != "sarima" else (sarima(d, m), lambda cases, first, data: np.zeros((len(cases), len(plan[0]), 8, 4)))
    out = wd.explain(d, year, quarters, idx, plan, f, path, wd.FILLINGS if third else wd.FILLINGS[:1], 4096)
    if member == "sarima":
        out["path"] = out["stored"].copy()  # linear: both methods give the same parts
    np.savez(file, **out, has=np.isfinite(m["sarima"]).all(1)[row[d["country"][idx], d["end"][idx]]])
    print(file.name, flush=True)


def more_paths(year, member):
    """The path from the origins of the three draws that `run` only used for the exact parts, third quarters."""
    import robust as rb
    import wide as wd

    file = STORE / f"{year}-{member}-paths.npz"
    if file.exists():
        return
    d, plan = samples(), wd.layout("D")
    if member.isdigit():
        m = model(year)
        path = network(d, m, int(member))[1]
    else:
        import others as ot

        m = ot.model(year)
        path = (ot.ridge(d, m) if member == "ridge" else ot.lstnet(d, m, int(member[-3:])))[1]
    idx = cases(d, m, year, True)
    out, at = {f"path|{k}": np.zeros((len(idx), len(plan[0]), len(wd.PIECES), 4)) for k in rb.DRAWS}, {i: k for k, i in enumerate(idx)}
    for data, some, pool in wd.split(d, idx, 6, rb.past(d, year, 2)):
        got = wd.paths(path, some, wd.sources(data, year, 2, some, pool, wd.FILLINGS)[1], data, wd.PIECES)
        for k in out:
            out[k][[at[i] for i in some]] = got[k]
        with np.load(STORE / f"{year}-{member}-third.npz") as z:
            assert np.allclose(got["path"], z["path"][[at[i] for i in some]], atol=1e-6)
    np.savez(file, **out)
    print(file.name, flush=True)


def drawn(files, which):
    """The stored parts of one member by origin and then by year; third quarters alone bring the paths of the other draws."""
    q = [dict(np.load(STORE / f"{f}-{w}.npz")) | (dict(np.load(STORE / f"{f}-paths.npz")) if tuple(which) == ("third",) and "sarima" not in f else {}) for w in which for f in files]
    return {k: np.concatenate([a[k] for a in q]) for k in q[0] if all(k in a for a in q)}


# ---------------------------------------------------------------- readings

READS = ("total", "participation", "employment")  # what SARIMA reads


def whole(net, line, has):
    """The two halves joined as in the forecaster; `has` marks the cases with SARIMA."""
    return np.where(has.reshape(-1, *[1] * (net.ndim - 1)), (net + line) / 2, net)


def load(which=("third",), years=YEARS):
    """{"idx", "flows", "has", "network", "sarima", "mean"}; each part {filling, path, base, forecast}, by origin and then by year."""
    import robust as rb
    import wide as wd

    by = {m: drawn([f"{y}-{m}" for y in years], which) for m in (*map(str, SEEDS), "sarima")}
    line = by["sarima"]
    line |= {f"path|{k}": line[k] for k in rb.DRAWS if k in line and tuple(which) == ("third",)}  # linear: both methods give the same parts
    keys = [k for k in line if k not in ("idx", "flows", "has") and k in by[str(SEEDS[0])]]
    out = {k: line[k] for k in ("idx", "flows", "has")}
    out["sarima"] = wd.pooled({k: line[k] for k in keys})
    out["network"] = wd.pooled({k: np.mean([by[str(s)][k] for s in SEEDS], 0) for k in keys})
    keys = list(out["sarima"])
    return out | {"mean": {k: whole(out["network"][k], out["sarima"][k], out["has"]) for k in keys}}


def marks(p, names):
    """Parts of PSANH, whether both methods give their sign, whether each half that reads the input does too, and whether the sign holds in every other filling."""
    import wide as wd

    v, sign = p["mean"]["stored"], np.sign
    two = (sign(p["mean"]["path"]) == sign(v)) & (v != 0)
    reads = p["has"][:, None] & np.array([n in READS for n in names])[None]
    each = two & (sign(p["network"]["stored"]) == sign(v)) & (sign(p["network"]["path"]) == sign(v)) & (~reads[:, :, None, None] | (sign(p["sarima"]["stored"]) == sign(v)))
    return v, two, each, np.all([np.isnan(o) | (sign(o) == sign(v)) for o in wd.others(p["mean"])], 0) & (v != 0)


def pick(a, idx):
    """Rows of the arrays of `a` for the cases `idx`."""
    at = {i: k for k, i in enumerate(a["idx"])}
    rows = [at[i] for i in idx]
    return {k: {n: q[rows] for n, q in v.items()} if isinstance(v, dict) else v[rows] for k, v in a.items()}


def closer(ours, same, masks, co, year, h):
    """Mean over the groups of the rank correlation of our parts with those of PSANH, by what replaces an absent group."""
    import hybrid as hy
    import wide as wd

    groups = range(ours.shape[1])
    rho = lambda w, b: np.mean([wd.alike(w, ours[:, g, h], b[:, g, h]) for g in groups])  # noqa: E731
    return {"same replacement": hy.interval(lambda w: rho(w, same), co, year), "masks of the sister paper": hy.interval(lambda w: rho(w, masks), co, year),
            "difference": hy.interval(lambda w: rho(w, same) - rho(w, masks), co, year)}


def read():
    import json

    import common as cm
    import hybrid as hy
    import wide as wd

    d, names, h, last = cm.load(), wd.layout("D")[0], 3, 1
    m = {y: model(y) for y in YEARS}
    out = {"refits, largest distance to the stored forecasts": max(float(q["largest distance to the stored forecasts"]) for q in m.values())}
    p = load()
    idx = p["idx"]
    a = pick(wd.load("D"), idx)
    co, year = d["country"][idx], d["end"][idx] // 4
    out["cases"], out["with SARIMA"], out["years"] = len(idx), int(p["has"].sum()), [int(year.min()), int(year.max())]
    out["largest residual of the sum"] = float(np.abs(p["mean"]["stored"].sum((1, 2)) + p["mean"]["base"] - p["mean"]["forecast"]).max())
    out["integrated gradients, residual over the size of the change"] = float(np.abs(p["network"]["path"].sum((1, 2)) - (p["network"]["forecast"] - p["network"]["base"])).mean() / np.abs(p["network"]["forecast"] - p["network"]["base"]).mean())

    # (1) traceability, first to third quarters of 2023 to 2025
    z, years = np.load(wd.OLD / "psanh-parts.npz"), range(2023, 2026)
    theirs = dict(zip(z["key"], z["phi"]))
    q, o = load(("third", "others"), years), wd.load("D", ("third", "others"))
    key = lambda k: f"{d['names'][d['country'][k]]}|{d['end'][k]}"  # noqa: E731
    on = np.array(sorted(k for k in q["idx"] if key(k) in theirs))
    q, o = pick(q, on), pick(o, on)
    ours, every = wd.groups((o["trees"]["stored"] + o["timexer"]["stored"]) / 2, names)
    same, masks = wd.groups(q["mean"]["stored"], names)[0], np.stack([theirs[key(k)] for k in on])[:, [z["groups"].tolist().index(u) for u in every]]
    c, y, one = d["country"][on], d["end"][on] // 4, np.ones(len(on))
    out["traceability"] = {"origins": len(on)} | {n: closer(ours, same, masks, c, y, k) for n, k in (("one quarter", 0), ("four quarters", 3))}
    for n, k in (("one quarter", 0), ("four quarters", 3)):
        out["traceability"][n]["by group"] = {u: {w: {"rank correlation": float(wd.alike(one, ours[:, g, k], b[:, g, k])), "equal sign": float((np.sign(ours[:, g, k]) == np.sign(b[:, g, k])).mean())} for w, b in (("same replacement", same), ("masks of the sister paper", masks))} for g, u in enumerate(every)}
        out["traceability"][n]["mean part"] = {u: {"this forecaster": float(ours[:, g, k].mean()), "PSANH, same replacement": float(same[:, g, k].mean()), "PSANH, its masks": float(masks[:, g, k].mean())} for g, u in enumerate(every)}
        out["traceability"][n]["whole forecast, rank correlation"] = float(wd.alike(one, (o["trees"]["forecast"] + o["timexer"]["forecast"])[:, k], q["mean"]["forecast"][:, k]))

    # (2) agreement and reports, the six inputs that were read
    rows = json.loads((Path(__file__).parent / "observed.json").read_text())["rows"]
    at, asked = {r["case"]: k for k, r in enumerate(rows[::6])}, slice(0, 6)
    said = np.array([r["class"] == "documented" for r in rows]).reshape(-1, 6)[[at[f"{d['names'][i]}-{t}"] for i, t in zip(co, year)]]
    v, two, each, kept = marks(p, names)
    w, sure, stays = wd.marks(a)
    path = (a["trees"]["path"] + a["timexer"]["path"]) / 2
    equal, both = (np.sign(v) == np.sign(w))[:, asked, last, h], ((v != 0) & (w != 0))[:, asked, last, h]
    share = lambda s, on: (s[:, None] * on * said).sum() / (s[:, None] * on).sum()  # noqa: E731
    out["agreement and reports"] = {"reasons": int(both.sum()), "equal sign": float(equal[both].mean()), "documented": {"equal sign": float(said[equal & both].mean()), "opposite sign": float(said[~equal & both].mean())},
                                    "difference": hy.interval(lambda s: share(s, equal & both) - share(s, ~equal & both), co, year),
                                    "inside each input": hy.matched(equal[..., None], said[..., None], np.broadcast_to(np.arange(6)[None, :, None], (*equal.shape, 1)), both[..., None], co, year)["difference_at_equal_size"],
                                    "by input": {n: {"equal sign": float(equal[both[:, k], k].mean()), "documented": float(said[:, k].mean())} for k, n in enumerate(names[asked])}}

    # (3) described: how far each explanation can be trusted
    size = lambda x: np.abs(x[:, :, last, h])  # noqa: E731
    mean = lambda s, f, x: (s[:, None] * f[:, :, last, h] * (x[:, :, last, h] != 0)).sum() / (s[:, None] * (x[:, :, last, h] != 0)).sum()  # noqa: E731
    heavy = lambda s, f, x: s @ ((size(x) * f[:, :, last, h]).sum(1) / size(x).sum(1)) / s.sum()  # noqa: E731
    ours_two = (np.sign(path) == np.sign(w)) & (w != 0)
    out["reliability, last year, four quarters"] = {n: {who: hy.interval(lambda s: g(s, f, x), co, year) for who, f, x in (("PSANH", mine, v), ("this forecaster", other, w))} | {"PSANH minus this forecaster": hy.interval(lambda s: g(s, mine, v) - g(s, other, w), co, year)}
                                                    for n, g, mine, other in (("stable, share of the reasons", mean, kept, stays), ("both methods, share of the weight", heavy, two, ours_two), ("both methods and every member, share of the weight", heavy, each, sure))}
    out["weight by input, four quarters"] = {n: {"PSANH": float((np.abs(v[:, k, :, h]).sum(1) / np.abs(v[..., h]).sum((1, 2))).mean()), "this forecaster": float((np.abs(w[:, k, :, h]).sum(1) / np.abs(w[..., h]).sum((1, 2))).mean())} for k, n in enumerate(names)}
    out["last-year reasons, equal sign in both"] = {n: float((np.sign(v) == np.sign(w))[:, k, last, h][(v != 0)[:, k, last, h] & (w != 0)[:, k, last, h]].mean()) for k, n in enumerate(names)}
    out["rule"] = {"refits repeat the stored forecasts": out["refits, largest distance to the stored forecasts"] < .01, "same replacement brings the explanations closer": out["traceability"]["four quarters"]["difference"]["both"][0] > 0,
                   "agreement goes with the reports": out["agreement and reports"]["difference"]["both"][0] > 0}
    (Path(__file__).parent / "adopted.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    STORE.mkdir(exist_ok=True)
    if sys.argv[1] == "export":
        for y in sys.argv[3:]:
            export(sys.argv[2], int(y))
    elif sys.argv[1] == "run":
        from joblib import Parallel, delayed

        jobs = [(y, m, True) for m in (*map(str, SEEDS), "sarima") for y in [*YEARS][::-1]] + [(y, m, False) for m in (*map(str, SEEDS), "sarima") for y in [*YEARS][::-1]]
        Parallel(int(os.environ.get("JOBS", 18)))(delayed(run)(*j) for j in jobs)
    elif sys.argv[1] == "paths":
        from joblib import Parallel, delayed

        Parallel(int(os.environ.get("JOBS", 18)))(delayed(more_paths)(y, m) for m in (*map(str, SEEDS), *(f"lstnet{s}" for s in SEEDS), "ridge") for y in YEARS)
    else:
        read()
