"""The inputs of PSANH for the explanation: reasons in its groups, exact, confirmed and stable.  Rule in the task log (L140), fixed before running.

wide.py run ARM [ARM ...]    B, D or E1 of inputs.py; one file for each year and member in the cache.  PYTHONPATH=../../../src
wide.py rest                 arm D, the other quarters of every year and the last-year part by quarter in 54 cases
wide.py whole ARM [ARM ...]   every quarter of every year of some arms, as the relations of full.py need them
wide.py first                transformer of arm D, third quarters, first draw of past origins; HIDE=0 PARTS=multi-output-unhidden trains it with no series hidden
wide.py last [ARM ...]       fourth-quarter origins by the model of the next year, as in psanh.py
wide.py export SISTER        parts by group stored for PSANH, read only
wide.py read                 writes wide.json

`run`, `rest` and `first` skip the files that exist and can be restricted: MEMBERS=net0,net1 YEARS=2012-2016,2024.  DEVICE=cuda evaluates the
transformer members on a GPU (keep JOBS small there); they are fitted on the CPU as everywhere, and the trees stay on it.

The parts nest in three levels, group of PSANH > input > piece, so the inputs of a group add up to its exact Shapley value.  An economy without
flows is explained with flows erased from the past origins too: what the case does not have gets a part of zero."""
import itertools
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import common as cm
import inputs as ip
import nets
import numpy as np
import quarters as qu
import robust as rb
import shapley as sh

STORE, OLD, NEW = cm.CACHE / os.environ.get("PARTS", "multi-output-equal"), cm.CACHE / "multi-output-wide", ("adult", "composition", "output", "prices", "expected growth", "sentiment", "vacancies", "protection", "union density", "self-employment", "job loss", "job finding", "inactivity")
FLOWS = {"p_EU": "job loss", "p_EI": "job loss", "p_UE": "job finding", "p_IE": "job finding", "p_UI": "inactivity", "p_IU": "inactivity"}
INPUT = {c: g for g, v in cm.GROUPS.items() for c in v} | {"une25": "adult", "share_adv": "composition", "share_int": "composition", "share_bas": "composition", "gdp": "output", "cpi": "prices"} | FLOWS
FURTHER = {"growth_ahead": "expected growth", "sentiment": "sentiment", "vacancies": "vacancies", "protection": "protection", "union": "union density", "self_employed": "self-employment"}
INPUT |= FURTHER
UNION = {"total": "own unemployment history", "youth": "youth and prime-age unemployment", "adult": "youth and prime-age unemployment", "participation": "participation and employment", "employment": "participation and employment",
         "long_term": "long-term unemployment share", "composition": "education composition", "education": "unemployment by education", "job loss": "labour-market flows", "job finding": "labour-market flows", "inactivity": "labour-market flows", "output": "output and prices", "prices": "output and prices"}
UNION |= {"expected growth": UNION["output"], "sentiment": UNION["output"], "vacancies": UNION["job finding"], **{n: UNION["composition"] for n in ("protection", "union density", "self-employment")}}  # L347: eight groups
ANSWERS = tuple(f for f in ("observed.json", "asked.json", "asked_growth.json", "asked_outlook.json") if (Path(__file__).resolve().parent / f).exists())  # what the reports say, one file for each set of questions
UNREAD = (() if "asked_growth.json" in ANSWERS else ("output", "prices")) + (() if "asked_outlook.json" in ANSWERS else tuple(FURTHER.values()))  # inputs that no report was read for: neither mentioned nor left out by a report


def answers():
    """Rows of each set of questions: one for each case and input, in the order of the cases."""
    return [json.loads((Path(__file__).resolve().parent / f).read_text())["rows"] for f in ANSWERS]

DATED = [[0], [1, 2, 3], [4], [5], [6], [7]]  # level, older, and the four quarters of the last year
PIECES, FILLINGS, RECENT = list(qu.PIECES.values()), ("stored", *rb.DRAWS, "near", "own"), range(2022, 2026)


def layout(arm):
    """Inputs of an arm, the input of each series and the inputs of each group of PSANH."""
    channels = [*cm.CHANNELS, *ip.ARMS[arm]]
    names = list(dict.fromkeys(INPUT[c] for c in channels))
    unions = list(dict.fromkeys(UNION[n] for n in names))
    return names, np.array([names.index(INPUT[c]) for c in channels]), [[k for k, n in enumerate(names) if UNION[n] == u] for u in unions], unions


def subsets(n):
    return np.array(list(itertools.product((False, True), repeat=n)), bool).reshape(2**n, n)


def masks(j, owner, unions, pieces=PIECES):
    """Atoms kept [other groups, other inputs of the group, pieces of `j`, atoms, series], and the weights of the first two."""
    g = next(k for k, u in enumerate(unions) if j in u)
    others, mates = [u for k, u in enumerate(unions) if k != g], [k for k in unions[g] if k != j]
    out, sib, own = subsets(len(others)), subsets(len(mates)), subsets(len(pieces))[:, ::-1]
    on = np.zeros((len(out), len(sib), len(own), qu.A, len(owner)), bool)
    for c, k in enumerate(owner):
        if k == j:
            for p, atoms in enumerate(pieces):
                on[..., atoms, c] = own[None, None, :, p, None]
        elif k in mates:
            on[..., c] = sib[None, :, mates.index(k), None, None]
        else:
            n = next((n for n, u in enumerate(others) if k in u), None)  # none for an input out of the game
            on[..., c] = True if n is None else out[:, n, None, None, None]
    return on, np.array([qu.w(k, len(unions)) for k in out.sum(1)]), np.array([qu.w(k, len(mates) + 1) for k in sib.sum(1)])


def blocks(f, d, at, back, on, size):
    """Forecasts of the windows of cases `at` with the atoms `on` kept and the rest from origins `back`, a block at a time: the trees are eight times faster so."""
    out = []
    for s in range(0, len(at), size):
        a, b, m = at[s:s + size], back[s:s + size], on[s:s + size]
        out.append(f({k: d[k][a] for k in ("brk", "country", "region", "end")} | {"x": qu.build([q[a] for q in d["atoms"]], [q[b] for q in d["atoms"]], m), "names": d["names"], "regions": d["regions"]}))
    return np.concatenate(out)


def parts(f, d, i, source, owner, unions, size=512, pieces=PIECES):
    """Nested values [inputs, pieces, horizons], base and forecast of case `i`; `source(on)` gives the origins [sets, r] that fill each mask."""
    out = np.zeros((owner.max() + 1, len(pieces), cm.H))
    for j in sorted(k for u in unions for k in u):
        on, w1, w2 = masks(j, owner, unions, pieces)
        flat = on.reshape(-1, qu.A, len(owner))
        src = source(flat)
        r = src.shape[1]
        v = f.quick(d, i, src, flat) if hasattr(f, "quick") else blocks(f, d, np.full(src.size, i), src.ravel(), np.repeat(flat, r, 0), size)
        v = v.reshape(*on.shape[:3], r, cm.H).mean(3)
        out[j] = qu.inside(np.einsum("o,s,osph->ph", w1, w2, v)[None], len(pieces))[0]
    return out, v[0, 0, 0], v[-1, -1, -1]


def split(d, idx, n_flows, known=None):
    """Cases with and without flows, each with the data and the past origins that it may use; without 16 `known` origins with flows, none is used."""
    if not n_flows:
        return lacking(d, idx, np.ones(len(d["end"]), bool))
    has = np.isfinite(d["x"][:, :, -n_flows:]).any((1, 2))
    if known is not None and has[known].sum() < sh.BACKGROUND:
        has = np.zeros(len(has), bool)
    bare = d | {"x": np.where(np.arange(d["x"].shape[2]) < d["x"].shape[2] - n_flows, d["x"], np.nan)}
    bare |= {"atoms": qu.atoms(bare["x"]), "erased": frozenset(FLOWS.values())}
    return [r for q, i, pool in ((d, idx[has[idx]], has), (bare, idx[~has[idx]], np.ones(len(has), bool))) if len(i) for r in lacking(q, i, pool)]


def lacking(d, idx, pool):
    """The cases by which of the further series they lack in the whole window; those series are erased from the past origins too (L347)."""
    channels = [*cm.CHANNELS, *ip.ARMS["D"]]
    if d["x"].shape[2] != len(channels):
        return [(d, idx, pool)]
    at = np.array([channels.index(c) for c in FURTHER])
    none, out = ~np.isfinite(d["x"][idx][:, :, at]).any(1), []
    for row in np.unique(none, axis=0):
        q, mine = d, idx[(none == row).all(1)]
        if row.any():
            q = d | {"x": np.where(np.isin(np.arange(len(channels)), at[row]), np.nan, d["x"])}
            q |= {"atoms": qu.atoms(q["x"]), "erased": d.get("erased", frozenset()) | {n for n, r in zip(FURTHER.values(), row) if r}}
        out.append((q, mine, pool))
    return out


def in_play(unions, names, data):
    """The groups without the inputs that `split` erased from this data: null players, whose part is zero."""
    kept = [[k for k in u if names[k] not in data.get("erased", ())] for u in unions]
    return [u for u in kept if u]


def sources(d, year, quarter, idx, pool, kinds):
    known = rb.past(d, year, quarter)
    known = known[pool[known]]
    take = lambda seed: np.random.default_rng(seed).choice(known, min(sh.BACKGROUND, len(known)), replace=False)
    first, fixed = take((year, quarter)), lambda b: lambda on: np.repeat(b[None], len(on), 0)
    out = {"stored": lambda i: fixed(first), "near": lambda i: lambda on: rb.nearest(d, i, known, on, len(first), first)}
    out |= {n: (lambda i, b=take((year, quarter, k)): fixed(b)) for k, n in enumerate(rb.DRAWS, 1)}
    mine = {i: known[d["country"][known] == d["country"][i]] for i in idx}
    out["own"] = lambda i: fixed(mine[i]) if len(mine[i]) >= rb.LEAST else None
    return first, {k: out[k] for k in kinds}


MEMBERS = {"trees": ("trees", None), **{f"net{k}": ("timexer", k) for k in range(3)}}


def paths(path, cases, fill, data, pieces):
    """The path from the origins of each draw, by piece: {"path": of the first, "path|draw1": ...}."""
    first = {k: s(cases[0])([0])[0] for k, s in fill.items() if k == "stored" or k in rb.DRAWS}  # a draw is the same for every case and mask
    atoms = {k: path(cases, b, data) for k, b in first.items()}
    return {"path" if k == "stored" else f"path|{k}": np.stack([v[:, :, p].sum(2) for p in pieces], 2) for k, v in atoms.items()}


def pooled(q):
    """The mean over the four draws of past origins as "stored" and "path", with the first draw as "draw0"; one draw stays as it is."""
    if not all(f"path|{k}" in q for k in rb.DRAWS):
        return q
    mean = lambda first, more: np.mean([q[first], *(q[k] for k in more)], 0)  # noqa: E731
    out = q | {"draw0": q["stored"], "stored": mean("stored", rb.DRAWS), "path": mean("path", [f"path|{k}" for k in rb.DRAWS])}
    return out | {"base": q["forecast"] - out["stored"].sum((1, 2))}


def others(q):
    """The other fillings at hand, those that a stable sign must keep."""
    return [q[k] for k in ("draw0", *FILLINGS[1:]) if k in q]


def explain(d, year, quarters, idx, plan, f, path, kinds, size, pieces=PIECES):
    """Parts, path, base and forecast of the cases `idx` of a year; `path(cases, origins, data)` gives parts by atom.  `d` carries its atoms."""
    names, owner, unions, _ = plan
    at, shape, n_flows = {i: k for k, i in enumerate(idx)}, (len(idx), len(names), len(pieces), cm.H), len(FLOWS) if "job loss" in names else 0
    out = {"idx": idx, "base": np.zeros((len(idx), cm.H)), "forecast": np.zeros((len(idx), cm.H))} | {k: np.full(shape, np.nan) for k in kinds} | {"path" if k == "stored" else f"path|{k}": np.zeros(shape) for k in kinds if k == "stored" or k in rb.DRAWS}
    out["flows"] = np.zeros(len(idx), bool)
    for q in quarters:
        for data, cases, pool in split(d, idx[d["end"][idx] % 4 == q], n_flows, rb.past(d, year, q)):
            played = in_play(unions, names, data)
            fill = sources(data, year, q, cases, pool, kinds)[1]
            out["flows"][[at[i] for i in cases]] = n_flows > 0 and "job loss" not in data.get("erased", ())
            for k, v in paths(path, cases, fill, data, pieces).items():
                out[k][[at[i] for i in cases]] = v
            for k, source in fill.items():
                for i in cases:
                    s = source(i)
                    if s is not None:
                        out[k][at[i]], base, full = parts(f, data, i, s, owner, played, size, pieces)
                        if k == "stored":
                            out["base"][at[i]], out["forecast"][at[i]] = base, full
    return out


def chosen(jobs, key):
    """The jobs of the members and years named in MEMBERS and YEARS; `key(job)` is (member, year).  Without them, every job."""
    members, years = os.environ.get("MEMBERS"), os.environ.get("YEARS")
    if members:
        members = members.split(",")
        if set(members) - set(MEMBERS):
            raise ValueError(f"unknown members {sorted(set(members) - set(MEMBERS))}")
    if years:
        years = {y for part in years.split(",") for y in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)}
    return [j for j in jobs if (not members or key(j)[0] in members) and (not years or key(j)[1] in years)]


def device(member):
    """Where a member is evaluated: DEVICE for a transformer member, the CPU for the trees."""
    return os.environ.get("DEVICE", "cpu") if MEMBERS[member][0] == "timexer" else "cpu"


def forecaster(arm, year, member):
    """Data of an arm, its layout, one fitted member with its path by atom, and the size of its blocks."""
    warnings.filterwarnings("ignore")
    plan, d = layout(arm), ip.data(arm)
    qu.OWNER, qu.K = plan[1], len(plan[0])  # the path of quarters.py reads the inputs of this arm
    d["atoms"] = qu.atoms(d["x"])
    kind, seed = MEMBERS[member]
    fitted, steps = dict(d), 16 if kind == "trees" else 24
    f, along = next((f, p) for _, f, p in qu.forecasters(fitted, year, seeds=(nets.SEEDS[seed or 0],), device=device(member), only=kind))

    def path(cases, first, data):
        fitted["x"] = data["x"]  # the path reads its windows from here
        out = along(cases, first, (steps,))[0][steps]
        fitted["x"] = d["x"]
        return out
    return d, plan, f, path, 512 if kind == "trees" else 4096


def run(arm, year, member, third, first=False):
    """Parts, path, base and forecast of one member at the third quarters of a year, or at its other quarters; only the first draw of past origins with `first`."""
    file = STORE / f"{arm}-{year}-{member}-{'third' if third else 'others'}.npz"
    if file.exists():
        return
    d, plan, f, path, size = forecaster(arm, year, member)
    quarters = (2,) if third else (0, 1, 3)
    idx = np.flatnonzero((d["end"] // 4 == year) & np.isin(d["end"] % 4, quarters))
    np.savez(file, **explain(d, year, quarters, idx, plan, f, path, FILLINGS if third and arm != "E1" and not first else FILLINGS[:1], size))
    print(file.name, flush=True)


def dates(year, member):
    """Arm D, the three cases of the year that quarters.py takes: exact parts and path with each quarter of the last year apart, to date that part."""
    file = STORE / f"D-{year}-{member}-dates.npz"
    if file.exists():
        return
    d, plan, f, path, _ = forecaster("D", year, member)
    idx = sh.cases(d, year)
    idx = idx[np.sort(np.random.default_rng(year).choice(len(idx), qu.SAMPLE, replace=False))]
    np.savez(file, **explain(d, year, (2,), idx, plan, f, path, FILLINGS[:1], 512, DATED))
    print(file.name, flush=True)


# ---------------------------------------------------------------- error on the cells of the sister paper

def last_quarter(arm, year, member):
    """Fourth-quarter origins of the year before, by the model of the year of their first target, as in psanh.py."""
    import gdp
    import tables
    import torch

    torch.set_num_threads(1)
    d, seed = ip.data(arm), MEMBERS[member][1]
    idx = np.flatnonzero(d["end"] == 4 * year - 1)
    return idx, tables.fit_predict("trees", True, d, cm.fold(d, year)["train"], idx) if seed is None else gdp.apply(gdp.net(d, year, nets.SEEDS[seed]), gdp.take(d, idx))


def error():
    """{arm: errors against the forecasters of the sister paper}, held-out cells, same cut and tests; and each arm against the six inputs."""

    import psanh as ps

    s, d = json.loads((ps.STORE / "sister.json").read_text()), cm.load()
    y, keys, last = s["outcomes"], [f"{d['names'][c]}|{e}" for c, e in zip(d["country"], d["end"])], d["x"][:, -1, :1]
    full = [k for k, v in y.items() if np.isfinite(np.array(v, float)).all()]
    one = {m: {k: abs(v - y[k][0]) for k, v in f.items() if k in y and np.isfinite(y[k][0])} for m, f in s["one quarter"].items()}
    path = {m: {k: float(ps.complete(f[k], y[k]).mean()) for k in full if k in f and np.isfinite(np.array(f[k], float)).all()} for m, f in s["path"].items()}
    out, miss = {}, {}
    for arm in ("A", *stored_arms()):
        f, z = np.load(ip.FORECASTS / f"{arm}.npz"), np.load(STORE / f"{arm}-last-quarter.npz")
        p = (f["trees"] + f["timexer"]) / 2
        p[z["idx"]] = (z["trees"] + z["timexer"]) / 2
        mine = dict(zip(keys, p + last))
        miss[arm] = {"one quarter": {k: float(ps.complete(mine[k], y[k])[0]) for k in one[ps.PSANH]}, "path": {k: float(ps.complete(mine[k], y[k]).mean()) for k in full}}
        out[arm] = {n: ps.view({ps.OURS: miss[arm][n], **rest}, [ps.OURS, *rest]) for n, rest in (("one quarter", one), ("path", path))}
        if arm != "A":
            out[arm]["minus the six inputs"] = {n: {"value": float(np.mean(list((g := {k: v - miss["A"][n][k] for k, v in miss[arm][n].items()}).values()))), "economies": ps.resampled(g, 0), "quarters": ps.resampled(g, 1)} for n in ("one quarter", "path")}
    return out


# ---------------------------------------------------------------- readings by the rule of L140

def export(root):
    """Parts by group stored by the sister paper for PSANH, mean of its seeds (read only)."""

    z = [np.load(f) for f in sorted((Path(root) / "implementations/unemployment-forecast/Unemployment-Forecast-Heldout/Results/e30/folds").glob("*.npz"))]
    seeds = [k for k in z[0].files if k.startswith("phi|")]
    np.savez(STORE / "psanh-parts.npz", key=np.concatenate([[f"{c}|{o}" for c, o in zip(a["country"], a["origin"])] for a in z]), groups=z[0]["groups"], phi=np.concatenate([np.mean([a[k] for k in seeds], 0) for a in z]))


def load(arm, which=("third",), others=RECENT):
    """{"idx", "flows", "trees" and "timexer": {filling, path, base, forecast}} of an arm, by origin and then by year; `others`: years of the other quarters."""
    one = lambda y, m, w: np.load(STORE / f"{arm}-{y}-{m}-{w}.npz")  # noqa: E731
    at = [(y, w) for w in which for y in (qu.YEARS if w == "third" else others)]
    by = {m: [one(y, m, w) for y, w in at] for m in MEMBERS}
    keys = [k for k in by["trees"][0].files if k not in ("idx", "flows") and all(k in a.files for a in by["trees"])]
    out = {k: np.concatenate([a[k] for a in by["trees"]]) for k in ("idx", "flows")}
    return out | {"trees": pooled({k: np.concatenate([a[k] for a in by["trees"]]) for k in keys}), "timexer": pooled({k: np.mean([np.concatenate([a[k] for a in by[f"net{n}"]]) for n in range(3)], 0) for k in keys})}


def six():
    """The stored parts of the six inputs in the form of `load`, third quarters."""
    import quarters_read as qr
    import robust_read as rr
    import triad as tr

    q, s = qr.load(), rr.load()
    out, r, at = {"idx": q["idx"]}, tr.readings(q), {i: k for k, i in enumerate(q["idx"])}  # the cases go by year, so their indices do not grow
    for m, name in (("trees", "trees"), ("timexer", "transformer")):
        out[m] = {"stored": q[f"{m}_owen"], "path": r[f"{name} path"]}
        for k in FILLINGS[1:]:
            out[m][k] = np.full(q[f"{m}_owen"].shape, np.nan)
            out[m][k][[at[i] for i in s[f"{k}_idx"]]] = s[f"{k}_{m}_owen"]
    return out


def marks(a):
    """Parts of the mean forecaster [cases, inputs, pieces, horizons], whether two methods and two members give one sign, and whether the sign holds in every other filling."""
    mean = {k: (a["trees"][k] + a["timexer"][k]) / 2 for k in a["trees"] if k in a["timexer"]}
    v = mean["stored"]
    sure = np.all([np.sign(a[m][k]) == np.sign(v) for m in ("trees", "timexer") for k in ("stored", "path")], 0) & (v != 0)
    return v, sure, np.all([np.isnan(o) | (np.sign(o) == np.sign(v)) for o in others(mean)], 0) & (v != 0)


def matched_groups(v, theirs, every):
    """Parts [cases, groups of `theirs`, horizons] in the order of `every`; a group that `theirs` does not have is nan."""
    return np.stack([v[:, theirs.index(u)] if u in theirs else np.full_like(v[:, 0], np.nan) for u in every], 1)


def groups(v, names):
    """Parts added into the seven groups of PSANH [cases, groups, horizons]; an absent group is nan."""
    total, every = v.sum(2), list(dict.fromkeys(UNION.values()))
    return np.stack([total[:, [k for k, n in enumerate(names) if UNION[n] == u]].sum(1) if any(UNION[n] == u for n in names) else np.full((len(v), cm.H), np.nan) for u in every], 1), every


def alike(w, a, b):
    """Correlation of the ranks of two sets of parts, with the cases weighted."""
    from scipy import stats

    a, b = stats.rankdata(a), stats.rankdata(b)
    a, b = a - w @ a / w.sum(), b - w @ b / w.sum()
    return (w * a) @ b / np.sqrt((w * a) @ a * ((w * b) @ b))


def stored_arms():
    """Arms with their parts in the cache; those of B, an intermediate step of the first version, were not computed again."""
    return tuple(a for a in ("B", "D") if (STORE / f"{a}-2008-trees-third.npz").exists())


def read():

    import hybrid as hy
    import robust_read as rr

    d, h, last = cm.load(), 3, 1
    base, arms = six(), {a: load(a) for a in (*stored_arms(), "E1")}
    idx, old = base["idx"], len(cm.GROUPS)
    assert all((a["idx"] == idx).all() for a in arms.values())
    co, year = d["country"][idx], d["end"][idx] // 4
    i = lambda f: hy.interval(f, co, year)  # noqa: E731
    mean = lambda z, on=None: i(lambda w: np.nansum(w * np.where(True if on is None else on, z, np.nan)) / (w * (~np.isnan(z) & (True if on is None else on))).sum())  # noqa: E731
    out = {"cases": len(idx), "error": error()}
    got = {"A": marks(base)} | {a: marks(arms[a]) for a in stored_arms()}
    names = {a: layout(a)[0] for a in stored_arms()}
    vE = (arms["E1"]["trees"]["stored"] + arms["E1"]["timexer"]["stored"]) / 2
    share = lambda v, on: np.abs(v[..., h][:, on]).sum((1, 2)) / np.abs(v[..., h]).sum((1, 2))  # noqa: E731
    v0, sure0, kept0 = (x[:, :, last, h] for x in got["A"])
    rows = json.loads((Path(__file__).parent / "observed.json").read_text())["rows"]
    said = np.array([r["class"] == "documented" for r in rows]).reshape(len(idx), old)
    for a in stored_arms():
        v, sure, kept = got[a]
        f = np.load(ip.FORECASTS / f"{a}.npz")
        full = (arms[a]["trees"]["forecast"] + arms[a]["timexer"]["forecast"]) / 2
        there = np.isfinite((f["trees"] + f["timexer"])[idx]).all(1)
        res = {"largest distance to the stored forecasts": float(np.abs(full - (f["trees"] + f["timexer"])[idx] / 2)[there].max()), "cases away from the stored forecasts": int((np.abs(full - (f["trees"] + f["timexer"])[idx] / 2) > 1e-5).any(1).sum()), "largest residual of the sum": float(np.abs(v.sum((1, 2)) + (arms[a]["trees"]["base"] + arms[a]["timexer"]["base"]) / 2 - full).max())}
        ll, size = v[:, :, last, h], np.abs(v[:, :, last, h])
        res["by input"] = {n: {"weight": float(share(v, [k]).mean()), "weight where it exists": float(share(v, [k])[v[:, k, :, h].any(1)].mean()), "last year, share confirmed": float(sure[:, k, last, h][ll[:, k] != 0].mean()), "last year, share stable": float(kept[:, k, last, h][ll[:, k] != 0].mean()),
                               "level, share confirmed": float(sure[:, k, 0, h][v[:, k, 0, h] != 0].mean()), "level, share stable": float(kept[:, k, 0, h][v[:, k, 0, h] != 0].mean())} for k, n in enumerate(names[a])}
        new = [k for k, n in enumerate(names[a]) if n in NEW]
        # the same inputs of another economy; in arm B only the two of ILOSTAT
        res["weight of the new inputs"] = mean(share(v, new))
        res["minus the same inputs of another economy"] = mean(share(v, new) - share(vE, new)) if a == "D" else None
        for k in new:
            res.setdefault("one by one, minus those of another economy", {})[names[a][k]] = mean(share(v, [k]) - share(vE, [names["D"].index(names[a][k])]), v[:, k, :, h].any(1) & vE[:, names["D"].index(names[a][k]), :, h].any(1))
        confirmed = lambda s, x: (np.abs(x) * s).sum(1) / np.abs(x).sum(1)  # noqa: E731
        res["six old inputs, last year"] = {"stable": {"six inputs": float(kept0.mean()), "arm": float(kept[:, :old, last, h].mean()), "difference": mean(kept[:, :old, last, h].mean(1) - kept0.mean(1))},
                                            "weight confirmed": {"six inputs": float(confirmed(sure0, v0).mean()), "arm": float(confirmed(sure[:, :old, last, h], ll[:, :old]).mean()), "difference": mean(confirmed(sure[:, :old, last, h], ll[:, :old]) - confirmed(sure0, v0))},
                                            "equal sign with the six inputs, share of their weight": float(((np.sign(ll[:, :old]) == np.sign(v0)) * np.abs(v0)).sum() / np.abs(v0).sum())}
        res["inputs no report was read for"] = [n for n in names[a] if n in UNREAD]
        res["all inputs, last year"] = {"weight confirmed": float(confirmed(sure[:, :, last, h], ll).mean()), "stable": float(kept[:, :, last, h][ll != 0].mean()), "weight documented by the reports read": float((size[:, :old] * said).sum(1).__truediv__(size.sum(1)).mean()), "weight documented, six inputs": float((np.abs(v0) * said).sum(1).__truediv__(np.abs(v0).sum(1)).mean()),
                                        "weight of inputs that no reading asked about": float((size[:, old:].sum(1) / size.sum(1)).mean())}
        out[a] = res
    out["against PSANH"] = traced(d, hy)
    ok = lambda a: {"error": all(out["error"][a]["minus the six inputs"][n]["value"] <= .02 and out["error"][a][n]["against " + next(iter(out["error"][a][n]["mae"]))]["PSANH"]["wilcoxon holm"] >= .05 for n in ("one quarter", "path")),  # noqa: E731
                    "new inputs carry reasons": (out[a]["minus the same inputs of another economy"] or min(out[a]["one by one, minus those of another economy"].values(), key=lambda q: q["both"][0]))["both"][0] > 0,
                    "not less reliable": all(out[a]["six old inputs, last year"][k]["difference"]["value"] >= -.05 for k in ("stable", "weight confirmed"))}
    out["rule"] = {a: ok(a) for a in stored_arms()}
    (Path(__file__).parent / "wide.json").write_text(json.dumps(out, indent=1) + "\n")


def traced(d, hy):
    """Parts by group against those of PSANH at the common origins, for the six inputs and both arms."""
    import robust_read as rr

    parts_file = next(p for p in (OLD / "psanh-parts.npz", STORE / "psanh-parts.npz") if p.exists())  # adopted.py exports to the first
    z, s = np.load(parts_file), rr.load()
    theirs, sums, every = dict(zip(z["key"], z["phi"])), {}, None
    for a in stored_arms():
        q = load(a, ("third", "others"))
        g, every = groups((q["trees"]["stored"] + q["timexer"]["stored"]) / 2, layout(a)[0])
        sums[a] = dict(zip(q["idx"], g))
    v = [(s[f"{r}_idx"], (s[f"{r}_trees_owen"] + s[f"{r}_timexer_owen"]) / 2) for r in ("stored", "q0", "q1", "q3")]
    sums["A"] = {k: x for i, p in v for k, x in zip(i, groups(p, list(cm.GROUPS))[0])}
    key = lambda k: f"{d['names'][d['country'][k]]}|{d['end'][k]}"  # noqa: E731
    idx = np.array(sorted(k for k in sums["D"] if key(k) in theirs and all(k in v for v in sums.values())))
    ref = matched_groups(np.stack([theirs[key(k)] for k in idx]), z["groups"].tolist(), every)
    have = [u for u in every if u in z["groups"].tolist()]
    co, year, x = d["country"][idx], d["end"][idx] // 4, {a: np.stack([g[k] for k in idx]) for a, g in sums.items()}
    out = {"origins": len(idx), "economies": len(set(co)), "groups that PSANH does not have": [u for u in every if u not in have]}
    for name, hs in (("one quarter", [0]), ("four quarters", [3]), ("mean of the horizons", range(4))):
        rho = lambda w, a, gs: np.mean([alike(w, x[a][:, g, k], ref[:, g, k]) for g in gs for k in hs])  # noqa: E731
        common = [k for k, u in enumerate(every) if u in ("own unemployment history", "long-term unemployment share", "unemployment by education")]
        i = lambda f: hy.interval(f, co, year)  # noqa: E731
        out[name] = {a: {u: {"rank correlation": float(rho(np.ones(len(idx)), a, [g])), "equal sign": float((np.sign(x[a][:, g][:, list(hs)]) == np.sign(ref[:, g][:, list(hs)])).mean())} for g, u in enumerate(every) if u in have and np.isfinite(x[a][:, g]).all()} for a in x}
        out[name]["shared groups, arm minus six inputs"] = {a: i(lambda w: rho(w, a, common) - rho(w, "A", common)) for a in stored_arms()}
        theirs_size = np.abs(ref[:, [every.index(u) for u in have]][:, :, list(hs)])
        out[name]["weight by group"] = {"PSANH": dict(zip(have, (theirs_size.sum(0) / theirs_size.sum((0, 1))).mean(1).tolist())), "D": dict(zip(every, (np.abs(x["D"][:, :, list(hs)]).sum(0) / np.abs(x["D"][:, :, list(hs)]).sum((0, 1))).mean(1).tolist()))}
    # added after the reading, so a description: the two papers fill an absent group differently, PSANH with means and this one with past origins
    pair, rank = [every.index("own unemployment history"), every.index("participation and employment")], lambda p, q: float(alike(np.ones(len(idx)), p, q))
    out["the reference"] = {f"{k + 1} quarters": {"sum of the parts, rank correlation": {a: rank(np.nansum(v[..., k], 1), np.nansum(ref[..., k], 1)) for a, v in x.items()},
                                                 "own history and participation with employment together": {a: rank(v[:, pair, k].sum(1), ref[:, pair, k].sum(1)) for a, v in x.items()},
                                                 "mean part of these two groups": {a: v[:, pair, k].mean(0).tolist() for a, v in (x | {"PSANH": ref}).items()},
                                                 "these two groups against each other": {a: rank(v[:, pair[0], k], v[:, pair[1], k]) for a, v in (x | {"PSANH": ref}).items()}} for k in range(4)}
    return out


if __name__ == "__main__":
    from joblib import Parallel, delayed

    if sys.argv[1] == "run":
        STORE.mkdir(exist_ok=True)
        jobs = [(a, y, m, True) for a in sys.argv[2:] for m in MEMBERS for y in [*qu.YEARS][::-1]] + [(a, y, m, False) for a in sys.argv[2:] if a != "E1" for m in MEMBERS for y in RECENT]
        jobs = chosen(jobs, lambda j: (j[2], j[1]))
        Parallel(int(os.environ.get("JOBS", 18)))(delayed(run)(*j) for j in jobs)
    elif sys.argv[1] == "nets":  # fits the networks of some arms and leaves them under NETS, for a machine that only evaluates them
        jobs = chosen([(a, y, m) for a in sys.argv[2:] for m in list(MEMBERS)[1:] for y in qu.YEARS], lambda j: (j[2], j[1]))
        Parallel(int(os.environ.get("JOBS", 18)))(delayed(lambda *j: len(forecaster(*j)))(*j) for j in jobs)
    elif sys.argv[1] == "whole":  # every quarter of every year of some arms: what the relations of full.py need
        STORE.mkdir(exist_ok=True)
        jobs = chosen([(a, y, m, third) for a in sys.argv[2:] for third in (True, False) for m in MEMBERS for y in [*qu.YEARS][::-1]], lambda j: (j[2], j[1]))
        Parallel(int(os.environ.get("JOBS", 18)))(delayed(run)(*j) for j in jobs)
    elif sys.argv[1] == "rest":  # what the text needs of arm D beyond `run`: the other quarters of every year and the dates of 54 cases
        jobs = [(run, ("D", y, m, False)) for m in MEMBERS for y in [*qu.YEARS][::-1]] + [(dates, (y, m)) for m in MEMBERS for y in qu.YEARS]
        jobs = chosen(jobs, lambda j: (j[1][2], j[1][1]) if j[0] is run else (j[1][1], j[1][0]))
        Parallel(int(os.environ.get("JOBS", 18)))(delayed(f)(*a) for f, a in jobs)
    elif sys.argv[1] == "first":  # the transformer of arm D, third quarters and first draw: with HIDE=0, whether a sign depends on hiding series
        STORE.mkdir(exist_ok=True)
        jobs = chosen([("D", y, m, True, True) for m in list(MEMBERS)[1:] for y in [*qu.YEARS][::-1]], lambda j: (j[2], j[1]))
        Parallel(int(os.environ.get("JOBS", 18)))(delayed(run)(*j) for j in jobs)
    elif sys.argv[1] == "last":
        years = {"A": range(2023, 2026), "B": range(2023, 2026), "P": range(2012, 2026), "D": range(2012, 2026), "Q": range(2023, 2026)}
        STORE.mkdir(exist_ok=True)
        jobs = [(a, y, m) for a in sys.argv[2:] or years for y in years[a] for m in MEMBERS]
        got = dict(zip(jobs, Parallel(int(os.environ.get("JOBS", 18)))(delayed(last_quarter)(*j) for j in jobs)))
        for a in sys.argv[2:] or years:
            by = lambda m: np.concatenate([got[a, y, m][1] for y in years[a]])  # noqa: E731
            np.savez(STORE / f"{a}-last-quarter.npz", idx=np.concatenate([got[a, y, "trees"][0] for y in years[a]]), trees=by("trees"), timexer=np.mean([by(f"net{k}") for k in range(3)], 0))
    elif sys.argv[1] == "export":
        export(sys.argv[2])
    else:
        read()
