"""Checks after the review of the fourth draft (task log, L34).

PYTHONPATH=../../../src python judged.py origins     sharing with four other draws of past origins (stored)
PYTHONPATH=../../../src python judged.py             everything else, writes judged.json"""
import json
import sys
from pathlib import Path

import additive as ad
import agreed
import choose
import common as cm
import exact
import exact_read
import numpy as np
import score as sc
from exact_checks import boot

V, STORE, DRAWS = list(cm.GROUPS), cm.CACHE / "multi-output-exact", 4
PERIODS = {"2012-2021": range(2012, 2022), "2022-2025": range(2022, 2026), "2012-2025": range(2012, 2026)}


def excess(phi, same, target, bins=10):
    """Saving of shared minus other parts per case, less what labels exchanged within input and size would give on average."""
    ok = ~np.isnan(target)
    g = phi[ok][:, 1:] * (2 * target[ok] - phi[ok].sum(1))[:, None]
    s, out = same[ok].astype(float), np.full(len(target), np.nan)
    rank = np.abs(phi[ok][:, 1:]).argsort(0).argsort(0) * bins // ok.sum()
    rate = np.zeros_like(s)
    for j in range(g.shape[1]):
        n = np.bincount(rank[:, j], minlength=bins)
        rate[:, j] = (np.bincount(rank[:, j], s[:, j], bins) / n)[rank[:, j]]
    out[ok] = (2 * g * (s - rate)).sum(1)
    return out


def origins(draw):
    """Parts of the third member of the three sums with another draw of past origins."""
    import warnings

    import tables
    from sums import gam_model

    warnings.filterwarnings("ignore")
    d, out = cm.load(), []
    year, seed = draw
    known, rng = cm.fold(d, year)["train"][0], np.random.default_rng([year, seed + 1])  # [year, 0] would repeat the first draw
    p, idx = cm.fold(d, year), cm.fold(d, year)["test"][0]
    va, yv = p["valid"]
    penalty = min(tables.PENALTIES, key=lambda q: np.nanmean(np.abs(tables.fit_predict("ridge", True, d, p["inner"], va, q) - yv[va])))
    runs = [ad.fit(d, p["train"]), lambda at, i: tables.fit_predict("ridge", True, d, p["train"], i, penalty, at), gam_model(d, p["train"])]
    back = {q: rng.choice(known[d["end"][known] % 4 == q], exact.BACKGROUND, replace=False) for q in range(4)}
    for run in runs:
        parts = np.empty((len(idx), len(V), cm.H))
        for q in np.unique(d["end"][idx] % 4):
            m = d["end"][idx] % 4 == q
            parts[m] = ad.explain(run, d, idx[m], back[q])[1]
        out.append(parts / 3)  # one member of three
    return year, seed, idx, np.stack(out)


def two(x, e, m):
    ok = m & np.isfinite(x)
    a = x[ok, None]
    return {"economies": boot(a, e["country"][ok])[0], "both": boot(a, e["country"][ok], e["year"][ok])[0]}


if __name__ == "__main__":
    if sys.argv[1:] == ["origins"]:
        from joblib import Parallel, delayed

        e = exact.load()
        at, out = {i: k for k, i in enumerate(e["idx"])}, np.empty((DRAWS, 3, *e["phi"].shape))
        for _, s, idx, parts in Parallel(10)(delayed(origins)((y, s)) for y in exact.YEARS for s in range(DRAWS)):
            out[s][:, [at[i] for i in idx]] = parts
        np.savez(STORE / "other-origins.npz", parts=out)
        sys.exit()
    d, e, z, res = cm.load(), exact.load(), np.load(agreed.FILE), {}
    y, year, co, i = e["y"], e["year"], e["country"], e["idx"]
    pred = choose.with_combinations(sc.predictions(cm.CACHE / "multi-output"))
    own = e["base"] + e["phi"][:, 0]
    f = {"exact": e["forecast"], "unrestricted": pred["mean3/x"][i], "rate_only_mean": pred["mean3/u"][i], "two_members": (pred["tabicl/u"] + pred["timexer/u"])[i] / 2, "own_history": own, "base": e["base"], "no_change": np.zeros_like(y)}
    pairs = [("exact", "two_members"), ("exact", "rate_only_mean"), ("rate_only_mean", "unrestricted"), ("exact", "own_history"), ("base", "no_change"), ("own_history", "no_change")]
    full = np.isfinite(y).all(1)
    path = lambda q: np.where(full, q.mean(1), np.nan)
    for name, ys in PERIODS.items():
        m = np.isin(year, list(ys))
        r = res[name] = {"mae": {k: [*(two(np.abs(p - y)[:, h], e, m)["economies"][0] for h in range(4)), two(path(np.abs(p - y)), e, m)["economies"][0]] for k, p in f.items()}}
        for a, b in pairs:
            q = np.abs(f[a] - y) - np.abs(f[b] - y)
            r[f"{a} - {b}"] = {**{f"h{h + 1}": two(q[:, h], e, m) for h in range(4)}, "path": two(path(q), e, m)}
        r["squared_saved_by_five_against_own_history"] = {f"h{h + 1}": two(((y - own) ** 2 - (y - e["forecast"]) ** 2)[:, h], e, m) for h in range(4)}
        r["squared_saved_against_no_change"] = {f"h{h + 1}": two((y ** 2 - (y - e["forecast"]) ** 2)[:, h], e, m) for h in range(4)}
    # third member alone
    two_only = exact.load(("tabicl", "timexer"))["phi"] * 2 / 3
    third = [e["phi"] - two_only, z["ridge"] - two_only, z["gam"] - two_only]
    c, names = np.unique(co), ("trees", "ridge", "gam")
    res["third_member"] = {f"h{h + 1}": {"weight": {n: exact_read.by_economy(p[..., h], co, c).mean(0).tolist() for n, p in zip(names, third)}, "correlation": {f"{names[a]}-{names[b]}": [float(np.corrcoef(third[a][:, j, h], third[b][:, j, h])[0, 1]) for j in range(6)] for a, b in ((0, 1), (0, 2), (1, 2))}} for h in range(4)}
    # sharing beyond size, with the shocks of economies and years
    everything = np.ones(len(y), bool)
    same = agreed.split([e["phi"], z["ridge"], z["gam"]])[3]
    others = np.load(STORE / "other-origins.npz")["parts"]
    res["sharing_beyond_size"] = {}
    for tag, parts, s in [("first draw", e["phi"], same)] + [(f"draw {k + 2}", np.concatenate([(two_only + q[0])[:, :1], q[0][:, 1:]], 1), (np.sign(q[:, :, 1:]) == np.sign(q[0][:, 1:])).all(0)) for k, q in enumerate(others)]:
        t = y - (e["forecast"] - parts.sum(1))
        x = np.stack([excess(parts[..., h], s[..., h], t[:, h]) for h in range(4)], 1)
        res["sharing_beyond_size"][tag] = {**{f"h{h + 1}": two(x[:, h], e, everything) for h in range(4)}, "mean": two(path(x), e, everything), "same_label_as_first": float((s == same).mean())}
    # profiles among the five inputs
    first = [cm.CHANNELS.index(q[0]) for q in cm.GROUPS.values()]
    seen = np.isfinite(d["x"][i][:, -1][:, first]) & np.isfinite(d["x"][i][:, -5][:, first])
    early, late = (np.isin(year, q) for q in (range(2012, 2019), range(2019, 2026)))
    region = np.array([e["group"][co == k][0] for k in c])
    share = np.array([[seen[q & (co == k)].mean(0) for k in c] for q in (early, late)])
    complete = (share.min(0) >= .9).all(1)
    res["observed_share"] = {k: share[:, j].min(0).round(3).tolist() for j, k in enumerate(c)}
    res["profiles_of_five"] = {"complete_economies": c[complete].tolist()}
    for h in range(4):
        a, b = (exact_read.by_economy(e["phi"][q][:, 1:, h], co[q], c) for q in (early, late))
        res["profiles_of_five"][f"h{h + 1}"] = {"all": agreed.within(a, b, region), "complete": agreed.within(a[complete], b[complete], region[complete])}
    (Path(__file__).resolve().parent / "judged.json").write_text(json.dumps(res, indent=1) + "\n")
    show = lambda v: json.dumps(json.loads(json.dumps(v), parse_float=lambda q: round(float(q), 3)))
    for name in PERIODS:
        for k, v in res[name].items():
            print(name, k, show(v))
    for k in ("third_member", "sharing_beyond_size", "profiles_of_five"):
        for a, v in res[k].items():
            print(k, a, show(v))
    print({k: v for k, v in res["observed_share"].items() if min(v) < .9})
