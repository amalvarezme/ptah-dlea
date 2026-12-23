"""A forecaster that is an exact sum by group of inputs, as accurate as the best mean of the comparison.

exact.py timexer | tabicl | additive     forecasts and bases of each member for every origin of 2012-2025 (tabicl in its own environment)
exact.py score                           joins them, checks the sum and writes exact.json

Mean of three members: TabICLv2 and TimeXer on the total unemployment rate only, and boosted trees that never join two groups (additive.py).
The first two depend on no other input, so they add to the part of the total and to no other one.  Given the context of a case (economy, region,
quarter, breaks, scale), the forecast is base + one function per group.  The composition was fixed after the results of additive.py and before
reading its error (task log, L26).  The background of a case is made of past origins of its own quarter."""
import json
import sys
import warnings
from pathlib import Path

import common as cm
import numpy as np

HERE, STORE = Path(__file__).resolve().parent, cm.CACHE / "multi-output-exact"
YEARS, BACKGROUND, MEMBERS = [*cm.DEV, *cm.TEST], 16, ("tabicl", "timexer", "additive")


def background(d, year):
    """Past origins of each quarter whose first target was known when the models of the year were trained."""
    known, rng = cm.fold(d, year)["train"][0], np.random.default_rng(year)
    return {q: rng.choice(k, min(BACKGROUND, len(k)), replace=False) for q in range(4) for k in [known[d["end"][known] % 4 == q]]}


def mixtures(d, idx, back):
    """Every case with its own windows and then with those of each background origin of its quarter."""
    at = np.repeat(idx, 1 + len(back[0]))
    src = np.concatenate([[i, *back[d["end"][i] % 4]] for i in idx])
    return at, {k: d[k][at] for k in ("brk", "country", "region", "end")} | {"x": d["x"][src], "names": d["names"], "regions": d["regions"]}


def split(p, n):
    """Forecast and base from the forecasts of `mixtures`."""
    p = p.reshape(n, -1, p.shape[1])
    return p[:, 0], p[:, 1:].mean(1)


def member(name, year):
    warnings.filterwarnings("ignore")
    file = STORE / f"{name}-{year}.npz"
    if file.exists():
        return
    d = cm.load()
    idx, back = cm.fold(d, year)["test"][0], background(d, year)
    _, z = mixtures(d, idx, back)
    if name == "additive":
        import additive as ad

        run, quarter = ad.fit(d, cm.fold(d, year)["train"]), d["end"][idx] % 4
        f, base, parts = np.empty((len(idx), cm.H)), np.empty((len(idx), cm.H)), np.empty((len(idx), len(cm.GROUPS), cm.H))
        for q in np.unique(quarter):
            m = quarter == q
            f[m], parts[m], base[m] = ad.explain(run, d, idx[m], back[q])
        np.savez(file, idx=idx, f=f, base=base, parts=parts)
        return
    if name == "timexer":
        import nets

        p = np.mean([nets.run("timexer/u", year, seed, z)[3] for seed in nets.SEEDS], 0)
    else:
        import tables

        p = tables.fit_predict("tabicl", False, d, cm.fold(d, year)["train"], np.arange(len(z["end"])), None, z)
    f, base = split(p, len(idx))
    np.savez(file, idx=idx, f=f, base=base)
    print(file.name, flush=True)


def load(members=MEMBERS):
    """Forecast, base and contributions [samples, groups, horizons] of the mean of the members."""
    d = cm.load()
    out = {"forecast": np.zeros(d["y"].shape), "base": np.zeros(d["y"].shape), "phi": np.zeros((len(d["y"]), len(cm.GROUPS), cm.H))}
    seen = np.zeros(len(d["y"]), bool)
    for y in YEARS:
        for m in members:
            q = np.load(STORE / f"{m}-{y}.npz")
            i = q["idx"]
            seen[i] = True
            out["forecast"][i] += q["f"] / len(members)
            out["base"][i] += q["base"] / len(members)
            if "parts" in q:
                out["phi"][i] += q["parts"] / len(members)
            else:
                out["phi"][i, 0] += (q["f"] - q["base"]) / len(members)
    i = np.flatnonzero(seen)
    return {k: v[i] for k, v in out.items()} | {"idx": i, "y": d["y"][i], "year": d["end"][i] // 4, "quarter": d["end"][i] % 4, "country": np.array(d["names"])[d["country"][i]], "group": d["group"][i]}


if __name__ == "__main__":
    STORE.mkdir(exist_ok=True)
    if sys.argv[1] != "score":
        from joblib import Parallel, delayed

        Parallel({"tabicl": 6, "timexer": 14, "additive": 8}[sys.argv[1]])(delayed(member)(sys.argv[1], y) for y in YEARS)
        sys.exit()
    import choose
    import score as sc

    d, pred, e = cm.load(), choose.with_combinations(sc.predictions(cm.CACHE / "multi-output")), load()
    gap = float(np.abs(e["base"] + e["phi"].sum(1) - e["forecast"]).max())
    stored = np.mean([pred["tabicl/u"], pred["timexer/u"], np.load(cm.CACHE / "multi-output-additive.npz")["forecast"]], 0)[e["idx"]]
    pred["exact"] = np.full(d["y"].shape, np.nan)
    pred["exact"][e["idx"]] = e["forecast"]
    pred["additive"] = np.load(cm.CACHE / "multi-output-additive.npz")["forecast"]
    res = {"largest_gap_of_the_sum": gap, "largest_change_against_stored_forecasts": float(np.abs(stored - e["forecast"]).max())}
    others = ["mean3/x", "mean3/u", "additive", "trees/x", "tabicl/x", "timexer/x", "ridge/u", "sarima", "no_change"]
    print("gap", gap, "against stored", res["largest_change_against_stored_forecasts"])
    for part, years in (("2012-2021", cm.DEV), ("2022-2025", cm.TEST)):
        out, err, n = sc.table(pred, d, years, ["exact", *others])
        res[part] = {"origins": n, "mae": {k: v["mae"] for k, v in out.items()}, "exact_minus": {b: {h: sc.interval(err["exact"][:, j] - err[b][:, j]) for h, j in (("h1", 0), ("h2", 1), ("h3", 2), ("h4", 3), ("path", 4))} for b in others}}
        print("##", part, n, {k: [round(x, 3) for x in v] for k, v in res[part]["mae"].items() if k in ("exact", "mean3/x")})
        for b, v in res[part]["exact_minus"].items():
            print(f"{b:10}", {h: [round(q, 3) for q in x] for h, x in v.items()})
    (HERE / "exact.json").write_text(json.dumps(res, indent=1) + "\n")
