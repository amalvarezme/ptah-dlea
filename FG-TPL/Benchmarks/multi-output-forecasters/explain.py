"""What the adopted forecaster uses, by input, economy and region, and whether it agrees with the stored reports.

PYTHONPATH=../../../src python explain.py [trees timexer tabicl]     The analysis was fixed in the task log (L18) before any value was computed."""
import json
import sys
from pathlib import Path

import common as cm
import numpy as np
import pandas as pd
import shapley as sh

HERE, ROOT = Path(__file__).resolve().parent, Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(HERE.parent / "evidence-joint-biplot")]
import study as st

from FG_TPL_Benchmark import evidence_biplot as eb
from FG_TPL_Benchmark import evidence_rag as er

st.CACHE = cm.CACHE
PARTS, PERMUTATIONS, V = ("trees", "timexer", "tabicl"), 1999, list(cm.GROUPS)
READ = {"four_quarters": lambda a: a[..., 3], "mean_of_path": lambda a: a.mean(-1)}
STUDIES = [("recent", "claude-opus-5-6"), ("recent", "gpt-6.3-astra"), ("recent", "both"), ("historical", "claude-opus-5-6")]


def load(parts=PARTS):
    """Contributions [cases, groups, horizons] of the mean of the models, with the direction in which each input moved."""
    d, out = cm.load(), {}
    for y in sh.YEARS:
        f = [np.load(cm.CACHE / f"multi-output-shapley/{p}-{y}.npz") for p in parts]
        assert all(np.array_equal(f[0]["back"], q["back"]) for q in f)
        for k in ("phi", "base", "forecast", "half"):
            out.setdefault(k, []).append(np.mean([q[k] for q in f], 0) if k != "half" else np.moveaxis(np.mean([q[k] for q in f], 0), 0, -1))
        out.setdefault("idx", []).append(f[0]["idx"])
    out = {k: np.concatenate(v) for k, v in out.items()}
    i = out["idx"]
    first = [cm.CHANNELS.index(c[0]) for c in cm.GROUPS.values()]
    change = d["x"][i][:, -1, first] - d["x"][i][:, -5, first]
    return out | {"y": d["y"][i], "year": d["end"][i] // 4, "country": np.array(d["names"])[d["country"][i]], "group": d["group"][i], "word": np.array([[eb.direction(c) for c in r] for r in change])}


def effects(e, phi, year):
    """Mean contribution of each input in earlier years, for each direction in which it had moved."""
    m = e["year"] < year
    return {v: {w: float(phi[m, k][e["word"][m, k] == w].mean()) if (e["word"][m, k] == w).any() else 0.0 for w in ("rise", "fall", "stable")} for k, v in enumerate(V)}


def with_reports(e, phi, name, reader):
    P, said, _, _ = st.load(name, reader)
    at = {(c, y): i for i, (c, y) in enumerate(zip(e["country"], e["year"]))}
    i = np.array([at[c["country"], c["end"] // 4] for c in P])
    eff = {y: effects(e, phi, y) for y in np.unique(e["year"][i])}
    return i, said, np.array([eb.report_vector(s, eff[y]) for s, y in zip(said, e["year"][i])])


def within(a, by):
    return a - np.array([a[by == t].mean(0) for t in by])


def agreement(phi, doc, year, co):
    rng, out = np.random.default_rng(0), {}
    for name, cols in (("all_inputs", range(6)), ("without_total", range(1, 6)), ("without_total_and_employment", [1, 2, 3, 5]), *((v, [k]) for k, v in enumerate(V))):
        a, b = (within(q[:, list(cols)].sum(1), year) for q in (phi, doc))
        if b.std() < 1e-9:
            continue
        null = []
        for _ in range(PERMUTATIONS if len(cols) > 1 else 0):
            p = np.arange(len(a))
            for t in np.unique(year):
                p[year == t] = rng.permutation(p[year == t])
            null.append(st.corr(a, b[p]))
        out[name] = {"corr_ci": st.boot_corr(a, b, co)} | ({"p": float((1 + sum(np.array(null) >= st.corr(a, b))) / (PERMUTATIONS + 1))} if null else {})
    return out


def share(phi):
    return (np.abs(phi) / np.abs(phi).sum(1, keepdims=True)).mean(0)


def profile(e, phi, years):
    m = np.isin(e["year"], list(years))
    by = {c: share(phi[m & (e["country"] == c)]).tolist() for c in np.unique(e["country"][m])}
    region = {c: e["group"][e["country"] == c][0] for c in by}
    test = er.group_test(pd.DataFrame(by, V).T, region)
    odd = [np.array([share(phi[m & (e["country"] == c) & (e["year"] % 2 == r)]) for c in by]) for r in (0, 1)]
    test |= {"same_economy_other_years": st.corr(*((q - q.mean(0)).ravel() for q in odd))}  # does an economy keep what is particular to it?
    return {"group_test": test, "all": np.mean(list(by.values()), 0).tolist(), "economies": by, "regions": {r: np.mean([by[c] for c in by if region[c] == r], 0).tolist() for r in sorted(set(region.values()))}}


if __name__ == "__main__":
    parts = sys.argv[1:] or PARTS
    e, res = load(parts), {}
    a, b = (e["half"][..., j] for j in (0, 1))
    res["split_half_corr"] = {v: st.corr(a[:, k, 3], b[:, k, 3]) for k, v in enumerate(V)}
    for q, read in READ.items():
        phi, r = read(e["phi"]), {}
        r["share_2012_2025"] = profile(e, phi, range(2012, 2026))
        for name, reader in STUDIES:
            i, said, doc = with_reports(e, phi, name, reader)
            r[f"{name} / {reader}"] = {"agreement": agreement(phi[i], doc, e["year"][i], e["country"][i]), "planes": st.planes(phi[i], doc),
                                       "neighbourhoods": [st.planes(phi[i][m], doc[m]) for m in (eb.neighbourhoods(phi[i], 3).labels_ == g for g in range(3)) if m.sum() > 5],
                                       "held_out": {n: eb.held_out(phi[i], e["country"][i], 1, t) for n, t in (("free", None), ("joint", doc))}}
        res[q] = r
    if tuple(parts) == PARTS:
        (HERE / "explain.json").write_text(json.dumps(res, indent=1) + "\n")
    short = lambda o: json.dumps(json.loads(json.dumps(o), parse_float=lambda x: round(float(x), 2)))
    print("split halves", short(res["split_half_corr"]))
    for q in READ:
        print("##", q, "share", dict(zip(V, np.round(res[q]["share_2012_2025"]["all"], 2))))
        print("   ", short(res[q]["share_2012_2025"]["group_test"]))
        for g, v in res[q]["share_2012_2025"]["regions"].items():
            print("   ", g, np.round(v, 2))
        for s, v in res[q].items():
            if "/" in s:
                print("  #", s, *(f"\n     {k}: {short(w)}" for k, w in v["agreement"].items()), "\n     joint", short(v["planes"]["joint"]), "free", short(v["planes"]["free"]), "\n     near", short([n["joint"] for n in v["neighbourhoods"]]), "held out", short(v["held_out"]))
