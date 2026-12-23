"""Reads the stores of methods.py by the rule of L42 and writes methods.json.  PYTHONPATH=../../../src python methods_read.py"""
import json
from pathlib import Path

import common as cm
import exact
import joined
import numpy as np
from exact_checks import boot
from methods import INSIDE, STORE, YEARS

V = list(cm.GROUPS)
stack = lambda name, key, folder=STORE: np.concatenate([np.load(folder / f"{name}-{y}.npz")[key] for y in YEARS])


def unrestricted(kind):
    """Parts [cases, groups, horizons] of an unrestricted model by each method, on the same origins and background."""
    phi = np.concatenate([np.load(cm.CACHE / f"multi-output-shapley/{kind}-{y}.npz")["phi"] for y in YEARS])
    p = [np.load(joined.STORE / f"{kind}-{y}.npz") for y in YEARS]
    one, but = [], []
    for q in p:
        a = q["p"].reshape(len(q["idx"]), -1, cm.H)
        m = (a.shape[1] - 1) // (len(joined.KEEP) - 1)
        v = np.stack([a[:, j * m:(j + 1) * m].mean(1) for j in range(len(joined.KEEP) - 1)], 1)
        one.append(v[:, 1:7] - v[:, :1])
        but.append(a[:, -1:] - v[:, 7:])
    out = {"shapley": phi, "alone": np.concatenate(one), "occlusion": np.concatenate(but)}
    if kind != "tabicl":
        out["path"] = stack(kind, "path")
    if kind == "timexer":
        out["lrp"] = stack(kind, "lrp")
    return out


def compare(a, b):
    """Agreement between two readings of the same cases, five inputs other than total."""
    x, y = a[:, 1:], b[:, 1:]
    big = np.abs(x) >= np.quantile(np.abs(x), .5, 0, keepdims=True)
    return {"correlation": float(np.mean([np.corrcoef(x[:, j, h], y[:, j, h])[0, 1] for j in range(5) for h in range(4)])),
            "same_sign": float((np.sign(x) == np.sign(y)).mean()), "same_sign_larger_half": float((np.sign(x) == np.sign(y))[big].mean()),
            "same_first_input": float((np.abs(x).argmax(1) == np.abs(y).argmax(1)).mean()),
            "distance_over_size": float(np.abs(x - y).mean() / np.abs(x).mean())}


def planes(x, year):
    """Share of the variance of each part kept by one plane for the eight parts, and by two planes: own history and the five inputs."""
    from FG_TPL_Benchmark import evidence_biplot as eb

    out = {"one plane": [], "two planes": []}
    for y in np.unique(year):
        a = x[year == y]
        kept = lambda v: 1 - ((v - eb.recover(b, eb.place(b, v))) ** 2).sum(0) / ((v - v.mean(0)) ** 2).sum(0) if (b := eb.fit(v, v)) else None
        out["one plane"].append(kept(a))
        out["two planes"].append(np.concatenate([kept(a[:, :3]), kept(a[:, 3:])]))
    names = [*INSIDE, *V[1:]]
    return {k: dict(zip(names, np.mean(v, 0).tolist())) for k, v in out.items()}


def opened(own, year):
    """The part of the total split in level, changes of the last year and older changes."""
    phi = {n: stack(f"inside-{n}", "phi") for n in ("tabicl", "timexer", "additive")}
    mean = np.mean(list(phi.values()), 0)
    total = np.mean([stack(f"inside-{n}", "total") for n in phi], 0)
    size = np.abs(mean).mean(0)
    s = {"largest_gap_of_the_sum": float(np.abs(mean.sum(1) - total).max()), "gap_to_the_part_of_the_total": float(np.abs(total - own[:, 0]).max()),
                         "mean_size": {n: size[j].tolist() for j, n in enumerate(INSIDE)}, "mean_size_of_five_inputs_together": np.abs(own[:, 1:].sum(1)).mean(0).tolist(), "mean_size_of_each_input": np.abs(own[:, 1:]).mean(0).mean(0).tolist()}
    s["share_against_the_other_sign"] = float((np.sign(mean[:, 0]) != np.sign(mean[:, 1])).mean())
    s["members"] = {f"{a} and {b}": [[float(np.corrcoef(phi[a][:, j, h], phi[b][:, j, h])[0, 1]) for h in range(4)] for j in range(3)] for a, b in (("tabicl", "timexer"), ("tabicl", "additive"), ("timexer", "additive"))}
    s["timexer_methods"] = {m: {"correlation": [[float(np.corrcoef(phi["timexer"][:, j, h], p[:, j, h])[0, 1]) for h in range(4)] for j in range(3)], "same_sign": [float((np.sign(phi["timexer"][:, j]) == np.sign(p[:, j])).mean()) for j in range(3)], "gap_of_the_sum": float(np.abs(p.sum(1) - phi["timexer"].sum(1)).mean() / np.abs(phi["timexer"].sum(1)).mean())} for m, p in (("path", stack("own", "path")), ("lrp", stack("own", "lrp")))}
    s["kept_by_the_plane"] = {f"h{h + 1}": planes(np.column_stack([mean[..., h], own[:, 1:, h]]), year) for h in range(4)}
    return s


if __name__ == "__main__":
    d, res = cm.load(), {}
    idx = stack("trees", "idx")
    full = {k: unrestricted(k) for k in ("trees", "timexer", "tabicl")}
    full["mean of three"] = {m: np.mean([full[k][m] for k in ("trees", "timexer", "tabicl")], 0) for m in ("shapley", "alone", "occlusion")}
    full["trees and timexer"] = {m: (full["trees"][m] + full["timexer"][m]) / 2 for m in ("shapley", "alone", "occlusion", "path")}
    e = exact.load()
    at = {i: k for k, i in enumerate(e["idx"])}
    own = e["phi"][[at[i] for i in idx]]
    res["unrestricted"] = {k: {m: compare(v["shapley"], v[m]) for m in v if m != "shapley"} for k, v in full.items()}
    # additive trees: path over a grid against the exact part, both on the past origins of exact.py
    a = np.concatenate([(lambda q: q["parts"][np.isin(q["idx"], idx)])(np.load(exact.STORE / f"additive-{y}.npz")) for y in YEARS])
    gap = np.abs(stack("additive", "path") - a)
    res["exact_forecaster"] = {"largest_gap_between_path_and_exact_part": float(gap.max()), "mean_size_of_a_part": float(np.abs(a).mean())}
    # known parts
    K = [np.load(STORE / f"known-{y}.npz") for y in YEARS]
    ki, year = np.concatenate([k["idx"] for k in K]), np.concatenate([np.full(len(k["idx"]), y) for k, y in zip(K, YEARS)])
    sd = np.concatenate([np.full(len(k["idx"]), k["sd"]) for k in K])
    q = {n.replace("__", " "): np.concatenate([k[n] for k in K]) for n in K[0].files if n not in ("idx", "sd")}
    real = q.pop("real")
    for m, names in (("trees", ("shapley", "path", "alone", "occlusion")), ("timexer", ("shapley", "path", "lrp", "alone", "occlusion"))):
        q[f"{m} mean of all"] = np.mean([q[f"{m} {n}"] for n in names], 0)
        q[f"{m} mean of shapley and path" + (" and lrp" if m == "timexer" else "")] = np.mean([q[f"{m} {n}"] for n in names[:3 if m == "timexer" else 2]], 0)
    q["two models shapley"] = (q["trees shapley"] + q["timexer shapley"]) / 2
    miss = {n: np.abs(p - real).mean((1, 2)) / sd for n, p in q.items()}
    co = d["country"][ki]
    r = res["known"] = {"error_of_the_parts": {n: boot(v[:, None], co)[0] for n, v in miss.items()}, "mean_size_of_a_true_part": float((np.abs(real).mean((1, 2)) / sd).mean())}
    r["minus_shapley_of_the_same_model"] = {n: {"economies": boot((v - miss[n.split()[0] + " shapley"])[:, None], co)[0], "both": boot((v - miss[n.split()[0] + " shapley"])[:, None], co, year)[0]} for n, v in miss.items() if n.split()[0] in ("trees", "timexer") and not n.endswith(" shapley")}
    r["two_models_minus_trees"] = boot((miss["two models shapley"] - miss["trees shapley"])[:, None], co, year)[0]
    if all((STORE / f"inside-tabicl-{y}.npz").exists() for y in YEARS):
        res["inside"] = opened(own, d["end"][idx] // 4)
    (Path(__file__).resolve().parent / "methods.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(json.loads(json.dumps(res), parse_float=lambda x: round(float(x), 3))).replace("}, ", "},\n "))
