"""Profiles of economies among the five inputs beyond the total: two hard tests, fixed in the task log (L35).

PYTHONPATH=../../../src python profiles.py"""
import json
from pathlib import Path

import agreed
import common as cm
import exact
import exact_read
import numpy as np


def centre(a):
    return a - a.mean(0)


def without(a, *others):
    """What is left of the centred profile `a` after a regression on the other centred profiles, apart for each input."""
    a, b = centre(a), np.stack([centre(o) for o in others], -1)
    return np.column_stack([a[:, j] - b[:, j] @ np.linalg.lstsq(b[:, j], a[:, j], rcond=None)[0] for j in range(a.shape[1])])


if __name__ == "__main__":
    d, e, z, res = cm.load(), exact.load(), np.load(agreed.FILE), {}
    co, year, i = e["country"], e["year"], e["idx"]
    c = np.unique(co)
    region = np.array([e["group"][co == k][0] for k in c])
    early, late = (np.isin(year, q) for q in (range(2012, 2019), range(2019, 2026)))
    first = [cm.CHANNELS.index(q[0]) for q in list(cm.GROUPS.values())[1:]]
    change = d["x"][i][:, -1][:, first] - d["x"][i][:, -5][:, first]
    move = np.nan_to_num(np.abs(change / np.nanstd(change, 0)))
    seen = np.array([[np.isfinite(change[q & (co == k)]).mean(0) for k in c] for q in (early, late)])
    complete = (seen.min(0) >= .9).all(1)
    level = d["x"][i][:, -1][:, first]
    far = np.nan_to_num(np.abs((level - np.nanmean(level, 0)) / np.nanstd(level, 0)))  # added after the first reading of this script
    size = lambda m, x=move: np.array([(lambda a: a / a.sum())(x[m & (co == k)].mean(0)) for k in c])
    s1, s2, l1, l2 = size(early), size(late), size(early, far), size(late, far)
    print("complete economies", complete.sum())
    for h in range(4):
        prof = lambda phi, m: exact_read.by_economy(phi[m][:, 1:, h], co[m], c)
        a, b = prof(e["phi"], early), prof(e["phi"], late)
        r = res[f"h{h + 1}"] = {}
        for tag, k in (("all", np.ones(len(c), bool)), ("complete", complete)):
            both = {n: prof(p, np.ones(len(co), bool))[k] for n, p in (("trees", e["phi"]), ("ridge", z["ridge"]), ("gam", z["gam"]))}
            r[tag] = {"persistence": agreed.within(a[k], b[k], region[k]), "size_of_changes": agreed.within(s1[k], s2[k], region[k]),
                      "profile_and_size": float(np.corrcoef(centre(a[k]).ravel(), centre(s1[k]).ravel())[0, 1]),
                      "persistence_without_size": agreed.within(without(a[k], s1[k]), without(b[k], s2[k]), region[k]),
                      "profile_and_level": float(np.corrcoef(centre(a[k]).ravel(), centre(l1[k]).ravel())[0, 1]),
                      "persistence_without_size_and_level": agreed.within(without(a[k], s1[k], l1[k]), without(b[k], s2[k], l2[k]), region[k]),
                      **{f"{x} and {y}": agreed.within(both[x], both[y], region[k]) for x, y in (("trees", "ridge"), ("trees", "gam"), ("ridge", "gam"))},
                      **{f"persistence_{n}": agreed.within(prof(z[n], early)[k], prof(z[n], late)[k], region[k]) for n in ("ridge", "gam")}}
            print(f"h{h + 1}", tag, {n: (round(v["correlation"], 2), round(v["p_within_region"], 4)) if isinstance(v, dict) else round(v, 2) for n, v in r[tag].items()})
    # the same agreement between the unrestricted families, on third-quarter origins of 2012-2025 (Shapley values computed afterwards)
    import explain as ex

    free = {k: ex.load((k,)) for k in ("trees", "timexer", "tabicl")}
    at = {j: k for k, j in enumerate(i)}
    m = np.isin(free["trees"]["idx"], i)
    j = np.array([at[k] for k in free["trees"]["idx"][m]])
    for h in range(4):
        f = {k: exact_read.by_economy(v["phi"][m][:, 1:, h], v["country"][m], c) for k, v in free.items()}
        g = {k: exact_read.by_economy(v[j][:, 1:, h], co[j], c) for k, v in (("trees", e["phi"]), ("ridge", z["ridge"]), ("gam", z["gam"]))}
        res[f"h{h + 1}"]["third_quarters"] = {t: {f"{x} and {y}": agreed.within(q[x], q[y], region) for x, y in ((a, b) for n, a in enumerate(q) for b in list(q)[n + 1:])} for t, q in (("unrestricted", f), ("exact", g))}
        print(f"h{h + 1}", {t: {n: (round(v["correlation"], 2), round(v["p_within_region"], 4)) for n, v in q.items()} for t, q in res[f"h{h + 1}"]["third_quarters"].items()})
    (Path(__file__).resolve().parent / "profiles.json").write_text(json.dumps(res, indent=1) + "\n")
