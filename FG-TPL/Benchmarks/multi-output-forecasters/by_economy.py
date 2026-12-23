"""Trees by group that also know the economy, to separate what comes from the series and what from the response.

PYTHONPATH=../../../src python by_economy.py     Fixed in the task log (L37)."""
import json
import warnings
from pathlib import Path

import additive as ad
import agreed
import common as cm
import exact
import exact_read
import numpy as np
import tables
from exact_checks import boot


def model(d, part):
    from sklearn.ensemble import HistGradientBoostingRegressor

    tr, y = part
    s = cm.scales(d, tr, y)
    a, stats = tables.features(d, tr, None, True, s)
    own, context = ad.columns(a.shape[1] + 1)  # one more column of context: the economy, as categories
    allowed = [set(map(int, [*g, *context])) for g in own]
    t, models = y[tr] / s[d["country"][tr]][:, None], []
    for h in range(cm.H):
        ok = ~np.isnan(t[:, h])
        models.append(HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=1, random_state=0, interaction_cst=allowed, categorical_features=[a.shape[1]]).fit(np.column_stack([a, d["country"][tr]])[ok], t[ok, h]))
    return lambda at, idx: np.column_stack([m.predict(np.column_stack([tables.features(at, idx, stats, True, s)[0], at["country"][idx]])) for m in models]) * s[at["country"][idx]][:, None]


def one(year):
    warnings.filterwarnings("ignore")
    d = cm.load()
    p, back = cm.fold(d, year), exact.background(d, year)
    idx = p["test"][0]
    run, f, parts = model(d, p["train"]), np.empty((len(idx), cm.H)), np.empty((len(idx), len(cm.GROUPS), cm.H))
    for q in np.unique(d["end"][idx] % 4):
        m = d["end"][idx] % 4 == q
        f[m], parts[m], _ = ad.explain(run, d, idx[m], back[q])
    return idx, f, parts


if __name__ == "__main__":
    from joblib import Parallel, delayed
    from profiles import without

    d, e, two = cm.load(), exact.load(), exact.load(("tabicl", "timexer"))
    at, f, phi = {i: k for k, i in enumerate(e["idx"])}, np.empty_like(e["forecast"]), np.empty_like(e["phi"])
    for idx, a, b in Parallel(8)(delayed(one)(y) for y in exact.YEARS):
        j = [at[i] for i in idx]
        f[j], phi[j] = (2 * two["forecast"][j] + a) / 3, b
    co, year, i, res = e["country"], e["year"], e["idx"], {}
    q = np.abs(f - e["y"]) - np.abs(e["forecast"] - e["y"])
    ok = np.isfinite(q).all(1)
    res["path_error_minus_chosen"] = {"economies": boot(q[ok].mean(1)[:, None], co[ok])[0], "both": boot(q[ok].mean(1)[:, None], co[ok], year[ok])[0]}
    c = np.unique(co)
    region = np.array([e["group"][co == k][0] for k in c])
    early, late = (np.isin(year, r) for r in (range(2012, 2019), range(2019, 2026)))
    first = [cm.CHANNELS.index(g[0]) for g in list(cm.GROUPS.values())[1:]]
    level = d["x"][i][:, -1][:, first]
    change = level - d["x"][i][:, -5][:, first]
    move, far = np.nan_to_num(np.abs(change / np.nanstd(change, 0))), np.nan_to_num(np.abs((level - np.nanmean(level, 0)) / np.nanstd(level, 0)))
    size = lambda x, m: np.array([(lambda a: a / a.sum())(x[m & (co == k)].mean(0)) for k in c])
    prof = lambda p, h, m: exact_read.by_economy(p[m][:, 1:, h], co[m], c)
    for h in range(4):
        a, b = prof(phi, h, early), prof(phi, h, late)
        r = res[f"h{h + 1}"] = {"same_profiles_as_chosen": agreed.within(prof(phi, h, early | late), prof(e["phi"], h, early | late), region), "persistence": agreed.within(a, b, region),
                               "persistence_with_controls": agreed.within(without(a, size(move, early), size(far, early)), without(b, size(move, late), size(far, late)), region)}
        print(f"h{h + 1}", {k: (round(v["correlation"], 2), round(v["p_within_region"], 4)) for k, v in r.items()})
    print(res["path_error_minus_chosen"])
    (Path(__file__).resolve().parent / "by_economy.json").write_text(json.dumps(res, indent=1) + "\n")
