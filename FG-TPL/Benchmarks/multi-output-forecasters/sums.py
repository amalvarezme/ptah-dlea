"""Other ways to an exact sum by group, beside the chosen one: ridge, and boosted trees in which every feature enters alone.

PYTHONPATH=../../../src python sums.py     Fixed in the task log (L30); reported, not used to choose."""
import json
import warnings
from pathlib import Path

import additive as ad
import choose
import common as cm
import exact
import numpy as np
import score as sc
import tables
from exact_checks import boot


def gam_model(d, part):
    from sklearn.ensemble import HistGradientBoostingRegressor

    tr, y = part
    s = cm.scales(d, tr, y)
    a, stats = tables.features(d, tr, None, True, s)
    t = y[tr] / s[d["country"][tr]][:, None]
    models = [HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=1, random_state=0, interaction_cst="no_interactions").fit(a[ok], t[ok, h]) for h in range(cm.H) for ok in [~np.isnan(t[:, h])]]
    return lambda at, idx: np.column_stack([m.predict(tables.features(at, idx, stats, True, s)[0]) for m in models]) * s[at["country"][idx]][:, None]


def gam(year):
    warnings.filterwarnings("ignore")
    d = cm.load()
    p = cm.fold(d, year)
    idx = p["test"][0]
    return idx, gam_model(d, p["train"])(d, idx)


if __name__ == "__main__":
    from joblib import Parallel, delayed

    d, pred, e = cm.load(), choose.with_combinations(sc.predictions(cm.CACHE / "multi-output")), exact.load()
    alone = np.full(d["y"].shape, np.nan)
    for i, p in Parallel(10)(delayed(gam)(y) for y in [*cm.DEV, *cm.TEST]):
        alone[i] = p
    other = pred["tabicl/u"] + pred["timexer/u"]
    f = {"ridge by group": (other + pred["ridge/x"]) / 3, "every lag alone": (other + alone) / 3, "two members on the total only": other / 2}
    res = {}
    for part, years in (("2012-2021", cm.DEV), ("2022-2025", cm.TEST)):
        m = np.isin(e["year"], [*years])
        for n, p in f.items():
            a = np.abs(p[e["idx"]] - e["y"])
            q = np.abs(e["forecast"] - e["y"]) - a
            full = np.isfinite(q).all(1)
            r = res.setdefault(part, {}).setdefault(n, {})
            for k, v, w in [*((f"h{h + 1}", q[:, h], a[:, h]) for h in range(4)), ("path", np.where(full, q.mean(1), np.nan), np.where(full, a.mean(1), np.nan))]:
                ok = m & np.isfinite(v)
                r[k] = {"mae": boot(w[ok, None], e["country"][ok], draws=2)[0][0], "exact_minus_it": boot(v[ok, None], e["country"][ok])[0], "both": boot(v[ok, None], e["country"][ok], e["year"][ok])[0]}
            print(part, n, {k: [round(x, 3) for x in (v["mae"], *v["exact_minus_it"], *v["both"][1:])] for k, v in r.items()})
    (Path(__file__).resolve().parent / "sums.json").write_text(json.dumps(res, indent=1) + "\n")
