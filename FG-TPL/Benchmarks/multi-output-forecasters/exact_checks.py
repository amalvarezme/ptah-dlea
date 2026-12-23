"""Three checks of the exact explanation, fixed in the task log (L28) before computing them.

PYTHONPATH=../../../src python exact_checks.py posthoc | retrain | known | accuracy

posthoc   exact parts against the Shapley values computed afterwards for the mean of the full models, on the same origins
retrain   additive trees trained again without each group, against the saving read from the explanation
known     a target built from real windows with known parts: which explanation recovers them?
accuracy  differences of absolute error of the exact forecaster, resampling economies and years (added after exact.json)"""
import json
import sys
import warnings
from pathlib import Path

import additive as ad
import common as cm
import numpy as np
import shapley as sh

HERE, V = Path(__file__).resolve().parent, list(cm.GROUPS)
NULL = [V.index(k) for k in ("participation", "employment", "long_term")]


def boot(a, unit, year=None, draws=2000):
    """Mean of the columns of `a` with equal economies; interval over economies, or over economies and years."""
    (_, u), t = np.unique(unit, return_inverse=True), np.zeros(len(a), int) if year is None else np.unique(year, return_inverse=True)[1]
    rng, one = np.random.default_rng(0), np.ones(len(a))
    draw = lambda k: np.bincount(rng.integers(0, k.max() + 1, k.max() + 1), minlength=k.max() + 1)[k].astype(float)

    def mean(wu, wt):
        n = np.bincount(u, wt, u.max() + 1)
        w = wu * wt / np.where(n > 0, n, 1)[u]
        return w @ a / w.sum()

    q = np.percentile([mean(draw(u), one if year is None else draw(t)) for _ in range(draws)], [2.5, 97.5], axis=0)
    return np.stack([mean(one, one), *q], -1).tolist()


def posthoc():
    import direct
    import exact
    import explain as ex

    a, b, res = ex.load(), exact.load(), {}
    keep = np.isin(a["idx"], b["idx"])
    at = {i: k for k, i in enumerate(b["idx"])}
    j = np.array([at[i] for i in a["idx"][keep]])
    a = {k: a[k][keep] for k in ("phi", "base", "y", "country", "year", "forecast")}
    b = {k: b[k][j] for k in a}
    assert np.array_equal(np.nan_to_num(a["y"]), np.nan_to_num(b["y"]))
    for h in range(4):
        ok = ~np.isnan(a["y"][:, h])
        part = {}
        for n, e in (("posthoc", a), ("exact", b)):
            r = direct.study(e["phi"][..., h], e["base"][:, h], e["y"][:, h], e["country"], e["year"], [0], [1, 2, 3, 4, 5])
            short = 2 * e["phi"][ok][:, 1:, h].sum(1) * (e["y"] - e["forecast"])[ok, h]
            save = e["phi"][ok][:, 1:, h].sum(1) * (2 * (e["y"] - e["base"])[ok, h] - e["phi"][ok][..., h].sum(1))
            part[n] = np.column_stack([short, save, np.abs(e["y"] - e["forecast"])[ok, h]])
            res.setdefault(f"h{h + 1}", {})[n] = {k: r[k] for k in ("slope_rest", "slope_rest_two_way", "shortfall_rest", "shortfall_rest_two_way", "saved_rest", "saved_rest_two_way", "use_rest")} | {"mae": boot(part[n][:, 2:], a["country"][ok])[0]}
        d = part["exact"] - part["posthoc"]
        res[f"h{h + 1}"]["exact_minus_posthoc"] = {k: {"economies": x, "both": y} for k, x, y in zip(("shortfall_rest", "saved_rest", "absolute_error"), boot(d, a["country"][ok]), boot(d, a["country"][ok], a["year"][ok]))}
    return res


def without(year, drop):
    warnings.filterwarnings("ignore")
    d = cm.load()
    p = cm.fold(d, year)
    idx = p["test"][0]
    return drop, idx, ad.fit(d, p["train"], drop)(d, idx)


def retrain():
    from joblib import Parallel, delayed

    d, years = cm.load(), [*cm.DEV, *cm.TEST]
    drops = [(), *((j,) for j in range(6)), (1, 2, 3, 4, 5)]
    f = {k: np.full(d["y"].shape, np.nan) for k in drops}
    for k, idx, p in Parallel(10)(delayed(without)(y, k) for k in drops for y in years):
        f[k][idx] = p
    i = np.flatnonzero(np.isfinite(f[()][:, 0]))
    res, year, co = {}, d["end"][i] // 4, d["country"][i]
    for name, ys in (("2012-2021", cm.DEV), ("2022-2025", cm.TEST), ("2012-2025", years)):
        for k in drops[1:]:
            for h in range(4):
                e = (np.abs(f[k][i, h] - d["y"][i, h]) - np.abs(f[()][i, h] - d["y"][i, h]))
                ok = np.isin(year, list(ys)) & ~np.isnan(e)
                res.setdefault(name, {}).setdefault("+".join(V[j] for j in k) if len(k) == 1 else "all_but_total", {})[f"h{h + 1}"] = {"economies": boot(e[ok, None], co[ok])[0], "both": boot(e[ok, None], co[ok], year[ok])[0]}
    return res


def truth(x, product):
    """A signal made of the yearly change of total, youth and education-level unemployment; the other inputs do nothing."""
    first = [cm.CHANNELS.index(c[0]) for c in cm.GROUPS.values()]
    z = np.nan_to_num(x[:, -1, first] - x[:, -5, first])
    a, b, c = (np.tanh(z[:, V.index(k)] / s) for k, s in (("total", 1.5), ("youth", 4.0), ("education", 2.0)))
    return a + .6 * b + .6 * c + (1.2 * b * c if product else 0)


def known_year(year, product):
    import tables

    warnings.filterwarnings("ignore")
    d = cm.load()
    f = truth(d["x"], product)
    rng = np.random.default_rng(100 + product)
    tr = cm.fold(d, year)["train"][0]
    y = f[:, None] + f[tr].std() * rng.normal(size=(len(f), cm.H))  # four draws of the noise, one per horizon
    d["y"] = y
    idx, back = sh.cases(d, year), sh.background(d, year)
    z = sh.mixtures(d, idx, back)
    real = sh.values(np.repeat(truth(z["x"], product)[:, None], cm.H, 1), len(idx), len(back))[0]
    free = sh.values(tables.fit_predict("trees", True, d, (tr, y), np.arange(len(z["end"])), None, z), len(idx), len(back))[0]
    fa, own, _ = ad.fit_explain(d, (tr, y), idx, back)
    full = tables.fit_predict("trees", True, d, (tr, y), idx)
    error = lambda p: np.abs(p - f[idx, None]).mean(1)
    return d["country"][idx], np.full(len(idx), year), real, free, own, error(full), error(fa), np.full(len(idx), f[tr].std())


def known():
    from joblib import Parallel, delayed

    res = {}
    for product in (False, True):
        q = [np.concatenate(a) for a in zip(*Parallel(10)(delayed(known_year)(y, product) for y in [*cm.DEV, *cm.TEST]))]
        co, year, real, free, own, e_free, e_own, sd = q
        r = res["product of youth and education" if product else "sum of parts"] = {}
        miss = {n: np.abs(p - real).mean(2) / sd[:, None] for n, p in (("free", free), ("additive", own))}
        for n, p in (("free", free), ("additive", own)):
            size = np.abs(p).mean((0, 2))
            r[n] = {"error_of_the_parts": dict(zip(V, miss[n].mean(0).tolist())), "weight": (size / size.sum()).tolist(), "weight_of_inputs_that_do_nothing": float(size[NULL].sum() / size.sum())}
        true = np.abs(real).mean((0, 2))
        r["true_weight"] = (true / true.sum()).tolist()
        r["additive_minus_free"] = {"error_of_the_parts": boot(miss["additive"].mean(1)[:, None] - miss["free"].mean(1)[:, None], co, year)[0],
                                    "size_of_inputs_that_do_nothing": boot(((np.abs(own) - np.abs(free))[:, NULL].mean(2).sum(1) / sd)[:, None], co, year)[0],
                                    "error_of_the_forecast": boot(((e_own - e_free) / sd)[:, None], co, year)[0]}
    return res


def accuracy():
    import choose
    import exact
    import score as sc

    pred, e, res = choose.with_combinations(sc.predictions(cm.CACHE / "multi-output")), exact.load(), {}
    for part, years in (("2012-2021", cm.DEV), ("2022-2025", cm.TEST)):
        m = np.isin(e["year"], [*years])
        for b in ("mean3/x", "mean3/u", "ridge/u", "sarima", "no_change"):
            d = np.abs(e["forecast"] - e["y"]) - np.abs(pred[b][e["idx"]] - e["y"])
            full = np.isfinite(d).all(1)
            for k, v in [*((f"h{h + 1}", d[:, h]) for h in range(4)), ("path", np.where(full, d.mean(1), np.nan))]:
                ok = m & np.isfinite(v)
                res.setdefault(part, {}).setdefault(b, {})[k] = {"economies": boot(v[ok, None], e["country"][ok])[0], "both": boot(v[ok, None], e["country"][ok], e["year"][ok])[0]}
    return res


if __name__ == "__main__":
    name = sys.argv[1]
    res = {"posthoc": posthoc, "retrain": retrain, "known": known, "accuracy": accuracy}[name]()
    (HERE / f"exact_{name}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(json.loads(json.dumps(res), parse_float=lambda x: round(float(x), 3)), indent=None).replace('}, "', '},\n "'))
