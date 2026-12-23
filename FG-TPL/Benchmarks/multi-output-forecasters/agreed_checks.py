"""Does sharing a reason say more than its size?  Fixed in the task log (L33).

PYTHONPATH=../../../src python agreed_checks.py     (a) labels exchanged among parts of the same input and size; (b) a target with known parts"""
import json
import warnings
from pathlib import Path

import additive as ad
import agreed
import common as cm
import exact
import exact_checks as ec
import numpy as np
import shapley as sh
import tables
from sums import gam_model

V = list(cm.GROUPS)


def exchanged(phi, same, target, unit, draws=2000, bins=10):
    """Saving of shared minus other parts against labels exchanged among parts of the same input and similar size."""
    ok = ~np.isnan(target)
    phi, same, target, u = phi[ok], same[ok], target[ok], np.unique(unit[ok], return_inverse=True)[1]
    g = phi[:, 1:] * (2 * target - phi.sum(1))[:, None] / np.bincount(u)[u][:, None] / (u.max() + 1)
    rank = np.abs(phi[:, 1:]).argsort(0).argsort(0) * bins // len(phi)
    cell = (rank + bins * np.arange(g.shape[1])).ravel()
    order, g, same = np.argsort(cell, kind="stable"), g.ravel(), same.ravel()
    g, same, cell = g[order], same[order], cell[order]
    diff = lambda s: float((g * np.where(s, 1, -1)).sum())
    rng, seen = np.random.default_rng(0), diff(same)
    null = np.array([diff(same[np.lexsort((rng.random(len(g)), cell))]) for _ in range(draws)])
    return {"shared_minus_others": seen, "expected_from_size": float(null.mean()), "interval_from_size": np.percentile(null, [2.5, 97.5]).tolist(), "p": float((1 + (null >= seen).sum()) / (draws + 1))}


def known(year, product):
    warnings.filterwarnings("ignore")
    d = cm.load()
    f = ec.truth(d["x"], product)
    tr = cm.fold(d, year)["train"][0]
    y = f[:, None] + f[tr].std() * np.random.default_rng(100 + product).normal(size=(len(f), cm.H))
    d["y"] = y
    idx, back = sh.cases(d, year), sh.background(d, year)
    part = (tr, y)
    runs = [ad.fit(d, part), lambda at, i: tables.fit_predict("ridge", True, d, part, i, 1e3, at), gam_model(d, part)]
    z = sh.mixtures(d, idx, back)
    real = sh.values(np.repeat(ec.truth(z["x"], product)[:, None], cm.H, 1), len(idx), len(back))[0]
    return real / f[tr].std(), *(ad.explain(r, d, idx, back)[1] / f[tr].std() for r in runs)


def read_known(q):
    real, *phi = q
    s = np.sign(np.stack(phi)[:, :, 1:])
    same, five, true = (s == s[0]).all(0), phi[0][:, 1:], real[:, 1:]
    act = [V.index(k) - 1 for k in ("youth", "education")]
    null = [j for j in range(5) if j not in act]
    right, size = np.sign(five) == np.sign(true), np.abs(five)
    out = {"shared_of_inputs_that_act": float(same[:, act].mean()), "shared_of_inputs_that_do_nothing": float(same[:, null].mean()), "by_size": {}}
    third = np.stack([np.digitize(size[:, j], np.quantile(size[:, j], [1 / 3, 2 / 3])) for j in range(5)], 1)
    for k, n in enumerate(("small", "medium", "large")):
        m = third == k
        out["by_size"][n] = {"right_sign_shared": float(right[:, act][(m & same)[:, act]].mean()), "right_sign_others": float(right[:, act][(m & ~same)[:, act]].mean()), "act_among_shared": float((m & same)[:, act].sum() / (m & same).sum()), "act_among_others": float((m & ~same)[:, act].sum() / (m & ~same).sum())}
    cuts = np.quantile(size, [1 / 3, 2 / 3])  # the same cuts for every input, added after the review
    third = np.digitize(size, cuts)
    out["same_cuts_for_all"] = {n: {"act_among_shared": float((m & same)[:, act].sum() / (m & same).sum()), "act_among_others": float((m & ~same)[:, act].sum() / (m & ~same).sum()), "shared": int((m & same).sum()), "others": int((m & ~same).sum())} for k, n in enumerate(("small", "medium", "large")) for m in [third == k]}
    return out


if __name__ == "__main__":
    from joblib import Parallel, delayed

    e, z, res = exact.load(), np.load(agreed.FILE), {"real": {}, "known": {}}
    same = agreed.split([e["phi"], z["ridge"], z["gam"]])[3]
    for name, ys in agreed.PERIODS.items():
        m = np.isin(e["year"], list(ys))
        for h in range(4):
            r = res["real"].setdefault(name, {})[f"h{h + 1}"] = exchanged(e["phi"][m][..., h], same[m][..., h], (e["y"] - e["base"])[m, h], e["country"][m])
            print(name, f"h{h + 1}", {k: np.round(v, 4).tolist() for k, v in r.items()})
    for product in (False, True):
        q = [np.concatenate(a) for a in zip(*Parallel(10)(delayed(known)(y, product) for y in range(2012, 2026)))]
        r = res["known"]["product of youth and education" if product else "sum of parts"] = read_known(q)
        print(json.dumps(json.loads(json.dumps(r), parse_float=lambda x: round(float(x), 2))))
    (Path(__file__).resolve().parent / "agreed_checks.json").write_text(json.dumps(res, indent=1) + "\n")
