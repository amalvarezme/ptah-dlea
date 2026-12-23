"""What the exactly additive forecaster says: weights, savings and calibration by input, horizon, period, economy and region.

PYTHONPATH=../../../src python exact_read.py     Main quantities fixed in the task log (L27) before reading any of them.

The forecast is base + a sum by group, so the value of a set of groups is the base plus their parts.  The Shapley values of the forecast are the
parts, and those of the squared error saved are parts * (2 (y - base) - (f - base)), with no approximation in either."""
import json
from pathlib import Path

import common as cm
import direct
import exact
import numpy as np
import persistence as ps

HERE, V = Path(__file__).resolve().parent, list(cm.GROUPS)
PERIODS = {"2012-2021": cm.DEV, "2022-2025": cm.TEST, "2012-2025": range(2012, 2026)}


def shares(phi):
    a = np.abs(phi)
    return a.mean(0) / a.mean(0).sum()


def by_economy(phi, country, keep):
    return np.array([shares(phi[country == c]) for c in keep])


def saved(e, m, h, draws=2000):
    """Squared error saved by each group: mean, interval over economies and over economies and years."""
    y, b, phi = e["y"][m][:, h], e["base"][m][:, h], e["phi"][m][..., h]
    ok = ~np.isnan(y)
    g = phi[ok] * (2 * (y - b)[ok] - phi[ok].sum(1))[:, None]
    g = np.column_stack([g, g[:, 1:].sum(1), g.sum(1)])
    (_, u), (_, t) = (np.unique(q[m][ok], return_inverse=True) for q in (e["country"], e["year"]))
    rng, draw = np.random.default_rng(0), lambda k: np.bincount(rng.integers(0, k.max() + 1, k.max() + 1), minlength=k.max() + 1)[k].astype(float)

    def mean(wu, wt):
        n = np.bincount(u, wt, u.max() + 1)
        w = wu * wt / np.where(n > 0, n, 1)[u]
        return w @ g / w.sum()

    one = np.ones(len(g))
    a, b = (np.percentile([mean(draw(u), draw(t) if both else one) for _ in range(draws)], [2.5, 97.5], axis=0) for both in (False, True))
    p = mean(one, one)
    return {n: {"mean": float(p[i]), "economies": a[:, i].tolist(), "both": b[:, i].tolist()} for i, n in enumerate([*V, "all_but_total", "whole"])}


if __name__ == "__main__":
    e = exact.load()
    c, res = np.unique(e["country"]), {"inputs": V}
    for name, ys in PERIODS.items():
        m = np.isin(e["year"], list(ys))
        r = res[name] = {}
        for h in range(4):
            phi = e["phi"][..., h]
            w = by_economy(phi[m], e["country"][m], c)
            r[f"h{h + 1}"] = {"weight": w.mean(0).tolist(), "saved": saved(e, m, h),
                              "calibration": {k: v for k, v in direct.study(phi[m], e["base"][m][:, h], e["y"][m][:, h], e["country"][m], e["year"][m], [0], [1, 2, 3, 4, 5], 1500).items() if k.startswith(("slope", "shortfall"))}}
            if name == "2012-2025":
                r[f"h{h + 1}"]["economies"] = dict(zip(c.tolist(), w.tolist()))
    # do profiles repeat, and do regions share them?
    region = np.array([e["group"][e["country"] == k][0] for k in c])
    for h in (0, 3):
        a, b = (by_economy(e["phi"][q][..., h], e["country"][q], c) for q in (np.isin(e["year"], range(2012, 2019)), np.isin(e["year"], range(2019, 2026))))
        w, rng = by_economy(e["phi"][..., h], e["country"], c), np.random.default_rng(0)
        gap = lambda g: sum((g == k).sum() * ((w[g == k].mean(0) - w.mean(0)) ** 2).sum() for k in np.unique(region)) / ((w - w.mean(0)) ** 2).sum()
        null = [gap(rng.permutation(region)) for _ in range(4999)]
        res[f"profiles_h{h + 1}"] = {"persistence_2012-2018_2019-2025": ps.persistence(a, b), "spread_between_regions": float(gap(region)), "p_regions": float((1 + sum(np.array(null) >= gap(region))) / 5000), "regions": {k: w[region == k].mean(0).tolist() for k in np.unique(region)}}
    (HERE / "exact_read.json").write_text(json.dumps(res, indent=1) + "\n")
    f = lambda v: f"{v['mean']:+.3f} [{v['economies'][0]:+.3f},{v['economies'][1]:+.3f}] both [{v['both'][0]:+.3f},{v['both'][1]:+.3f}]"
    for name in PERIODS:
        for h in ("h1", "h4") if name != "2012-2025" else ("h1", "h2", "h3", "h4"):
            q = res[name][h]
            print("##", name, h, "weights", dict(zip(V, np.round(q["weight"], 2).tolist())))
            print("  ", *(f"\n   {k:14} {f(v)}" for k, v in q["saved"].items()))
            print("   calibration", {k: np.round(v, 2).tolist() for k, v in q["calibration"].items()})
    for h in ("h1", "h4"):
        print(h, json.dumps(res[f"profiles_{h}"]))
