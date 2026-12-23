"""Are the reasons on which three exact sums agree the ones that later outcomes support?  And do profiles repeat within regions?

PYTHONPATH=../../../src python agreed.py     Rule fixed in the task log (L32) before computing.   Needs the store of sums_parts.py."""
import json
from pathlib import Path

import common as cm
import exact
import exact_read
import numpy as np
import persistence as ps

FILE = cm.CACHE / "multi-output-exact/sums-parts.npz"
PERIODS = {"2012-2025": range(2012, 2026), "2012-2021": range(2012, 2022), "2022-2025": range(2022, 2026)}


def split(phi):
    """Chosen forecaster first, then the other sums: total, agreed and other parts of the inputs beyond the total [cases, horizons]."""
    s = np.sign(np.stack(phi)[:, :, 1:])
    same = (s == s[0]).all(0)
    five = phi[0][:, 1:]
    return phi[0][:, 0], np.where(same, five, 0).sum(1), np.where(same, 0, five).sum(1), same


def study(parts, target, unit, year, draws=1500):
    ok = ~np.isnan(target)
    p, t = np.column_stack(parts)[ok], target[ok]
    (_, u), (_, q) = (np.unique(k[ok], return_inverse=True) for k in (unit, year))
    f = p.sum(1)
    saved = p * (2 * t - f)[:, None]
    a = np.column_stack([np.ones(len(t)), p])

    def once(wu, wt):
        n = np.bincount(u, wt, u.max() + 1)
        w = wu * wt / np.where(n > 0, n, 1)[u]
        b = np.linalg.lstsq(a * np.sqrt(w)[:, None], t * np.sqrt(w), rcond=None)[0]
        g = w @ saved / w.sum()
        size = w @ np.abs(p) / w.sum()
        return np.array([*b[1:], b[2] - b[3], *g, g[1] - g[2], size[1], size[2]])

    rng, one = np.random.default_rng(0), np.ones(len(t))
    draw = lambda k: np.bincount(rng.integers(0, k.max() + 1, k.max() + 1), minlength=k.max() + 1)[k].astype(float)
    names, point = ("slope_total", "slope_agreed", "slope_others", "slope_agreed_minus_others", "saved_total", "saved_agreed", "saved_others", "saved_agreed_minus_others", "size_agreed", "size_others"), once(one, one)
    ci = [np.percentile([once(draw(u), draw(q) if both else one) for _ in range(draws)], [2.5, 97.5], axis=0) for both in (False, True)]
    return {n: {"value": float(point[i]), "economies": ci[0][:, i].tolist(), "both": ci[1][:, i].tolist()} for i, n in enumerate(names)}


def within(a, b, region, draws=4999):
    """p value of the persistence when economies are relabelled inside their region."""
    c = lambda x: x - x.mean(0)
    a, b, rng = c(a), c(b), np.random.default_rng(0)
    r = lambda i: np.corrcoef(a.ravel(), b[i].ravel())[0, 1]
    seen, null = r(np.arange(len(a))), []
    for _ in range(draws):
        i = np.arange(len(a))
        for g in np.unique(region):
            m = np.flatnonzero(region == g)
            i[m] = rng.permutation(m)
        null.append(r(i))
    return {"correlation": float(seen), "p_within_region": float((1 + (np.array(null) >= seen).sum()) / (draws + 1)), "mean_relabelled": float(np.mean(null))}


if __name__ == "__main__":
    e, z, res = exact.load(), np.load(FILE), {}
    total, agreed, others, same = split([e["phi"], z["ridge"], z["gam"]])
    for name, ys in PERIODS.items():
        m = np.isin(e["year"], list(ys))
        for h in range(4):
            r = res.setdefault(name, {})[f"h{h + 1}"] = study((total[m, h], agreed[m, h], others[m, h]), (e["y"] - e["base"])[m, h], e["country"][m], e["year"][m])
            r["share_agreed"] = same[m][..., h].mean(0).tolist()
            print(name, f"h{h + 1}", "agreed share", np.round(r["share_agreed"], 2).tolist(), *(f"\n   {k:26}{v['value']:+.3f} [{v['economies'][0]:+.3f},{v['economies'][1]:+.3f}] both [{v['both'][0]:+.3f},{v['both'][1]:+.3f}]" for k, v in r.items() if k != "share_agreed" and (name == "2012-2025" or "agreed" in k)))
    c = np.unique(e["country"])
    region = np.array([e["group"][e["country"] == k][0] for k in c])
    for h in range(4):
        a, b = (exact_read.by_economy(e["phi"][q][..., h], e["country"][q], c) for q in (np.isin(e["year"], range(2012, 2019)), np.isin(e["year"], range(2019, 2026))))
        res[f"profiles_h{h + 1}"] = within(a, b, region)
        print(f"h{h + 1}", res[f"profiles_h{h + 1}"])
    (Path(__file__).resolve().parent / "agreed.json").write_text(json.dumps(res, indent=1) + "\n")
