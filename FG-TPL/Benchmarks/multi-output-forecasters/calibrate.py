"""Contributions corrected by what they were worth in the past.

PYTHONPATH=../../../src python calibrate.py     Rule fixed in the task log (L25) before any value was computed.

The forecast of a case is base + sum_j beta_j phi_j.  The slopes are never negative, so no contribution changes sign, and they come only from
origins whose outcome is dated before the year of the forecast.  A first penalty pulls them to a common slope and a second one pulls that to one."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

HERE = Path(__file__).resolve().parent
PENALTIES = [(a, b) for a in (.01, .1, 1., 10., 1e4) for b in (0., .1, 1., 10.)]


def slopes(phi, t, unit, apart, away):
    """Non-negative slopes by weighted least squares; penalties in units of the mean square of a contribution."""
    _, u = np.unique(unit, return_inverse=True)
    w = np.sqrt(1 / np.bincount(u)[u] / (u.max() + 1))
    k, size = phi.shape[1], np.sqrt((w[:, None] ** 2 * phi ** 2).sum(0).mean())
    # unknowns: slopes and their common value
    a = np.vstack([np.column_stack([phi * w[:, None], np.zeros(len(t))]),
                   np.sqrt(apart) * size * np.column_stack([np.eye(k), -np.ones(k)]),
                   np.sqrt(max(away, 1e-9)) * size * np.append(np.zeros(k), 1.)[None]])
    return nnls(a, np.concatenate([t * w, np.zeros(k), [np.sqrt(max(away, 1e-9)) * size]]))[0][:k]


def roll(phi, t, unit, year, due, years):
    """Corrected change against the base for the cases of each year; `due` is the year in which the outcome is dated."""
    out = {n: np.full(len(t), np.nan) for n in ("by_input", "common")} | {"slopes": {}}
    for y in years:
        known, now = (due < y) & ~np.isnan(t), year == y
        inner, valid = known & (due < y - 2), known & (due >= y - 2)

        def error(p):
            b = slopes(phi[inner], t[inner], unit[inner], *p)
            return np.abs(t[valid] - phi[valid] @ b).mean()

        for name, grid in (("by_input", PENALTIES), ("common", [p for p in PENALTIES if p[0] == 1e4])):
            b = slopes(phi[known], t[known], unit[known], *min(grid, key=error))
            out[name][now] = phi[now] @ b
            if name == "by_input":
                out["slopes"][y] = b.tolist()
    return out


def paired(a, b, unit, year, draws=4000):
    """Mean difference of absolute errors, economies with equal weight, over economies and over economies and years."""
    q = a - b
    ok = ~np.isnan(q)
    q, (_, u), (_, t) = q[ok], np.unique(unit[ok], return_inverse=True), np.unique(year[ok], return_inverse=True)
    rng, out = np.random.default_rng(0), []

    def mean(wu, wt):
        n = np.bincount(u, wt, u.max() + 1)
        w = wu * wt / np.where(n > 0, n, 1)[u]
        return w @ q / w.sum()

    draw = lambda k: np.bincount(rng.integers(0, k.max() + 1, k.max() + 1), minlength=k.max() + 1)[k].astype(float)
    one = np.ones(len(q))
    for both in (False, True):
        out.append(np.percentile([mean(draw(u), draw(t) if both else one) for _ in range(draws)], [2.5, 97.5]).tolist())
    return {"mean": float(mean(one, one)), "economies": out[0], "both": out[1]}


if __name__ == "__main__":
    import explain as ex
    from overshoot import fit

    e, res = ex.load(), {}
    year, unit, years = e["year"], e["country"], range(2012, 2026)
    t = e["y"] - e["base"]
    raw = e["forecast"] - e["base"]
    made = [roll(e["phi"][..., h], t[:, h], unit, year, year + (h + 3) // 4, years) for h in range(4)]  # third quarter + h + 1 quarters
    pred = {"raw": raw, "no_change": -e["base"]} | {n: np.column_stack([m[n] for m in made]) for n in ("by_input", "common")}
    err = {n: np.abs(t - p) for n, p in pred.items()}
    full = ~np.isnan(t).any(1)
    for name, ys in (("2012-2021", range(2012, 2022)), ("2022-2025", range(2022, 2026))):
        m = np.isin(year, list(ys))
        read = {f"h{h + 1}": (lambda q, h=h: q[:, h]) for h in range(4)} | {"path": lambda q: np.where(full, q.mean(1), np.nan)}
        r = res[name] = {}
        for k, f in read.items():
            eco = {n: float(np.mean([np.nanmean(f(q)[m & (unit == c)]) for c in np.unique(unit[m]) if (~np.isnan(f(q)[m & (unit == c)])).any()])) for n, q in err.items()}
            r[k] = {"mae": eco, "by_input - raw": paired(f(err["by_input"])[m], f(err["raw"])[m], unit[m], year[m]), "by_input - common": paired(f(err["by_input"])[m], f(err["common"])[m], unit[m], year[m]), "common - raw": paired(f(err["common"])[m], f(err["raw"])[m], unit[m], year[m])}
        # are the corrected contributions right on average?
        r["joint_slopes_after"] = {}
        for h in range(4):
            ok = m & ~np.isnan(t[:, h])
            corrected = e["phi"][..., h] * np.array([made[h]["slopes"].get(int(y), [np.nan] * 6) for y in year])
            _, u = np.unique(unit[ok], return_inverse=True)
            w = 1 / np.bincount(u)[u]
            two = lambda p: np.column_stack([p[ok][:, 0], p[ok][:, 1:].sum(1)])
            r["joint_slopes_after"][f"h{h + 1}"] = {"raw": fit(two(e["phi"][..., h]), t[ok, h], w).tolist(), "by_input": fit(two(corrected), t[ok, h], w).tolist(), "whole": {n: fit(p[ok][:, h:h + 1], t[ok, h], w).tolist() for n, p in pred.items() if n != "no_change"}}
    res["slopes"] = {f"h{h + 1}": {str(y): np.round(b, 3).tolist() for y, b in made[h]["slopes"].items()} for h in range(4)}
    (HERE / "calibrate.json").write_text(json.dumps(res, indent=1) + "\n")
    g = lambda v: f"{v['mean']:+.3f} [{v['economies'][0]:+.3f},{v['economies'][1]:+.3f}] both [{v['both'][0]:+.3f},{v['both'][1]:+.3f}]"
    for name in ("2012-2021", "2022-2025"):
        print("##", name)
        for k, v in res[name].items():
            if k != "joint_slopes_after":
                print(k, {n: round(x, 3) for n, x in v["mae"].items()}, "| by_input-raw", g(v["by_input - raw"]), "| common-raw", g(v["common - raw"]))
            else:
                for h, q in v.items():
                    print("  slopes", h, json.loads(json.dumps(q), parse_float=lambda x: round(float(x), 2)))
    for h in ("h1", "h4"):
        print(h, {y: b for y, b in res["slopes"][h].items() if y in ("2012", "2016", "2019", "2022", "2025")})
