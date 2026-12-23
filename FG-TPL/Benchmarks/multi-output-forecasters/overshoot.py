"""Is the shortfall of the extra inputs theirs, or that of a forecast that overshoots on everything?

PYTHONPATH=../../../src python overshoot.py     Added after the novelty screen asked for it; the results of value.py were known.

Excess: shortfall of the extra inputs minus the part they would have if every input fell short in proportion to its promise.
Slopes: outcome minus base on the contributions, jointly and with an intercept (Joseph 2019); one means right on average, zero means noise.
Every economy has the same weight and intervals resample economies."""
import json
from pathlib import Path

import numpy as np


def fit(phi, y, w):
    a = np.column_stack([np.ones(len(y)), phi]) * np.sqrt(w)[:, None]
    return np.linalg.lstsq(a, y * np.sqrt(w), rcond=None)[0][1:]


def study(phi, base, y, unit, draws=5000):
    ok = ~np.isnan(y)
    phi, target, unit = phi[ok], (y - base)[ok], unit[ok]
    who, at = np.unique(unit, return_inverse=True)
    size, f = np.bincount(at), phi.sum(1)
    promise, short = phi * f[:, None], 2 * phi * (target - f)[:, None]
    P, S = (np.array([q[at == c].mean(0) for c in range(len(who))]) for q in (promise, short))
    pair = np.column_stack([phi[:, 0], phi[:, 1:].sum(1)])

    def once(times):
        p, s, w = times @ P / times.sum(), times @ S / times.sum(), (times / size)[at]
        two, all_ = fit(pair, target, w), fit(phi, target, w)
        return np.array([s[1:].sum() - s.sum() * p[1:].sum() / p.sum(), s.sum() / p.sum(), *two, two[1] - two[0], *all_])

    rng = np.random.default_rng(0)
    point = once(np.ones(len(who)))
    boot = np.array([once(np.bincount(rng.integers(0, len(who), len(who)), minlength=len(who)).astype(float)) for _ in range(draws)])
    names = ["excess_of_the_others", "general_overshoot", "slope_total", "slope_others", "slope_difference", *(f"slope_{j}" for j in range(phi.shape[1]))]
    return {n: [float(point[i]), *map(float, np.percentile(boot[:, i], [2.5, 97.5]))] for i, n in enumerate(names)}


if __name__ == "__main__":
    import explain as ex

    res = {"inputs": ex.V}
    for part in ("mean", *ex.PARTS):
        e = ex.load(ex.PARTS if part == "mean" else (part,))
        for name, years in (("2012-2024", range(2012, 2025)), ("2012-2021", range(2012, 2022)), ("2022-2024", range(2022, 2025))):
            m = np.isin(e["year"], list(years))
            r = res[f"{part} / {name}"] = study(e["phi"][m][..., 3], e["base"][m][:, 3], e["y"][m][:, 3], e["country"][m], 2000)
            print(part, name, *(f"\n   {k}: {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for k, v in r.items() if part == "mean" or not k[-1].isdigit()))
    (Path(__file__).parent / "overshoot.json").write_text(json.dumps(res, indent=1) + "\n")
