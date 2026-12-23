"""Direct tests of what groups of inputs save, by horizon and with shocks shared by economy and year.

PYTHONPATH=../../../src python direct.py     Added after the review of the draft; all earlier results were known, and the group that keeps
education with total unemployment was chosen after seeing that education saves error.

For two groups of inputs: joint slopes of outcome minus base on their contributions, with an intercept (one: right on average; zero: no
signal), squared error saved and shortfall.  "two_way" resamples economies and years together."""
import json
from pathlib import Path

import numpy as np
from overshoot import fit

GROUPINGS = {"total / other five": ([0], [1, 2, 3, 4, 5]), "total and education / other four": ([0, 2], [1, 3, 4, 5])}
PERIODS = {"2012-2024": range(2012, 2025), "2012-2021": range(2012, 2022), "2022-2024": range(2022, 2025), "2012-2024 without 2019-2020": [y for y in range(2012, 2025) if y not in (2019, 2020)]}
NAMES = ("slope_kept", "slope_rest", "saved_kept", "saved_rest", "shortfall_rest", "saved_all", "use_rest", "use_rest_net")


def study(phi, base, y, unit, year, kept, rest, draws=2000):
    ok = ~np.isnan(y)
    phi, target = phi[ok], (y - base)[ok]
    (_, u), (_, t) = (np.unique(q[ok], return_inverse=True) for q in (unit, year))
    f, pair = phi.sum(1), np.column_stack([phi[:, kept].sum(1), phi[:, rest].sum(1)])
    saved = pair * (2 * target - f)[:, None]
    size, net = np.abs(phi), np.abs(pair)
    per = np.column_stack([saved, 2 * pair[:, 1] * (target - f), saved.sum(1), size[:, rest].sum(1), size.sum(1), net[:, 1], net.sum(1)])

    def once(times):  # every economy keeps the same weight, times how often it was drawn
        n = np.bincount(u, times[1], u.max() + 1)
        w = times[0] * times[1] / np.where(n > 0, n, 1)[u]
        a = w @ per / w.sum()
        return np.array([*fit(pair, target, w), *a[:4], a[4] / a[5], a[6] / a[7]])

    rng, one = np.random.default_rng(0), np.ones(len(target))
    draw = lambda k: np.bincount(rng.integers(0, k.max() + 1, k.max() + 1), minlength=k.max() + 1)[k].astype(float)
    point = once((one, one))
    out = {}
    for tag, sample in (("", lambda: (draw(u), one)), ("_two_way", lambda: (draw(u), draw(t)))):
        ci = np.percentile([once(sample()) for _ in range(draws)], [2.5, 97.5], axis=0)
        out |= {n + tag: [float(point[i]), float(ci[0, i]), float(ci[1, i])] for i, n in enumerate(NAMES)}
    return out | {"cases": int(ok.sum())}


if __name__ == "__main__":
    import explain as ex
    from joblib import Parallel, delayed

    e = ex.load()

    def job(g, p, h):
        m = np.isin(e["year"], list(PERIODS[p]))
        return f"{g} | {p} | h{h + 1}", study(e["phi"][m][..., h], e["base"][m][:, h], e["y"][m][:, h], e["country"][m], e["year"][m], *GROUPINGS[g])

    res = dict(Parallel(6)(delayed(job)(g, p, h) for g in GROUPINGS for p in PERIODS for h in range(4)))
    (Path(__file__).parent / "direct.json").write_text(json.dumps(res, indent=1) + "\n")
    f = lambda t: f"{t[0]:.2f}[{t[1]:.2f},{t[2]:.2f}]"
    for k, r in res.items():
        print(k, r["cases"], *(f"{n}={f(r[n])}~{f(r[n + '_two_way'])}" for n in ("slope_kept", "slope_rest", "saved_kept", "saved_rest", "shortfall_rest", "saved_all")), f"use={r['use_rest'][0]:.2f}/{r['use_rest_net'][0]:.2f}")
