"""Does an input that moves the forecast also make it more accurate?

PYTHONPATH=../../../src python value.py     The analysis was fixed in the task log (L21) before any value was computed.

With contributions phi, base b, forecast f = b + sum(phi) and outcome y, the squared error saved against the base is
(y - b)^2 - (y - f)^2 = sum_j phi_j (2 (y - b) - (f - b)).  Each term is the Shapley value of input j in the game whose forecast for a set of
inputs is b plus their contributions, so both shares come from the same contributions.

Absolute values and squares give different shares even to a forecast that is right on average.  The error it promises to save is
phi_j (f - b), and the rest of the term, 2 phi_j (y - f), is the shortfall: below zero when the forecast moves too far on that input.
This control was added after the first results were seen."""
import json
from pathlib import Path

import numpy as np

DRAWS = 5000


def saved(phi, base, y):
    """Squared error saved by each input [cases, inputs]; rows add up to (y - b)^2 - (y - f)^2."""
    return phi * (2 * (y - base) - phi.sum(1))[:, None]


def shares(a, g):
    """Shares of the forecast and of the error saved, from means by economy with equal weight [economies, inputs]."""
    a, g = a.mean(0), g.mean(0)
    return a / a.sum(), (g / g.sum() if g.sum() > 0 else np.full(len(g), np.nan)), g


def compare(phi, base, y, unit, draws=DRAWS):
    ok = ~np.isnan(y)
    phi, base, y, unit = phi[ok], base[ok], y[ok], unit[ok]
    who, g = np.unique(unit), saved(phi, base, y)
    a, g, s = (np.array([q[unit == c].mean(0) for c in who]) for q in (np.abs(phi), g, 2 * phi * (y - base - phi.sum(1))[:, None]))
    used, value, total = shares(a, g)
    promised, short = shares(a, g - s)[1], s.mean(0)
    rng, out, more = np.random.default_rng(0), [], []
    for _ in range(draws):
        i = rng.integers(0, len(who), len(who))
        u, v, t = shares(a[i], g[i])
        out.append(np.stack([u, v, v - u, t]))
        more.append(np.stack([shares(a[i], (g - s)[i])[1], s[i].mean(0)]))
    out, more = np.array(out), np.array(more)
    lost = float(np.isnan(out[:, 1, 0]).mean())
    ci = np.nanpercentile(out, [2.5, 97.5], axis=0)
    pack = lambda x, k: [[float(m), float(lo), float(hi)] for m, lo, hi in zip(x, ci[0, k], ci[1, k])]
    rest = out[:, :, 1:].sum(2)
    others = [[float(x[1:].sum()), *map(float, np.nanpercentile(rest[:, k], [2.5, 97.5]))] for k, x in enumerate((used, value, value - used, total))]
    band = lambda x, k: [[float(m), *map(float, np.percentile(more[:, k, j], [2.5, 97.5]))] for j, m in enumerate(x)]
    extra = {n: [float(x[1:].sum()), *map(float, np.percentile(more[:, k, 1:].sum(1), [2.5, 97.5]))] for k, (n, x) in enumerate((("share_promised", promised), ("shortfall", short)))}
    return {"share_promised": band(promised, 0), "shortfall": band(short, 1), "cases": len(y), "economies": len(who), "share_of_forecast": pack(used, 0), "share_of_error_saved": pack(value, 1), "difference": pack(value - used, 2),
            "squared_error_saved": pack(total, 3), "all_but_total": dict(zip(("share_of_forecast", "share_of_error_saved", "difference", "squared_error_saved"), others)) | extra,
            "mse_base": float(np.mean([((y - base) ** 2)[unit == c].mean() for c in who])), "draws_without_gain": lost,
            "by_economy": {str(c): g[i].tolist() for i, c in enumerate(who)}}


if __name__ == "__main__":
    import explain as ex

    e, res = ex.load(), {"inputs": ex.V}
    for name, years in (("2012-2024", range(2012, 2025)), ("2012-2021", range(2012, 2022)), ("2022-2024", range(2022, 2025))):
        m = np.isin(e["year"], list(years))
        for h, label in ((3, "four_quarters"), (0, "one_quarter")):
            res[f"{name} / {label}"] = compare(e["phi"][m][..., h], e["base"][m][:, h], e["y"][m][:, h], e["country"][m])
        full = m & ~np.isnan(e["y"]).any(1)
        per = [compare(e["phi"][full][..., h], e["base"][full][:, h], e["y"][full][:, h], e["country"][full], 1) for h in range(4)]
        g = np.array([[v[0] for v in p["squared_error_saved"]] for p in per]).mean(0)
        res[f"{name} / mean_of_path"] = {"share_of_error_saved": (g / g.sum()).tolist(), "squared_error_saved": g.tolist(), "share_of_forecast": np.mean([[v[0] for v in p["share_of_forecast"]] for p in per], 0).tolist()}
    for part in ex.PARTS:  # added after the results of the mean were seen
        q = ex.load((part,))
        for name, years in (("2012-2024", range(2012, 2025)), ("2012-2021", range(2012, 2022)), ("2022-2024", range(2022, 2025))):
            m = np.isin(q["year"], list(years))
            res[f"{part} / {name} / four_quarters"] = compare(q["phi"][m][..., 3], q["base"][m][:, 3], q["y"][m][:, 3], q["country"][m], 2000)
    (Path(__file__).parent / "value.json").write_text(json.dumps(res, indent=1) + "\n")
    f = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
    for k, r in res.items():
        if k == "inputs":
            continue
        print("##", k, {x: r[x] for x in ("cases", "mse_base", "draws_without_gain") if x in r})
        if "cases" not in r:
            print({v: [round(r["share_of_forecast"][i], 2), round(r["share_of_error_saved"][i], 2)] for i, v in enumerate(ex.V)})
            continue
        for i, v in enumerate(ex.V):
            print(f"  {v:14}", *(f(r[q][i]) for q in ("share_of_forecast", "share_promised", "share_of_error_saved", "squared_error_saved", "shortfall")))
        print("  all but total ", *(f(r["all_but_total"][q]) for q in ("share_of_forecast", "share_promised", "share_of_error_saved", "squared_error_saved", "shortfall")))
