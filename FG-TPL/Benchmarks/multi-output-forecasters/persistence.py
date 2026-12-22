"""Does the profile of an economy repeat in years that are not neighbours?

PYTHONPATH=../../../src python persistence.py     Added after the split between even and odd years was known."""
import json
from pathlib import Path

import numpy as np

SPLITS = {"even / odd 2012-2025": (range(2012, 2026, 2), range(2013, 2026, 2)), "2012-2018 / 2019-2025": (range(2012, 2019), range(2019, 2026)),
          "2012-2021 / 2022-2025": (range(2012, 2022), range(2022, 2026)), "2005-2011 / 2019-2025": (range(2005, 2012), range(2019, 2026))}


def persistence(a, b, draws=4999):
    """Correlation of centred profiles [economies, inputs], interval over economies and p against relabelled economies."""
    rng, corr = np.random.default_rng(0), lambda p, q: float(np.corrcoef((p - p.mean(0)).ravel(), (q - q.mean(0)).ravel())[0, 1])
    r, n = corr(a, b), len(a)
    null = np.array([corr(a, b[rng.permutation(n)]) for _ in range(draws)])
    boot = [corr(a[i], b[i]) for i in rng.integers(0, n, (draws, n))]
    return {"economies": n, "corr_ci": [r, *map(float, np.percentile(boot, [2.5, 97.5]))], "p": float((1 + (null >= r).sum()) / (draws + 1))}


if __name__ == "__main__":
    import explain as ex

    e, res = ex.load(), {}
    phi = e["phi"][..., 3]
    for name, sets in SPLITS.items():
        at = [{c: ex.share(phi[m]) for c in np.unique(e["country"]) if (m := (e["country"] == c) & np.isin(e["year"], list(y))).any()} for y in sets]
        both = sorted(set(at[0]) & set(at[1]))
        res[name] = persistence(*(np.array([q[c] for c in both]) for q in at))
        print(name, res[name])
    (Path(__file__).parent / "persistence.json").write_text(json.dumps(res, indent=1) + "\n")
