"""Which input sets each economy apart in both periods and in the three exact sums (description, not a test).   PYTHONPATH=../../../src python own_inputs.py"""
import json
from pathlib import Path

import agreed
import common as cm
import exact
import exact_read
import numpy as np

if __name__ == "__main__":
    e, z = exact.load(), np.load(agreed.FILE)
    co, year, v, res = e["country"], e["year"], list(cm.GROUPS)[1:], {}
    c = np.unique(co)
    for h in range(4):
        prof = lambda p, q: exact_read.by_economy(p[q][:, 1:, h], co[q], c)
        a = np.stack([prof(p, np.isin(year, q)) for p in (e["phi"], z["ridge"], z["gam"]) for q in (range(2012, 2019), range(2019, 2026))])
        dev = a - a.mean(1, keepdims=True)
        low, mean = dev.min(0), dev.mean(0)  # above the panel in the three sums and both periods
        r = res[f"h{h + 1}"] = {"panel": dict(zip(v, a.mean((0, 1)).round(3).tolist())), "chosen_forecaster": dict(zip(v, a[:2].mean((0, 1)).round(3).tolist())),
                               "above_in_all": {k: {v[j]: round(float(mean[i, j]), 3) for j in range(5) if low[i, j] > 0} for i, k in enumerate(c)}}
        chance = np.random.default_rng(0)
        r["pairs"] = int((low > 0).sum())
        null = [int(((np.stack([d if n % 2 == 0 else d[s] for n, d in enumerate(dev)])).min(0) > 0).sum()) for s in (chance.permutation(len(c)) for _ in range(2000))]
        r["pairs_if_late_years_are_relabelled"] = [float(np.mean(null)), *np.percentile(null, [2.5, 97.5]).tolist()]
        print(f"h{h + 1}", r["chosen_forecaster"], "pairs", r["pairs"], "relabelled", r["pairs_if_late_years_are_relabelled"], {k: q for k, q in r["above_in_all"].items() if q})
    (Path(__file__).resolve().parent / "own_inputs.json").write_text(json.dumps(res, indent=1) + "\n")
