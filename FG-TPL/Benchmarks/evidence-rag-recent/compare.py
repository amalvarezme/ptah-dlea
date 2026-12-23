"""Recent results beside the historical ones, by economy and group.  Descriptive.  Run from the root of the repository."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).parent
new, old = json.loads((HERE / "summary.json").read_text()), json.loads((HERE.parent / "evidence-rag-historical/summary.json").read_text())
out = {"groups": {g: {"historical": {k: old["groups"].get(g, {}).get(k) for k in ("n", "gain", "profile")}} for g in new["combined"]["groups"]}}
for name, s in [*new["readers"].items(), ("combined", new["combined"])]:
    a, b = ({e["country"]: e for e in x["economies"]} for x in (old, s))
    both = sorted(set(a) & set(b))
    out[name] = {"shared_economies": len(both), "rank_corr_gain": spearmanr([a[c]["gain"] for c in both], [b[c]["gain"] for c in both])[0],
                 "rank_corr_own_support": spearmanr([a[c]["own"] for c in both], [b[c]["own"] for c in both])[0], "gain_by_economy": {c: [a[c]["gain"], b[c]["gain"]] for c in both}}
    for g, v in s["groups"].items():
        out["groups"][g][name] = {k: v[k] for k in ("n", "gain")} | ({"profile": v["profile"]} if name == "combined" else {})
a, b = ({e["country"]: np.array(e["profile"]) for e in x["economies"]} for x in (old, new["combined"]))
both = sorted(set(a) & set(b))
d = np.array([[np.linalg.norm(a[i] - b[j]) for j in both] for i in both])
out["profile_distance"] = {"same_economy": np.diag(d).mean(), "other_economy": d[~np.eye(len(d), dtype=bool)].mean()}
(HERE / "comparison.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
print(json.dumps(out, indent=1, default=lambda x: round(float(x), 3)))
