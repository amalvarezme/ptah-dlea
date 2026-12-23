"""Post hoc checks, written after seeing that the declared test passed.  They do not change its outcome.  Run from the root of the repository with PYTHONPATH=src."""
import json
from pathlib import Path

import numpy as np

from FG_TPL_Benchmark import evidence_rag as er

HERE = Path(__file__).parent
P = json.loads(Path("../../.papersmith/cache/oe1-r05/evidence-rag-recent/packets.json").read_text())
phi, ch, co = np.array([c["shap"] for c in P]), np.array([c["change"] for c in P], float), np.array([c["country"] for c in P])
year, names, out = np.array([c["end"] // 4 for c in P]), list(er.VARIABLES), {}
for m in ("claude-opus-5-6", "gpt-6.3-astra"):
    raw = {r["id"]: r["answer"] for r in map(json.loads, (HERE / f"{m}.jsonl").read_text().splitlines())}
    said = np.array([[er.checked(c, raw[c["id"]])["said"][v] for v in names] for c in P])

    def gain(weights=phi, tol=0.3):
        er.TOL = tol
        own, other = er.backed(weights, ch, said, year, co)
        return own - other

    g = gain()
    loo = {c: g[co != c].mean() for c in set(co)}
    conf = np.array([[er.verdict(a, b) == "confirmed" for a, b in zip(s, c)] for s, c in zip(said, ch)])
    w, rng = np.abs(phi) / np.abs(phi).sum(1, keepdims=True), np.random.default_rng(0)
    null = np.array([(w[rng.permutation(len(w))] * conf).sum(1).mean() for _ in range(4999)])
    obs, only = (w * conf).sum(1).mean(), np.zeros_like(phi)
    only[:, 0] = 1
    out[m] = {"tolerance": {t: [gain(tol=t).mean(), *er.boot(gain(tol=t), co, 2000)] for t in (0.1, 0.2, 0.5)},
              "without_one_economy": {"lowest": min((v, k) for k, v in loo.items()), "highest": max((v, k) for k, v in loo.items())},
              "by_year": {int(y): [int((year == y).sum()), g[year == y].mean()] for y in np.unique(year)},
              "equal_weights": [gain(np.ones_like(phi)).mean(), *er.boot(gain(np.ones_like(phi)), co, 2000)],
              "own_weights_against_another_case": [obs, null.mean(), (1 + (null >= obs).sum()) / 5000],
              "total_unemployment_only": [gain(only).mean(), *er.boot(gain(only), co, 2000)]}
(HERE / "robustness.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
print(json.dumps(out, default=lambda x: round(float(x), 3)))
