"""Does SHAP add anything to the agreement between reports and data?  Post hoc, asked for by the plausibility round; no new reading.

Each row replaces the SHAP weights by others and keeps readings, verdicts and peers.  `own_minus_it` is the paired difference of the gain.
Run from the root of the repository with PYTHONPATH=src.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from FG_TPL_Benchmark import evidence_rag as er

HERE, CACHE = Path(__file__).parent, Path("../../.papersmith/cache/oe1-r05")
ROWS, NAMES, DRAWS = er.panel_rows(pd.read_csv(CACHE / "ilostat/panel.csv")), list(er.VARIABLES), 2000
LAB = np.array(er.LABELS)


def standardised(cases):
    """Size of the standardised inputs by variable, as the ridge of each origin sees them, without its coefficients; and the SHAP check."""
    at, z, phi = {(r["country"], r["end"]): r for r in ROWS}, [], []
    for c in cases:
        tr = np.array([r["x"] for r in ROWS if r["end"] + er.LEAD <= c["end"]])
        med = np.nanmedian(tr, 0)
        tr, t = np.where(np.isnan(tr), med, tr), at[c["country"], c["end"]]["x"]
        v = np.abs((np.where(np.isnan(t), med, t) - tr.mean(0)) / (tr.std(0) + 1e-9))
        z.append([v[LAB == n].sum() for n in NAMES])
        phi.append(er.forecast(ROWS, [at[c["country"], c["end"]]], c["end"])[2][0] if len(phi) < 5 else None)
    assert np.allclose(np.array(phi[:5]), [c["shap"] for c in cases[:5]])
    return np.array(z)


def study(packets, answers):
    raw = {r["id"]: r["answer"] for r in map(json.loads, answers.read_text().splitlines())}
    phi, ch, co = np.array([c["shap"] for c in packets]), np.array([c["change"] for c in packets], float), np.array([c["country"] for c in packets])
    year, group = np.array([c["end"] // 4 for c in packets]), np.array([c["group"] for c in packets])
    said = np.array([[er.checked(c, raw[c["id"]])["said"][v] for v in NAMES] for c in packets])
    share = np.abs(phi) / np.abs(phi).sum(1, keepdims=True)
    peer = np.array([share[(year == year[i]) & (co != co[i])].mean(0) for i in range(len(phi))])
    region = year * 10 + np.unique(group, return_inverse=True)[1]

    def gain(w, block=year):
        own, other = er.backed(w, ch, said, block, co)
        return own - other

    ci = lambda d: [float(np.nanmean(d)), *er.boot(d, co, DRAWS)]  # noqa: E731
    base, out = gain(phi), {"n": len(phi), "own_shap": ci(gain(phi))}
    for n, w in {"equal": np.ones_like(phi), "mean_profile": np.tile(share.mean(0), (len(phi), 1)), "standardised_input": standardised(packets), "peers_same_year": peer}.items():
        out[n] = {"gain": ci(gain(w)), "own_minus_it": ci(base - gain(w))}
    rest = phi.copy()
    rest[:, 0] = 0
    out["without_total"] = ci(gain(rest))
    reg = gain(phi, region)
    out["same_group_and_year"] = {"with_peers": int((~np.isnan(reg)).sum()), "gain": ci(reg), "without_total": ci(gain(rest, region))}
    out["total_alone_by_reference"] = {}
    only = np.zeros_like(phi)
    only[:, 0] = 1
    for n, b in (("year", year), ("group_and_year", region)):
        out["total_alone_by_reference"][n] = ci(gain(only, b))
    return out


if __name__ == "__main__":
    res = {}
    for name, folder, work, models in (("recent", HERE, "evidence-rag-recent", ("claude-opus-5-6", "gpt-6.3-astra")), ("historical", HERE.parent / "evidence-rag-historical", "evidence-rag", ("claude-opus-5-6",))):
        packets = json.loads((CACHE / work / "packets.json").read_text())
        for m in models:
            res[f"{name} / {m}"] = study(packets, folder / f"{m}.jsonl")
    (HERE / "attribution_check.json").write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res.items():
        print("##", k)
        for a, b in v.items():
            print("  ", a, json.dumps(b, default=float) if not isinstance(b, (list, dict)) else json.dumps(json.loads(json.dumps(b), parse_float=lambda x: round(float(x), 3))))
