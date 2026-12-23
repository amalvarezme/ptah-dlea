"""Joint local biplot: what it keeps, and whether contrasts between economies agree between data and reports.  Exploratory, stored answers only.

Run from the root of the repository with PYTHONPATH=src.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from FG_TPL_Benchmark import evidence_biplot as eb
from FG_TPL_Benchmark import evidence_rag as er

HERE, CACHE, DRAWS = Path(__file__).parent, Path("../../.papersmith/cache/oe1-r05"), 2000
STUDIES = {"recent": ("evidence-rag-recent", "evidence-rag-recent", ("claude-opus-5-6", "gpt-6.3-astra")), "historical": ("evidence-rag-historical", "evidence-rag", ("claude-opus-5-6",))}
NAMES = list(er.VARIABLES)


def load(study, reader):
    """Cases with their two vectors; `reader` is a model or "both", which keeps what every reader found."""
    folder, work, models = STUDIES[study]
    rows, packets = er.panel_rows(pd.read_csv(CACHE / "ilostat/panel.csv")), json.loads((CACHE / work / "packets.json").read_text())
    raw = [{r["id"]: r["answer"] for r in map(json.loads, (HERE.parent / folder / f"{m}.jsonl").read_text().splitlines())} for m in (models if reader == "both" else [reader])]
    ok = [er.agreed([er.checked(c, a[c["id"]]) for a in raw]) for c in packets]
    eff = {e: eb.stated_effects(rows, e) for e in {c["end"] for c in packets}}
    said = np.array([[a["said"][v] for v in NAMES] for a in ok])
    return packets, said, np.array([eb.report_vector(s, eff[c["end"]]) for s, c in zip(said, packets)]), [a["events"] for a in ok]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def boot_corr(a, b, co, seed=0):
    rng, at = np.random.default_rng(seed), [np.flatnonzero(co == c) for c in np.unique(co)]
    draw = lambda: np.concatenate([at[i] for i in rng.integers(len(at), size=len(at))])  # noqa: E731
    return [corr(a, b), *np.quantile([corr(a[i], b[i]) for i in (draw() for _ in range(DRAWS))], (.025, .975)).tolist()]


def planes(phi, doc):
    """What the best plane of SHAP and the joint plane keep of the three sources."""
    out = {"n": len(phi)}
    for n, b in (("free", eb.fit(phi)), ("joint", eb.fit(phi, doc))):
        a, r = eb.fidelity(b, phi), eb.fidelity(b, doc)
        out[n] = {"shap": a["contributions"], "reports": r["contributions"], "forecast": a["forecast"], "forecast_from_reports": r["forecast"]}
    return out


def study(name, reader):
    P, said, doc, _ = load(name, reader)
    col = lambda k: np.array([c[k] for c in P])  # noqa: E731
    phi, y, f, base, year, co, group = col("shap"), col("target"), col("forecast"), col("base"), col("end") // 4, col("country"), col("group")
    fd, ci = base + doc.sum(1), lambda d: [float(np.nanmean(d)), *er.boot(d, co, DRAWS)]
    peers = lambda i, near: np.flatnonzero((year == year[i]) & (co != co[i]) & ((group == group[i]) | (not near)))  # noqa: E731

    def nearer(cols, near):
        d = np.linalg.norm(phi[:, None][:, :, cols] - doc[None][:, :, cols], axis=2)
        return ci(np.array([d[i, p].mean() - d[i, i] if len(p := peers(i, near)) else np.nan for i in range(len(P))]))

    def within(a, by):  # a contrast between economies of one origin is a difference of values centred on that origin
        return a - np.array([a[by == b].mean() for b in by])

    region = year * 10 + np.unique(group, return_inverse=True)[1]
    err, avg = np.abs(f - y), np.abs((f + fd) / 2 - y)
    swapped = np.array([np.mean([abs((f[i] + base[i] + doc[j].sum()) / 2 - y[i]) for j in peers(i, False)]) for i in range(len(P))])
    near = eb.neighbourhoods(phi, 3).labels_
    per = {}
    for k, v in enumerate(NAMES):
        pair = [(phi[i, k] - phi[j, k]) * (doc[i, k] - doc[j, k]) > 0 for i in range(len(P)) for j in peers(i, False) if j < i and "not_stated" not in (said[i, k], said[j, k]) and said[i, k] != said[j, k]]
        per[v] = {"stated": float((said[:, k] != "not_stated").mean()), "pairs_with_different_direction": len(pair), "same_order": float(np.mean(pair)) if pair else None}
    return {"n": len(P), "economies": len(set(co)),
            "fidelity": {"all_cases": planes(phi, doc), "neighbourhoods": [planes(phi[m], doc[m]) for m in (near == g for g in range(3)) if m.sum() > 5], "groups": {str(g): planes(phi[m], doc[m]) for g in np.unique(group) if (m := group == g).sum() > 5},
                         "held_out": {n: {k: eb.held_out(phi, co, k, d) for k in (1, 2, 3)} for n, d in (("free", None), ("joint", doc))}},
            "own_reports_nearer": {"same_year": nearer(list(range(6)), False), "same_group_and_year": nearer(list(range(6)), True), "without_total": nearer(list(range(1, 6)), False)},
            "contrasts": {"forecast_vs_reports": boot_corr(within(f, year), within(fd, year), co), "forecast_vs_reports_same_group": boot_corr(within(f, region), within(fd, region), co),
                          "outcome_vs_forecast": boot_corr(within(y, year), within(f, year), co), "outcome_vs_reports": boot_corr(within(y, year), within(fd, year), co), "by_input": per},
            "error": {"forecast": float(err.mean()), "reports_only": float(np.abs(fd - y).mean()), "no_change": float(np.abs(y).mean()), "average": float(avg.mean()),
                      "average_minus_forecast": ci(avg - err), "average_minus_shrunk_forecast": ci(avg - np.abs((f + base) / 2 - y)), "own_minus_swapped_reports": ci(avg - swapped)}}


if __name__ == "__main__":
    res = {f"{s} / {m}": study(s, m) for s, (_, _, models) in STUDIES.items() for m in [*models, *(["both"] if len(models) > 1 else [])]}
    (HERE / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(json.loads(json.dumps({k: v["fidelity"] for k, v in res.items()}), parse_float=lambda x: round(float(x), 2))))
