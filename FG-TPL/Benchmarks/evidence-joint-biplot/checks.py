"""Checks asked for by the plausibility round.  Post hoc, stored readings.  PYTHONPATH=src python checks.py

Ceiling: the report vector built from the directions seen in the data, as if every report were complete and right.
Permutation: whole report vectors are exchanged between the economies of one origin, 1999 times."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import study as st  # noqa: E402

from FG_TPL_Benchmark import evidence_biplot as eb  # noqa: E402
from FG_TPL_Benchmark import evidence_rag as er  # noqa: E402

PERMUTATIONS = 1999


def held_out_loss(phi, co, k, doc):
    """Squared error for each case, by planes that never saw its economy."""
    loss = np.zeros(len(phi))
    for c in np.unique(co):
        out = co == c
        tr, text = phi[~out], None if doc is None else doc[~out]
        km, whole = eb.neighbourhoods(tr, k), eb.fit(tr, text)
        near = km.predict(phi[out])
        for i, g in zip(np.flatnonzero(out), near):
            m = km.labels_ == g
            b = eb.fit(tr[m], None if text is None else text[m]) if m.sum() > 5 else {**whole, "centre": tr[m].mean(0), "origin": tr[m].mean(0)}
            loss[i] = ((phi[i] - eb.recover(b, eb.place(b, phi[i:i + 1]))[0]) ** 2).sum()
    return loss


def main():
    rows, res = er.panel_rows(pd.read_csv(st.CACHE / "ilostat/panel.csv")), {}
    for name, reader in (("recent", "claude-opus-5-6"), ("recent", "gpt-6.3-astra"), ("historical", "claude-opus-5-6")):
        P, said, doc, _ = st.load(name, reader)
        col = lambda k: np.array([c[k] for c in P])  # noqa: E731
        phi, y, base, year, co = col("shap"), col("target"), col("base"), col("end") // 4, col("country")
        eff = {e: eb.stated_effects(rows, e) for e in set(col("end"))}
        seen = np.array([[eb.direction(np.nan if v is None else v) for v in c["change"]] for c in P])
        full = np.array([eb.report_vector(s, eff[c["end"]]) for s, c in zip(seen, P)])
        masked = np.where(said == "not_stated", 0, full)
        w = lambda a: a - np.array([a[year == t].mean(0) for t in year])  # noqa: E731
        rng = np.random.default_rng(0)
        perms = []
        for _ in range(PERMUTATIONS):
            p = np.arange(len(P))
            for t in np.unique(year):
                p[year == t] = rng.permutation(p[year == t])
            perms.append(p)

        def agree(cols):
            a, b = w(phi[:, cols].sum(1)), w(doc[:, cols].sum(1))
            if b.std() < 1e-12:
                return None
            r = st.corr(a, b)
            return {"corr_ci": st.boot_corr(a, b, co), "p": float((1 + sum(st.corr(a, b[p]) >= r for p in perms)) / (PERMUTATIONS + 1))}

        z = np.column_stack([w(phi.sum(1)), w(doc.sum(1)), w(full.sum(1))])
        part = lambda a, b, c: st.corr(*(v - c @ np.linalg.lstsq(c, v, rcond=None)[0] for v in (a, b)))  # noqa: E731
        at, draw = [np.flatnonzero(co == c) for c in np.unique(co)], np.random.default_rng(0)
        picks = [np.concatenate([at[i] for i in draw.integers(len(at), size=len(at))]) for _ in range(st.DRAWS)]
        partial = lambda c: [part(w(y), z[:, 1], c), *np.quantile([part(w(y)[i], z[i, 1], c[i]) for i in picks], (.025, .975)).tolist()]  # noqa: E731
        res[f"{name} / {reader}"] = {
            "base_by_origin": {int(t): float(base[year == t][0]) for t in np.unique(year)},
            "contrast": {"all_inputs": agree(list(range(6))), "without_total": agree(list(range(1, 6))), "by_input": {v: agree([k]) for k, v in enumerate(er.VARIABLES)}},
            "ceiling": {"every_input": st.boot_corr(z[:, 0], z[:, 2], co), "only_stated_inputs": st.boot_corr(z[:, 0], w(masked.sum(1)), co)},
            "outcome": {"forecast": st.corr(w(y), z[:, 0]), "reports": st.corr(w(y), z[:, 1]), "seen_directions": st.corr(w(y), z[:, 2]), "reports_given_forecast": partial(z[:, :1]), "reports_given_forecast_and_seen_directions": partial(z[:, [0, 2]])},
        }
        if name == "historical" or reader.startswith("claude"):
            tot = ((phi - phi.mean(0)) ** 2).sum(1).mean()
            L = {(n, k): held_out_loss(phi, co, k, d) for n, d in (("best", None), ("joint", doc)) for k in (1, 3)}
            ci = lambda d: [float(d.mean() / tot), *(q / tot for q in er.boot(d, co, st.DRAWS))]  # noqa: E731
            res[f"{name} / {reader}"]["held_out_gain"] = {"local_over_global_best": ci(L["best", 1] - L["best", 3]), "local_over_global_joint": ci(L["joint", 1] - L["joint", 3]), "joint_minus_best_global": ci(L["best", 1] - L["joint", 1]), "local_joint_over_global_best": ci(L["best", 1] - L["joint", 3])}
    Path(__file__).with_name("checks.json").write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res.items():
        print("##", k)
        for a, b in v.items():
            print("  ", a, json.dumps(json.loads(json.dumps(b), parse_float=lambda x: round(float(x), 3))))


if __name__ == "__main__":
    main()
