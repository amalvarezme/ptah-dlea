"""Rival planes on economies left out of the fit, and the joint biplot of a nonlinear forecaster.  Exploratory, stored readings.

PYTHONPATH=src python rivals.py"""
import itertools
import json
import math
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import study as st  # noqa: E402

from FG_TPL_Benchmark import evidence_biplot as eb  # noqa: E402
from FG_TPL_Benchmark import evidence_rag as er  # noqa: E402

LAB, K, BACKGROUND, KNOWN, PERMUTATIONS = np.array(er.LABELS), len(er.VARIABLES), 60, 400, 1999
SETS = [np.array(s) for s in itertools.product([False, True], repeat=K)]


# ---------------------------------------------------------------- planes
def directions(name, phi, doc):
    """Two directions of the contributions for each design; the axes are calibrated afterwards in the same way for all."""
    from sklearn.cross_decomposition import PLSRegression

    x = np.vstack([phi, doc])
    c = x - x.mean(0)
    if name == "joint":
        return eb.fit(phi, doc)["plane"].T
    if name == "best_shap_plane":
        return eb.fit(phi)["plane"].T
    if name == "stacked_pca":
        return np.linalg.svd(c, full_matrices=False)[2][:2].T
    if name == "pls":
        return PLSRegression(2, scale=False).fit(c, c.sum(1)).x_rotations_
    return np.zeros((K, 1))  # the mean of the neighbourhood and nothing else


def left_out(name, phi, doc, co, k):
    """Share of the variance read for economies that shaped neither the neighbourhoods, nor the plane, nor its axes."""
    miss = np.zeros(4)
    size = lambda a, b: np.array([(a ** 2).sum(), (b ** 2).sum(), (a.sum(1) ** 2).sum(), (b.sum(1) ** 2).sum()])  # noqa: E731
    for c in np.unique(co):
        out = co == c
        tr, text = phi[~out], doc[~out]
        km = eb.neighbourhoods(tr, k)
        near = km.predict(phi[out])
        for g in set(near):
            m = km.labels_ == g
            m = m if m.sum() > 5 else np.ones(len(tr), bool)
            w, x = directions(name, tr[m], text[m]), np.vstack([tr[m], text[m]])
            coef = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x @ w]), x, rcond=None)[0]
            a, b = (q[out][near == g] for q in (phi, doc))
            miss += size(*(q - np.column_stack([np.ones(len(q)), q @ w]) @ coef for q in (a, b)))
    return dict(zip(("shap", "reports", "forecast", "forecast_from_reports"), (1 - miss / size(phi - phi.mean(0), doc - doc.mean(0))).round(4).tolist()))


# ---------------------------------------------------------------- nonlinear forecaster
def shapley(predict, x, back):
    """Exact Shapley values of the six groups of inputs, with the mean over `back` for the inputs left out."""
    val = []
    for s in SETS:
        on = s[[list(er.VARIABLES).index(v) for v in LAB]]
        z = np.where(on, x[:, None], back[None]).reshape(-1, x.shape[1])
        val.append(predict(z).reshape(len(x), len(back)).mean(1))
    at, phi = {tuple(s): v for s, v in zip(SETS, val)}, np.zeros((len(x), K))
    for s in SETS:
        for j in np.flatnonzero(~s):
            t = s.copy()
            t[j] = True
            n = s.sum()
            phi[:, j] += math.factorial(n) * math.factorial(K - n - 1) / math.factorial(K) * (at[tuple(t)] - at[tuple(s)])
    return phi, at[tuple(np.zeros(K, bool))]


def trees(rows, cases, end, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng, known = np.random.default_rng(seed), [r for r in rows if r["end"] + er.LEAD <= end]
    x, y = np.array([r["x"] for r in known]), np.array([r["y"] for r in known])
    fit = HistGradientBoostingRegressor(max_iter=150, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=1, random_state=0).fit(x, y)
    back, some = x[rng.choice(len(x), min(BACKGROUND, len(x)), replace=False)], rng.choice(len(x), min(KNOWN, len(x)), replace=False)
    at = {r["country"]: r["x"] for r in rows if r["end"] == end}
    t = np.array([at[c] for c in cases])
    phi, base = shapley(fit.predict, t, back)
    assert np.allclose(base + phi.sum(1), fit.predict(t))
    past, word = shapley(fit.predict, x[some], back)[0], np.array([[eb.direction(c) for c in known[i]["change"]] for i in some])
    eff = {v: {d: float((past[word[:, k] == d, k] - past[:, k].mean()).mean()) if (word[:, k] == d).any() else 0.0 for d in ("rise", "fall", "stable")} for k, v in enumerate(er.VARIABLES)}
    return end, dict(zip(cases, phi)), eff


def agreement(phi, doc, year, co):
    w = lambda a: a - np.array([a[year == t].mean(0) for t in year])  # noqa: E731
    rng, out = np.random.default_rng(0), {}
    for name, cols in (("all_inputs", range(K)), ("without_total", range(1, K))):
        a, b, null = w(phi[:, list(cols)].sum(1)), w(doc[:, list(cols)].sum(1)), []
        for _ in range(PERMUTATIONS):
            p = np.arange(len(a))
            for t in np.unique(year):
                p[year == t] = rng.permutation(p[year == t])
            null.append(st.corr(a, b[p]))
        out[name] = {"corr_ci": st.boot_corr(a, b, co), "p": float((1 + sum(np.array(null) >= st.corr(a, b))) / (PERMUTATIONS + 1))}
    return out


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    rows, res = er.panel_rows(pd.read_csv(st.CACHE / "ilostat/panel.csv")), {}
    for name, reader in (("recent", "both"), ("historical", "claude-opus-5-6")):
        P, said, doc, _ = st.load(name, reader)
        phi, co, end = np.array([c["shap"] for c in P]), np.array([c["country"] for c in P]), np.array([c["end"] for c in P])
        jobs = [(n, k) for n in ("joint", "best_shap_plane", "stacked_pca", "pls") for k in (1, 3)] + [("means_only", 3)]
        got = Parallel(min(9, os.cpu_count() or 1))(delayed(left_out)(n, phi, doc, co, k) for n, k in jobs)
        fits = Parallel(min(9, os.cpu_count() or 1))(delayed(trees)(rows, co[end == e].tolist(), int(e)) for e in np.unique(end))
        vec, eff = {(c, e): v for e, d, _ in fits for c, v in d.items()}, {e: f for e, _, f in fits}
        tphi, tdoc = np.array([vec[c, e] for c, e in zip(co, end)]), np.array([eb.report_vector(s, eff[e]) for s, e in zip(said, end)])
        share = lambda q: (np.abs(q) / np.abs(q).sum(1, keepdims=True)).mean(0).round(3).tolist()  # noqa: E731
        res[name] = {"left_out": {f"{n}, {k} neighbourhoods" if k > 1 else n: g for (n, k), g in zip(jobs, got)},
                     "ridge": {"agreement": agreement(phi, doc, end, co), "mean_share": share(phi)},
                     "trees": {"agreement": agreement(tphi, tdoc, end, co), "mean_share": share(tphi), "planes": st.planes(tphi, tdoc), "corr_with_ridge_by_input": [st.corr(tphi[:, k], phi[:, k]) for k in range(K)]}}
    Path(__file__).with_name("rivals.json").write_text(json.dumps(res, indent=1) + "\n")
    r = lambda o: json.dumps(json.loads(json.dumps(o), parse_float=lambda x: round(float(x), 2)))  # noqa: E731
    for n, v in res.items():
        print("##", n, *(f"\n  {a:34}{r(b)}" for a, b in v["left_out"].items()), *(f"\n  {m} {k}: {r(q)}" for m in ("ridge", "trees") for k, q in v[m].items()))
