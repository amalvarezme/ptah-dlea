"""Do the inputs beyond total unemployment help the yearly forecast?  Exploratory.  PYTHONPATH=src python compare.py

Origins: third quarter of 2008 to 2024, every economy with data, with or without reports.  Every model is fitted on the targets known then."""
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

from FG_TPL import comparators  # noqa: E402
from FG_TPL_Benchmark import evidence_rag as er  # noqa: E402

PANEL, LEAD = pd.read_csv("../../.papersmith/cache/oe1-r05/ilostat/panel.csv"), er.LEAD
ROWS, TOTAL = er.panel_rows(PANEL), np.array(er.LABELS) == "total"
SERIES = {c: g.set_index("quarter").une15 for c, g in PANEL.groupby("country")}
PENALTIES, SHARES = [10.0 ** k for k in (0, 1, 1.5, 2, 2.5, 3, 3.5, 4)], (0, .1, .2, .4, .7, 1)


def ridge(a, y, penalty, w):
    """Ridge whose inputs are scaled by `w`: a smaller scale is a larger penalty, and zero leaves the input out."""
    b = a * w
    c = b - b.mean(0)
    coef = np.linalg.solve(c.T @ c + penalty * np.eye(c.shape[1]), c.T @ (y - y.mean())) * w
    return coef, y.mean() - coef @ a.mean(0)


def chosen(a, y, end, grid):
    """Penalty and scale of the extra inputs with the lowest error on left-out years, without the origins whose targets overlap them."""
    folds = [(end // 4 == t, (end < 4 * t - LEAD) | (end > 4 * t + 3 + LEAD)) for t in np.unique(end // 4)]

    def loss(penalty, w):
        fits = [(te, ridge(a[tr], y[tr], penalty, w)) for te, tr in folds if tr.sum() > 60]
        return sum(((a[te] @ b + c - y[te]) ** 2).sum() for te, (b, c) in fits)

    return min(grid, key=lambda g: loss(*g))


def sarima(country, end):
    s = SERIES[country]
    s = s[s.index <= end].dropna().values
    path = comparators.predict_local_sarima_changes([s], horizon=LEAD)[0] + s[-1]
    return path[1:LEAD].mean() - s[-4:].mean()


def origin(year):
    warnings.filterwarnings("ignore")
    now = 4 * year + 2
    tr, te = [r for r in ROWS if r["end"] + LEAD <= now], [r for r in ROWS if r["end"] == now]
    x, y, t, end = np.array([r["x"] for r in tr]), np.array([r["y"] for r in tr]), np.array([r["x"] for r in te]), np.array([r["end"] for r in tr])
    trees = HistGradientBoostingRegressor(max_iter=150, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=1, random_state=0).fit(x, y).predict(t)
    med = np.nanmedian(x, 0)
    x, t = np.where(np.isnan(x), med, x), np.where(np.isnan(t), med, t)
    a, b = (x - x.mean(0)) / (x.std(0) + 1e-9), (t - x.mean(0)) / (x.std(0) + 1e-9)
    f = {"no_change": np.zeros(len(te)), "sarima_by_economy": np.array([sarima(r["country"], now) for r in te]), "six_inputs": er.forecast(ROWS, te, now)[0], "six_inputs_trees": trees}
    one = np.ones(len(TOTAL))
    for name, grid in (("total_only", [(p, TOTAL * 1.0) for p in PENALTIES]), ("six_inputs_blocked", [(p, one) for p in PENALTIES]), ("six_inputs_two_penalties", [(p, np.where(TOTAL, 1.0, s)) for p in PENALTIES for s in SHARES])):
        g = chosen(a, y, end, grid)
        coef, c = ridge(a, y, *g)
        f[name] = b @ coef + c
        if name.endswith("penalties"):
            extra = float(g[1][~TOTAL][0])
    return [{"country": r["country"], "year": year, "target": r["y"], **{k: float(v[i]) for k, v in f.items()}} for i, r in enumerate(te)], (year, extra)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    got = Parallel(min(17, os.cpu_count() or 1))(delayed(origin)(y) for y in range(2008, 2025))
    d, out = pd.DataFrame([r for part, _ in got for r in part]), {"scale_of_extra_inputs": dict(g for _, g in got), "periods": {}}
    models = [c for c in d.columns if c not in ("country", "year", "target")]
    for name, m in (("2008-2015", d.year < 2016), ("2016-2021", d.year.between(2016, 2021)), ("2022-2024", d.year > 2021), ("without 2019-2020", ~d.year.isin([2019, 2020])), ("all", d.year > 0)):
        e = d[m]
        err = {k: (e[k] - e.target).abs().values for k in models}
        out["periods"][name] = {"n": len(e), "economies": int(e.country.nunique()), **{k: {"mae": float(v.mean()), "minus_total_only": [float((v - err["total_only"]).mean()), *er.boot(v - err["total_only"], e.country.values, 2000)]} for k, v in err.items()}}
    Path(__file__).with_name("summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out["scale_of_extra_inputs"])
    for p, v in out["periods"].items():
        print("##", p, v["n"], *(f"\n  {k:26}{v[k]['mae']:.3f}  " + " ".join(f"{q:+.3f}" for q in v[k]["minus_total_only"]) for k in models))
