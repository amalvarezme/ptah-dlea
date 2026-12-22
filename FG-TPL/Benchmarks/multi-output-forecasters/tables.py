"""Forecasters on lagged features: references, ridge, boosted trees and TabICLv2 (a transformer pre-trained on synthetic tables).

python tables.py OUT.npz reference|ridge|trees|tabicl ...   Suffixes as in nets.py; tabicl needs the environment with that package."""
import sys
import warnings

import common as cm
import numpy as np
from joblib import Parallel, delayed

PENALTIES = [10.0 ** k for k in range(5)]


def reference(d, year):
    """No change and the change seen from the same quarter one year before."""
    idx = cm.fold(d, year)["test"][0]
    x = d["x"][idx][..., 0]
    back = np.column_stack([x[:, cm.L - 1 - 4 + h] - x[:, -1] for h in range(1, cm.H + 1)])
    return idx, {"no_change": np.zeros((len(idx), cm.H)), "seasonal_naive": np.nan_to_num(back)}


def features(d, idx, stats, extra, s):
    f, stats = cm.tabular(d, idx, stats, extra)
    return np.column_stack([f, np.log(s[d["country"][idx]])]), stats


def fit_predict(kind, extra, d, part, idx, penalty=None, at=None, **options):
    """Forecasts of the samples `idx` of `at`, by default the same data; `options` reach TabICLv2 only."""
    (tr, y), at = part, at or d
    s = cm.scales(d, tr, y)
    a, stats = features(d, tr, None, extra, s)
    b, t, out = features(at, idx, stats, extra, s)[0], y[tr] / s[d["country"][tr]][:, None], []
    for h in range(cm.H):
        ok = ~np.isnan(t[:, h])
        if kind == "ridge":
            u, v = np.nan_to_num(a[ok]), np.nan_to_num(b)
            m, sd = u.mean(0), u.std(0) + 1e-6
            u, v, w = (u - m) / sd, (v - m) / sd, np.clip(t[ok, h], -4, 4)
            out.append(v @ np.linalg.solve(u.T @ u + penalty * np.eye(u.shape[1]), u.T @ (w - w.mean())) + w.mean())
        elif kind == "trees":
            from sklearn.ensemble import HistGradientBoostingRegressor

            out.append(HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=1, random_state=0).fit(a[ok], t[ok, h]).predict(b))
        else:
            from tabicl import TabICLRegressor

            fit = TabICLRegressor(**{"n_estimators": 4, "device": "cpu", "random_state": 0, "n_jobs": 1, **options}).fit(a[ok], t[ok, h])
            out.append(np.concatenate([fit.predict(q, output_type="median") for q in np.array_split(b, -(-len(b) // 4000))]))
    return np.column_stack(out) * s[at["country"][idx]][:, None]


def run(name, year):
    warnings.filterwarnings("ignore")
    d, (kind, mode) = cm.load(), name.split("/")
    p = cm.fold(d, year)
    idx, penalty = p["test"][0], None
    if kind == "ridge":
        va, yv = p["valid"]
        penalty = min(PENALTIES, key=lambda q: np.nanmean(np.abs(fit_predict(kind, mode == "x", d, p["inner"], va, q) - yv[va])))
    return name, idx, fit_predict(kind, mode == "x", d, p["train"], idx, penalty)


if __name__ == "__main__":
    out, kinds = sys.argv[1], sys.argv[2:]
    d, pred = cm.load(), {}
    years = [*cm.DEV, *cm.TEST]
    if "reference" in kinds:
        for y in years:
            idx, r = reference(d, y)
            for n, p in r.items():
                pred.setdefault(n, np.full((1, *d["y"].shape), np.nan))[0, idx] = p
    names = [f"{k}/{m}" for k in kinds if k != "reference" for m in ("u", "x")]
    for n, idx, p in Parallel(6 if "tabicl" in kinds else 14)(delayed(run)(n, y) for n in names for y in years):
        pred.setdefault(n, np.full((1, *d["y"].shape), np.nan))[0, idx] = p
    np.savez(out, **{n.replace("/", "__"): p for n, p in pred.items()})
