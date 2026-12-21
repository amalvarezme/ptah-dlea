"""Per-economy and per-lead detail of the real-panel forecasting comparison, plus three training regimes for ridge.

Re-evaluates the models of `real_ilostat_poc`, `real_ilostat_e4_e6` and `real_ilostat_e5g_trackx` with the same data,
seeds and settings, and stores every forecast. It adds one descriptive question about the training regime of the same
direct ridge model: fitted on one economy (`local`), on all economies (`pooled`), on all economies plus penalized
economy intercepts (`pooled_effects`), or on all economies except the one that is forecast (`pooled_unseen`).

SARIMA receives each series on its calendar, with absent quarters as missing values. The earlier runs dropped them,
which misaligned the seasonal lag of seven economies; those forecasts are kept as `sarima_collapsed`.

Four checks answer reviewer questions: a wider penalty grid with folds that keep whole economies apart
(`ridge_grouped_cv`), a higher epoch limit (`mlp_300`), one network per economy (`mlp_local`), and SARIMA as above.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold, KFold

from FG_TPL import comparators, forecasting
from FG_TPL_Benchmark.e3_campaign import _set_single_thread
from FG_TPL_Benchmark.real_ilostat_e4_e6 import SEEDS_10
from FG_TPL_Benchmark.real_ilostat_e5g_trackx import TRACK_X_VARS, _train_itf_seed
from FG_TPL_Benchmark.real_ilostat_poc import (
    EXPECTED_SHA256, HORIZON, Q_DEV_END, WINDOW, _country_balanced_weights, _extract_e5_origins, _select_ridge_alpha,
    _train_torch_es,
)

ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)  # wider than the pooled grid, so short local samples can shrink more
N_BOOT = 4999
GROUPED_ALPHAS = tuple(10.0 ** k for k in range(-5, 3))
MIN_LOCAL_WINDOWS = 40  # below this, the 16 validation windows leave too few to train a network on one economy
CHECKS = ("sarima_collapsed", "ridge_grouped_cv", "mlp_300", "mlp_local")


NEURAL = {
    "mlp": lambda d: comparators.ShallowMLP(d, hidden=32, out_dim=HORIZON, dropout=0.1),
    "nhits": lambda d: comparators.CompactNHiTS(d, out_dim=HORIZON, hidden=32, pools=(4, 2, 1)),
    "tft": lambda d: comparators.CompactTFT(d, d_model=16, out_dim=HORIZON, n_heads=2, dropout=0.1),
}


def neural_seed(task: dict[str, Any]) -> dict[str, Any]:
    """One seed of one network. The seed is set before the weights are drawn; `real_ilostat_e4_e6` sets it only inside
    training, so its initial weights depend on what the worker process ran earlier."""
    _set_single_thread()
    torch.manual_seed(int(task["seed"]))
    net = NEURAL[task["name"]](task["x_tr"].shape[1])
    net, epochs, s = _train_torch_es(net, task["x_tr"], task["y_tr"], task["w_tr"], seed=int(task["seed"]),
                                     max_epochs=int(task.get("max_epochs", 80)))
    with torch.no_grad():
        pred = net(torch.tensor((task["x_rp"] - s["mean"]) / s["std"], dtype=torch.float32)).numpy().astype(np.float64)
    return {"pred": pred, "epochs": int(epochs)}


def calendar_prefixes(df: pd.DataFrame, origins: list[dict[str, Any]]) -> list[np.ndarray]:
    """Whole past of each origin on a regular quarterly calendar; absent quarters are missing values."""
    tables = {str(c): g.set_index("quarter")["une15"] for c, g in df.groupby("country")}
    out = []
    for o in origins:
        s = tables[o["country"]]
        out.append(s.reindex(range(int(s.index.min()), int(o["origin_q"]) + 1)).to_numpy(dtype=np.float64))
    return out


def grouped_alpha(x: np.ndarray, y: np.ndarray, countries: np.ndarray) -> tuple[float, dict[float, float]]:
    """Ridge penalty by cross-validation with whole economies held out, so no fold shares overlapping windows."""
    folds = list(GroupKFold(n_splits=min(4, len(np.unique(countries)))).split(x, y, countries))
    scores = {a: float(np.mean([np.abs(y[v] - _fit_predict(x[t], y[t], countries[t], x[v], a)).mean() for t, v in folds]))
              for a in GROUPED_ALPHAS}
    return min(scores, key=scores.get), scores


def multivariate_histories(df: pd.DataFrame, origins: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """[n, 8 variables, 8 quarters] histories of the given origins, and the mask of complete cases."""
    out = np.full((len(origins), len(TRACK_X_VARS), WINDOW), np.nan)
    tables = {str(c): g.set_index("quarter")[list(TRACK_X_VARS)] for c, g in df.groupby("country")}
    for i, o in enumerate(origins):
        out[i] = tables[o["country"]].loc[o["origin_q"] - WINDOW + 1 : o["origin_q"]].to_numpy(dtype=np.float64).T
    return out, np.isfinite(out).all(axis=(1, 2))


def _fit_predict(x, y, countries, x_new, alpha):
    fit = forecasting.fit_f0_direct_ridge(x, y, _country_balanced_weights(countries), alpha_rid=alpha)
    return forecasting.predict_ridge(fit, x_new)


def _cv_alpha(x: np.ndarray, y: np.ndarray, countries: np.ndarray) -> float:
    folds = list(KFold(n_splits=4, shuffle=True, random_state=1701).split(x))
    scores = [np.mean([np.abs(y[v] - _fit_predict(x[t], y[t], countries[t], x[v], a)).mean() for t, v in folds]) for a in ALPHAS]
    return ALPHAS[int(np.argmin(scores))]


def ridge_regimes(x_tr, y_tr, c_tr, x_rp, c_rp, alpha: float) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Forecasts of the same direct ridge model under the four training regimes.

    The penalty of `pooled_effects` is chosen by the same cross-validation, because it also shrinks the intercepts.
    """
    names = np.unique(c_tr)
    onehot = lambda c: (c[:, None] == names[None, :]).astype(float)
    preds = {k: np.full((len(x_rp), HORIZON), np.nan) for k in ("local", "pooled_unseen")}
    preds["pooled"] = _fit_predict(x_tr, y_tr, c_tr, x_rp, alpha)
    x_fx = np.hstack([x_tr, onehot(c_tr)])
    chosen = {"pooled_effects": _cv_alpha(x_fx, y_tr, c_tr)}
    preds["pooled_effects"] = _fit_predict(x_fx, y_tr, c_tr, np.hstack([x_rp, onehot(c_rp)]), chosen["pooled_effects"])
    for c in np.unique(c_rp):
        own, new = c_tr == c, c_rp == c
        chosen[str(c)] = _cv_alpha(x_tr[own], y_tr[own], c_tr[own])
        preds["local"][new] = _fit_predict(x_tr[own], y_tr[own], c_tr[own], x_rp[new], chosen[str(c)])
        preds["pooled_unseen"][new] = _fit_predict(x_tr[~own], y_tr[~own], c_tr[~own], x_rp[new], alpha)
    return preds, chosen


def by_economy(values: np.ndarray, countries: np.ndarray) -> np.ndarray:
    return np.array([values[countries == c].mean(axis=0) for c in np.unique(countries)])


def metrics(y: np.ndarray, p: np.ndarray, c: np.ndarray, scale: dict[str, float]) -> dict[str, Any]:
    """Multi-output scores, averaged within each economy and then across economies."""
    err = p - y
    abs_c, sq_c, uniq = by_economy(np.abs(err), c), by_economy(err ** 2, c), np.unique(c)
    sc = np.array([scale[str(k)] for k in uniq])[:, None]
    return {
        "n_origins": int(len(y)), "n_economies": int(len(uniq)),
        "mae_h": abs_c.mean(0).tolist(), "path_mae": float(abs_c.mean()),
        "rmse_h": np.sqrt(sq_c.mean(0)).tolist(), "path_rmse": float(np.sqrt(sq_c.mean())),
        "mase_h": (abs_c / sc).mean(0).tolist(), "path_mase": float((abs_c / sc).mean()),
        "change_mae": float(by_economy(np.abs(np.diff(err, axis=1)).mean(1), c).mean()),
        "bias": float(by_economy(err.mean(1), c).mean()),
    }


def paired(y, p, ref, c, seed: int = 1701) -> dict[str, Any]:
    """Economy-clustered bootstrap of the MAE difference model minus reference, by lead and for the path."""
    d = by_economy(np.abs(p - y) - np.abs(ref - y), c)
    d = np.hstack([d, d.mean(1, keepdims=True)])
    idx = np.random.default_rng(seed).integers(0, len(d), size=(N_BOOT, len(d)))
    b = d[idx].mean(1)
    pv = 2 * np.minimum((1 + (b <= 0).sum(0)) / (N_BOOT + 1), (1 + (b >= 0).sum(0)) / (N_BOOT + 1))
    return {
        "columns": ["h1", "h2", "h3", "h4", "path"], "mean": d.mean(0).tolist(),
        "ci95": np.quantile(b, [0.025, 0.975], axis=0).T.tolist(), "p": np.minimum(pv, 1).tolist(),
        "economies_better": int((d[:, -1] < 0).sum()), "n_economies": int(len(d)),
    }


def holm(p: dict[str, float]) -> dict[str, float]:
    out, run = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        run = max(run, min(1.0, (len(p) - i) * v))
        out[k] = run
    return out


def seasonal_scale(df: pd.DataFrame) -> dict[str, float]:
    """Mean absolute four-quarter change of each economy through 2022Q4, the scale of MASE."""
    out = {}
    for c, g in df[df["quarter"] <= Q_DEV_END].groupby("country"):
        s = g.set_index("quarter")["une15"]
        out[str(c)] = float((s - s.reindex(s.index - 4).to_numpy()).abs().mean())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, default=Path("../../.papersmith/cache/oe1-r05/ilostat/panel.csv"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args(argv)
    _set_single_thread()
    t0, path = time.perf_counter(), a.panel.resolve()
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise ValueError(f"SHA mismatch: {sha}")
    df = pd.read_csv(path)
    dev, rep = _extract_e5_origins(df)
    arr = lambda rows, k: np.stack([r[k] for r in rows])
    x_tr, y_tr, c_tr = arr(dev, "feat"), arr(dev, "target"), np.array([r["country"] for r in dev])
    x_rp, y_rp, c_rp = arr(rep, "feat"), arr(rep, "target"), np.array([r["country"] for r in rep])
    w_tr = _country_balanced_weights(c_tr)
    alpha, _ = _select_ridge_alpha(x_tr, y_tr, w_tr)

    a_grouped, grouped_scores = grouped_alpha(x_tr, y_tr, c_tr)
    regimes, local_alpha = ridge_regimes(x_tr, y_tr, c_tr, x_rp, c_rp, alpha)
    preds = {
        "seasonal_naive": comparators.predict_seasonal_naive_changes(arr(rep, "hist"), horizon=HORIZON),
        "sarima_local": comparators.predict_local_sarima_changes(calendar_prefixes(df, rep), horizon=HORIZON),
        "sarima_collapsed": comparators.predict_local_sarima_changes([r["prefix"] for r in rep], horizon=HORIZON),
        "ridge_grouped_cv": _fit_predict(x_tr, y_tr, c_tr, x_rp, a_grouped),
        "ridge_pooled": regimes["pooled"], "ridge_local": regimes["local"],
        "ridge_pooled_effects": regimes["pooled_effects"], "ridge_pooled_unseen": regimes["pooled_unseen"],
        "elastic_net": comparators.fit_predict_elastic_net(x_tr, y_tr, x_rp, l1_ratio=0.5, alpha=0.01, seed=1701)[0],
        "gaussian_process": comparators.fit_predict_gp(x_tr, y_tr, x_rp, seed=1701, max_train=200)[0],
    }
    mv_tr, ok_tr = multivariate_histories(df, dev)
    mv_rp, ok_rp = multivariate_histories(df, rep)
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        f_uni = {k: [ex.submit(neural_seed, dict(name=k, seed=s, x_tr=x_tr, y_tr=y_tr, w_tr=w_tr, x_rp=x_rp))
                     for s in SEEDS_10] for k in NEURAL}
        f_mv = [ex.submit(_train_itf_seed, dict(
            seed=s, xv_tr=mv_tr[ok_tr], y_tr=y_tr[ok_tr], w_tr=_country_balanced_weights(c_tr[ok_tr]),
            xv_rp=mv_rp[ok_rp], y_rp=y_rp[ok_rp], c_rp=c_rp[ok_rp])) for s in SEEDS_10]
        f_long = [ex.submit(neural_seed, dict(name="mlp", seed=s, x_tr=x_tr, y_tr=y_tr, w_tr=w_tr, x_rp=x_rp, max_epochs=300))
                  for s in SEEDS_10]
        own = [c for c in np.unique(c_rp) if (c_tr == c).sum() >= MIN_LOCAL_WINDOWS]
        f_own = {c: [ex.submit(neural_seed, dict(name="mlp", seed=s, x_tr=x_tr[c_tr == c], y_tr=y_tr[c_tr == c],
                                                 w_tr=w_tr[c_tr == c], x_rp=x_rp[c_rp == c], max_epochs=300)) for s in SEEDS_10]
                 for c in own}
        r_long, r_own = [f.result() for f in f_long], {c: [f.result() for f in v] for c, v in f_own.items()}
        uni, mv = {k: [f.result() for f in v] for k, v in f_uni.items()}, [f.result() for f in f_mv]
    seeds: dict[str, np.ndarray] = {}
    for key in NEURAL:
        seeds[key] = np.stack([r["pred"] for r in uni[key]])
        preds[key] = seeds[key].mean(0)
    preds["mlp_300"] = np.mean([r["pred"] for r in r_long], axis=0)
    preds["mlp_local"] = np.full((len(rep), HORIZON), np.nan)
    for c in own:
        preds["mlp_local"][c_rp == c] = np.mean([r["pred"] for r in r_own[c]], axis=0)
    itf = np.full((len(SEEDS_10), len(rep), HORIZON), np.nan)
    itf[:, ok_rp] = np.stack([r["pred"] for r in mv])
    seeds["itransformer"], preds["itransformer"] = itf, itf.mean(0)

    scale = seasonal_scale(df)
    full = np.ones(len(rep), dtype=bool)
    table, tests, tests26 = {}, {}, {}
    for k, p in preds.items():
        m = np.isfinite(p).all(1)
        table[k] = metrics(y_rp[m], p[m], c_rp[m], scale)
        if k in seeds:
            table[k]["seed_path_mae"] = [metrics(y_rp[m], s[m], c_rp[m], scale)["path_mae"] for s in seeds[k]]
        if k != "ridge_pooled":
            tests[k] = paired(y_rp[m], p[m], preds["ridge_pooled"][m], c_rp[m])
    common = {k: metrics(y_rp[ok_rp], p[ok_rp], c_rp[ok_rp], scale) for k, p in preds.items()}
    checks = {k: tests.pop(k) for k in CHECKS}
    m = np.isfinite(preds["mlp_local"]).all(1)
    checks["mlp_local_versus_mlp_300"] = paired(y_rp[m], preds["mlp_local"][m], preds["mlp_300"][m], c_rp[m])
    checks["ridge_local_versus_pooled_same_economies"] = paired(y_rp[m], preds["ridge_local"][m], preds["ridge_pooled"][m], c_rp[m])
    checks["mlp_local_economies"] = {k: metrics(y_rp[m], preds[k][m], c_rp[m], scale)["path_mae"]
                                     for k in ("mlp_local", "mlp_300", "mlp", "ridge_local", "ridge_pooled", "sarima_local")}
    checks["grouped_alpha"], checks["grouped_scores"] = a_grouped, grouped_scores
    ladder = [k for k in tests if not k.startswith("ridge_")]
    adj = holm({k: tests[k]["p"][-1] for k in ladder})
    for k in ladder:
        tests[k]["p_holm_path"] = adj[k]
    adj = holm({k: tests[k]["p"][-1] for k in tests if k.startswith("ridge_")})
    for k, v in adj.items():
        tests[k]["p_holm_path"] = v

    group = {r["country"]: r["group"] for r in rep}
    n_dev = {c: int((c_tr == c).sum()) for c in np.unique(c_rp)}
    economies = [{
        "country": str(c), "group": group[c], "n_origins": int((c_rp == c).sum()), "n_development": n_dev[c],
        "scale": scale[str(c)],
        "mae_h": {k: np.abs(p - y_rp)[c_rp == c].mean(0).tolist() for k, p in preds.items()},
    } for c in np.unique(c_rp)]
    year = np.array([r["origin_q"] // 4 for r in rep])
    by_year = {int(yy): {k: metrics(y_rp[(year == yy) & np.isfinite(p).all(1)], p[(year == yy) & np.isfinite(p).all(1)],
                                    c_rp[(year == yy) & np.isfinite(p).all(1)], scale)["path_mae"] for k, p in preds.items()}
               for yy in np.unique(year)}
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in enumerate(rep):
        for h in range(HORIZON):
            rows.append({"country": r["country"], "group": r["group"], "origin": r["period"], "origin_q": r["origin_q"],
                         "lead": h + 1, "origin_rate": r["origin_rate"], "actual_change": y_rp[i, h],
                         **{k: p[i, h] for k, p in preds.items()}})
    pd.DataFrame(rows).to_csv(out / "forecasts.csv", index=False, float_format="%.6f")
    summary = {
        "context": "Descriptive 2023-2025 replay; same models, seeds and splits as the earlier real-panel runs",
        "panel_sha256": sha, "stamp": {"python": platform.python_version(), "numpy": np.__version__},
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_development": len(dev), "n_replay": len(rep), "n_replay_complete": int(ok_rp.sum()),
        "n_development_complete": int(ok_tr.sum()), "ridge_alpha": alpha, "local_alpha": local_alpha,
        "neural_seeds": list(SEEDS_10),
        "mean_epochs": {**{k: float(np.mean([r["epochs"] for r in v])) for k, v in uni.items()},
                        "itransformer": float(np.mean([r["epochs_run"] for r in mv])),
                        "mlp_300": float(np.mean([r["epochs"] for r in r_long]))},
        "seeds_at_epoch_limit": {**{k: int(sum(r["epochs"] >= 80 for r in v)) for k, v in uni.items()},
                                 "mlp_300": int(sum(r["epochs"] >= 300 for r in r_long))},
        "checks_against_ridge_pooled": checks,
        "metrics": table, "metrics_26_economies": common,
        "versus_ridge_pooled": tests, "path_mae_by_origin_year": by_year, "economies": economies,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    for k, v in table.items():
        print(f"{k:22s}", [round(q, 4) for q in v["mae_h"]], round(v["path_mae"], 4), "rmse", round(v["path_rmse"], 4),
              "mase", round(v["path_mase"], 3), "bias", round(v["bias"], 3),
              "" if k not in tests else (round(tests[k]["mean"][-1], 4), [round(q, 3) for q in tests[k]["ci95"][-1]],
                                          round(tests[k]["p_holm_path"], 4), tests[k]["economies_better"]))
    print("26:", {k: round(v["path_mae"], 4) for k, v in common.items()})
    print("year:", {y: {k: round(v, 3) for k, v in d.items()} for y, d in by_year.items()}, summary["elapsed_seconds"], "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
