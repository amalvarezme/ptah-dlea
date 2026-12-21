"""Phase 5.7 synthetic smoke verification of all v09 declared comparators (E2 & E5).

Strictly synthetic development verification:
- No real ILOSTAT or Eurostat data, no sealed `shift` family, zero PSANH/OE2 dependencies.
- Verifies interfaces, shapes, determinism, parameter counts, and wall time for:
  - E2: k-Shape, training-only UMAP+K-means, local PCA biplot.
  - E5 Track U (W=8 -> H=4 + sin/cos): Seasonal naive, local SARIMA, F0 direct ridge,
    Eq. (38) coupled ridge, Elastic Net, GP, Shallow MLP, N-HiTS, TFT.
  - E5 Track X (multivariate 3 indicators, W=8 -> H=4): iTransformer.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from FG_TPL import comparators, simulation
from FG_TPL_Benchmark.e3_concept import _extract_episodes

V09_SHA256 = "1629f26ea06fc3747ab13759f34e2becd6e5add738a413d2f77fc69f3f6f302a"


def _synthetic_forecast_panel(
    *,
    seed: int = 1701,
    countries: int = 8,
    quarters: int = 64,
    window: int = 8,
    horizon: int = 4,
) -> dict[str, Any]:
    """Generate a synthetic quarterly macro-labor panel with headline + 2 auxiliary covariates."""
    rng = np.random.default_rng(seed)
    t = np.arange(quarters)
    season = 0.6 * np.sin(2.0 * np.pi * t / 4.0) + 0.25 * np.cos(2.0 * np.pi * t / 4.0)
    common = np.zeros(quarters)
    for k in range(1, quarters):
        common[k] = 0.6 * common[k - 1] + 0.35 * rng.normal()

    u = np.empty((countries, quarters), dtype=np.float64)
    x1 = np.empty((countries, quarters), dtype=np.float64)  # e.g., youth proxy
    x2 = np.empty((countries, quarters), dtype=np.float64)  # e.g., participation proxy
    for c in range(countries):
        level = rng.uniform(4.5, 11.5)
        rho = rng.uniform(0.45, 0.78)
        beta = rng.uniform(0.4, 1.0)
        e = np.zeros(quarters)
        for k in range(1, quarters):
            e[k] = rho * e[k - 1] + 0.25 * rng.normal()
        u[c] = level + season + beta * common + e
        x1[c] = 1.6 * u[c] + rng.normal(scale=0.35, size=quarters)
        x2[c] = 62.0 - 0.5 * u[c] + rng.normal(scale=0.45, size=quarters)

    # Chronological split: train origins end strictly before test origins start
    cutoff = 46
    x_tr, y_tr, hist_tr = [], [], []
    x_ev, y_ev, hist_ev, pref_ev = [], [], [], []
    xv_tr, xv_ev = [], []

    for c in range(countries):
        for orig in range(window - 1, quarters - horizon):
            win_u = u[c, orig - window + 1 : orig + 1]
            q_angle = 2.0 * np.pi * (orig % 4) / 4.0
            feat = np.concatenate([win_u, [np.sin(q_angle), np.cos(q_angle)]])
            target = u[c, orig + 1 : orig + 1 + horizon] - u[c, orig]
            mv = np.stack(
                [
                    u[c, orig - window + 1 : orig + 1],
                    x1[c, orig - window + 1 : orig + 1],
                    x2[c, orig - window + 1 : orig + 1],
                ],
                axis=0,
            )
            if orig + horizon < cutoff:
                x_tr.append(feat)
                y_tr.append(target)
                hist_tr.append(win_u)
                xv_tr.append(mv)
            elif orig >= cutoff:
                x_ev.append(feat)
                y_ev.append(target)
                hist_ev.append(win_u)
                pref_ev.append(u[c, : orig + 1])
                xv_ev.append(mv)

    return {
        "x_tr": np.asarray(x_tr, dtype=np.float64),
        "y_tr": np.asarray(y_tr, dtype=np.float64),
        "x_ev": np.asarray(x_ev, dtype=np.float64),
        "y_ev": np.asarray(y_ev, dtype=np.float64),
        "hist_ev": np.asarray(hist_ev, dtype=np.float64),
        "pref_ev": pref_ev,
        "xv_tr": np.asarray(xv_tr, dtype=np.float64),
        "xv_ev": np.asarray(xv_ev, dtype=np.float64),
        "cutoff": cutoff,
    }


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    err = np.abs(y_true - y_pred)
    return {
        "mae_by_lead": [round(float(v), 4) for v in err.mean(axis=0)],
        "path_mae": round(float(err.mean()), 4),
        "finite": bool(np.isfinite(y_pred).all()),
        "shape": list(y_pred.shape),
    }


def run_phase57(
    *,
    output_dir: Path,
    seed: int = 1701,
    epochs: int = 20,
    execute: bool = False,
) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    meta = {
        "mode": "execute" if execute else "plan",
        "protocol_context": "FG-TPL v09 Phase 5.7 synthetic comparator smoke verification (no real data, no shift, no PSANH)",
        "protocol_sha256": V09_SHA256,
        "seed": seed,
        "epochs_smoke": epochs,
    }
    if not execute:
        return meta

    t_all = time.perf_counter()
    # --- E2 Representation Comparators ---
    tr_eps, ev_eps = [], []
    for rep in range(8):
        p = simulation.simulate_panel("discrete", seed=2711, countries=8, quarters=40, replicate=rep, role="development")
        eps = _extract_episodes(p, replicate=rep)
        (tr_eps if rep < 5 else ev_eps).extend(eps)
    tr_s = np.stack([e["shape"] for e in tr_eps])
    ev_s = np.stack([e["shape"] for e in ev_eps])

    e2_out: dict[str, Any] = {}
    t0 = time.perf_counter()
    ks = comparators.fit_kshape_comparator(tr_s, ev_s, k=4, seed=seed)
    e2_out["k-Shape"] = {
        "status": "ok",
        "distortion_eval": round(ks.distortion_eval, 4),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        **ks.extra,
    }

    t0 = time.perf_counter()
    um = comparators.fit_umap_kmeans_comparator(tr_s, ev_s, k=4, seed=seed)
    e2_out["UMAP+KMeans"] = {
        "status": "ok",
        "distortion_eval": round(um.distortion_eval, 4),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        **um.extra,
    }

    t0 = time.perf_counter()
    bp = comparators.fit_local_biplot_comparator(tr_s, ev_s, n_components=2)
    e2_out["Local-Biplot(PCA)"] = {
        "status": "ok",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        **bp,
    }

    # --- E5 Forecasting Ladder Comparators (Track U + Track X) ---
    data = _synthetic_forecast_panel(seed=seed)
    x_tr, y_tr, x_ev, y_ev = data["x_tr"], data["y_tr"], data["x_ev"], data["y_ev"]
    e5_out: dict[str, Any] = {}

    def _rec(name: str, track: str, fn):
        ts = time.perf_counter()
        out = fn()
        if isinstance(out, tuple):
            pred, n_params = out
        else:
            pred, n_params = out, 0
        e5_out[name] = {
            "status": "ok",
            "track": track,
            "n_params": int(n_params),
            "elapsed_s": round(time.perf_counter() - ts, 3),
            **_metrics(y_ev, pred),
        }

    _rec("Seasonal-Naive", "U", lambda: comparators.predict_seasonal_naive_changes(data["hist_ev"], horizon=4))
    _rec("Local-SARIMA(1,0,0)(1,0,0,4)", "U", lambda: comparators.predict_local_sarima_changes(data["pref_ev"], horizon=4))

    ts = time.perf_counter()
    p_f0, p_cp, np_r = comparators.fit_predict_ridge_pair(x_tr, y_tr, x_ev, alpha_rid=0.01, gamma_lead=0.1)
    el_r = round(time.perf_counter() - ts, 3)
    e5_out["F0-Direct-Ridge"] = {"status": "ok", "track": "U", "n_params": np_r, "elapsed_s": el_r, **_metrics(y_ev, p_f0)}
    e5_out["Coupled-Ridge(Eq.38)"] = {"status": "ok", "track": "U", "n_params": np_r, "elapsed_s": el_r, **_metrics(y_ev, p_cp)}

    _rec("ElasticNet", "U", lambda: comparators.fit_predict_elastic_net(x_tr, y_tr, x_ev, l1_ratio=0.5, alpha=0.01, seed=seed))
    _rec("GP-RBF-Aniso", "U", lambda: comparators.fit_predict_gp(x_tr, y_tr, x_ev, seed=seed))
    _rec(
        "Shallow-MLP",
        "U",
        lambda: comparators.fit_predict_torch_model(
            comparators.ShallowMLP(x_tr.shape[1], hidden=32, out_dim=4, dropout=0.1),
            x_tr, y_tr, x_ev, epochs=epochs, seed=seed,
        ),
    )
    _rec(
        "Compact-N-HiTS",
        "U",
        lambda: comparators.fit_predict_torch_model(
            comparators.CompactNHiTS(x_tr.shape[1], out_dim=4, hidden=32, pools=(4, 2, 1)),
            x_tr, y_tr, x_ev, epochs=epochs, seed=seed,
        ),
    )
    _rec(
        "Compact-TFT",
        "U",
        lambda: comparators.fit_predict_torch_model(
            comparators.CompactTFT(x_tr.shape[1], d_model=16, out_dim=4, n_heads=2, dropout=0.1),
            x_tr, y_tr, x_ev, epochs=epochs, seed=seed,
        ),
    )
    _rec(
        "Compact-iTransformer",
        "X",
        lambda: comparators.fit_predict_torch_model(
            comparators.CompactITransformer(n_vars=data["xv_tr"].shape[1], window=data["xv_tr"].shape[2], out_dim=4, d_model=32, n_heads=2, n_layers=2),
            data["xv_tr"], y_tr, data["xv_ev"], epochs=epochs, seed=seed,
        ),
    )

    result = {
        **meta,
        "stamp": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
        "counts": {
            "e2_train_episodes": len(tr_s),
            "e2_eval_episodes": len(ev_s),
            "e5_train_origins": len(x_tr),
            "e5_eval_origins": len(x_ev),
        },
        "e2_comparators": e2_out,
        "e5_comparators": e5_out,
        "elapsed_seconds": round(time.perf_counter() - t_all, 3),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 5.7 synthetic comparator smoke verification.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args(argv)
    print(json.dumps(run_phase57(output_dir=args.output_dir.resolve(), epochs=args.epochs, execute=args.execute), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
