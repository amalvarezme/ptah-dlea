"""Multi-seed (10 seeds), LOEO/LGO (E6), E4 secondary-layer triplets, and W4 pandemic sensitivity on `oe1-ilostat-quarterly` (CC BY 4.0).

Strict scope guards:
- Verified SHA-256 `2068f33fb771239df052eda6776a2013aa29a6095ce3b965713bde74c74f5f50`.
- ZERO `oe1-eurostat-breaks`, ZERO `PSANH`/`OE2`, ZERO sealed `shift` family.
- Exact `v10` / `r09` rules:
  - Development: `quarter <= 8091` (`2022Q4`).
  - Descriptive historical replay: `8092 <= origin <= 8103 - 4` (`2023Q1..2024Q4`, targets in `2023Q2..2025Q4`).
  - Partial 2026 (`quarter >= 8104`): excluded from complete targets.
  - Pandemic stress block (1 shared shock, descriptive): `2020Q2..2021Q4` (`8081..8087`).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score

from FG_TPL import comparators, forecasting, interventions, prototypes
from FG_TPL.margin_faithfulness import b7_margin_decision
from FG_TPL_Benchmark.e3_campaign import _fit_transformer_es, _set_single_thread
from FG_TPL_Benchmark.e3_concept import MIN_INTENSITY, WINDOW, _encode_batch, _make_edit_scales
from FG_TPL_Benchmark.e3_margin_drop import _paired_assay_episode
from FG_TPL_Benchmark.real_ilostat_poc import (
    EXPECTED_SHA256,
    HORIZON,
    Q_DEV_END,
    Q_REPLAY_END,
    Q_REPLAY_START,
    R09_SHA256,
    V10_SHA256,
    _country_balanced_weights,
    _eval_forecast_metrics,
    _extract_e5_origins,
    _extract_w8_episodes,
    _select_ridge_alpha,
    _train_torch_es,
)

Q_PANDEMIC_START = 8081  # 2020Q2
Q_PANDEMIC_END = 8087    # 2021Q4
SEEDS_10 = tuple(range(1701, 1711))

E4_LAYERS = {
    "age": ("une1524", "une25"),
    "education": ("une_bas", "une_int", "une_adv"),
    "part_emp": ("part15", "emp15"),
    "duration_comp": ("ltu12",),
}


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running = max(running, val)
        adj[idx] = running
    return [float(v) for v in adj]


def _eco_bootstrap(values: np.ndarray, countries: np.ndarray, *, n_boot: int = 4999, seed: int = 1701) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(countries)
    if len(uniq) < 2:
        return {"n_economies": int(len(uniq)), "mean": None, "p_one_sided": None}
    c_means = np.array([values[countries == c].mean() for c in uniq], dtype=np.float64)
    obs = float(c_means.mean())
    boots = np.array([c_means[rng.integers(0, len(uniq), size=len(uniq))].mean() for _ in range(n_boot)])
    # One-sided p-value testing H0: mean <= 0 vs H1: mean > 0
    p_gt0 = float((1 + np.sum(boots <= 0.0)) / (1 + n_boot))
    return {
        "n_economies": int(len(uniq)),
        "mean": round(obs, 4),
        "ci95_lo": round(float(np.quantile(boots, 0.025)), 4),
        "ci95_hi": round(float(np.quantile(boots, 0.975)), 4),
        "lower_95_one_sided": round(float(np.quantile(boots, 0.05)), 4),
        "p_one_sided_gt0": round(p_gt0, 4),
    }


def _run_e4_triplets(df: pd.DataFrame, *, width: int = 8, stride: int = 2, cal_diff: float = 0.35) -> dict[str, Any]:
    """E4 (r09 Eq. 16): within-group vs cross-group structural divergence on headline-matched triplets."""
    dev_df = df[df["quarter"] <= Q_DEV_END].copy()
    # Extract break-free W8 episodes with attached raw secondary matrices
    eps = []
    for country, grp in dev_df.groupby("country", sort=True):
        g = grp.sort_values("quarter").reset_index(drop=True)
        group_name = str(g["group"].iloc[0])
        qs = g["quarter"].to_numpy(dtype=np.int64)
        vals = g["une15"].to_numpy(dtype=np.float64)
        brks = g["brk"].to_numpy(dtype=np.int64)
        for end_i in range(2 * width - 1, len(g), stride):
            full_q = qs[end_i - 2 * width + 1 : end_i + 1]
            if len(full_q) != 2 * width or not np.all(np.diff(full_q) == 1):
                continue
            if np.any(brks[end_i - 2 * width + 1 : end_i + 1] > 0):
                continue
            adj = vals[end_i - width + 1 : end_i + 1] - vals[end_i - 2 * width + 1 : end_i - width + 1]
            c_adj = adj - adj.mean()
            norm = float(np.linalg.norm(c_adj))
            if not np.isfinite(norm) or norm <= MIN_INTENSITY:
                continue
            layer_mats = {}
            for lname, cols in E4_LAYERS.items():
                mat = g.loc[end_i - width + 1 : end_i, list(cols)].to_numpy(dtype=np.float64)
                layer_mats[lname] = mat if np.isfinite(mat).all() else None
            eps.append({
                "country": str(country),
                "group": group_name,
                "end_q": int(qs[end_i]),
                "shape": (c_adj / norm).astype(np.float64),
                "layers": layer_mats,
            })

    shapes = np.stack([e["shape"] for e in eps])
    countries = np.array([e["country"] for e in eps])
    groups = np.array([e["group"] for e in eps])
    dmat = np.linalg.norm(shapes[:, None, :] - shapes[None, :, :], axis=2)

    # Standardize each layer indicator globally on dev episodes (complete values only)
    layer_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for lname, cols in E4_LAYERS.items():
        valid_mats = [e["layers"][lname] for e in eps if e["layers"][lname] is not None]
        stacked = np.concatenate(valid_mats, axis=0)
        mu = stacked.mean(axis=0)
        sd = np.maximum(stacked.std(axis=0), 1e-6)
        layer_stats[lname] = (mu, sd)

    # Freeze headline-matched triplets BEFORE looking at any secondary layer
    triplets = []
    for i in range(len(eps)):
        intra_mask = (groups == groups[i]) & (countries != countries[i])
        inter_mask = (groups != groups[i]) & (countries != countries[i])
        if not intra_mask.any() or not inter_mask.any():
            continue
        j_intra = int(np.flatnonzero(intra_mask)[np.argmin(dmat[i, intra_mask])])
        d_intra = float(dmat[i, j_intra])
        # Choose inter donor closest in headline shape distance to d_intra
        inter_idx = np.flatnonzero(inter_mask)
        inter_d = dmat[i, inter_idx]
        best_inter_pos = int(np.argmin(np.abs(inter_d - d_intra)))
        j_inter = int(inter_idx[best_inter_pos])
        d_inter = float(dmat[i, j_inter])
        if abs(d_inter - d_intra) <= cal_diff:
            triplets.append((i, j_intra, j_inter, d_intra, d_inter))

    layer_out: dict[str, Any] = {}
    primary_names = ("age", "education", "part_emp")
    primary_pvals = []
    for lname in E4_LAYERS:
        mu, sd = layer_stats[lname]
        diffs, t_countries, t_groups = [], [], []
        for i, ji, je, _, _ in triplets:
            mi, mji, mje = eps[i]["layers"][lname], eps[ji]["layers"][lname], eps[je]["layers"][lname]
            if mi is None or mji is None or mje is None:
                continue
            d_intra_l = float(np.sqrt(np.mean((((mi - mu) / sd) - ((mji - mu) / sd)) ** 2)))
            d_inter_l = float(np.sqrt(np.mean((((mi - mu) / sd) - ((mje - mu) / sd)) ** 2)))
            diffs.append(d_inter_l - d_intra_l)
            t_countries.append(eps[i]["country"])
            t_groups.append(eps[i]["group"])
        arr_d = np.array(diffs, dtype=np.float64)
        arr_c = np.array(t_countries)
        boot = _eco_bootstrap(arr_d, arr_c, n_boot=4999, seed=1701) if len(arr_d) else {"n_economies": 0, "mean": None}
        by_grp = {
            g: round(float(arr_d[np.array(t_groups) == g].mean()), 4)
            for g in sorted(set(t_groups))
        }
        layer_out[lname] = {
            "primary": lname in primary_names,
            "n_triplets": int(len(arr_d)),
            "group_means": by_grp,
            **boot,
        }
        if lname in primary_names:
            primary_pvals.append(boot["p_one_sided_gt0"] if boot.get("p_one_sided_gt0") is not None else 1.0)

    holm = _holm_adjust(primary_pvals)
    for lname, hp in zip(primary_names, holm):
        layer_out[lname]["p_holm_primary3"] = round(hp, 4)

    return {
        "n_dev_episodes": len(eps),
        "n_headline_matched_triplets": len(triplets),
        "caliper_shape_diff": cal_diff,
        "mean_d_intra": round(float(np.mean([t[3] for t in triplets])), 4) if triplets else None,
        "mean_d_inter": round(float(np.mean([t[4] for t in triplets])), 4) if triplets else None,
        "layers": layer_out,
    }


def _e6_lgo_loeo(df: pd.DataFrame, *, seed: int = 1701, k_fixed: int = 3) -> dict[str, Any]:
    """E6 Leave-One-Group-Out (4 folds) and Leave-One-Economy-Out (28 folds) on development <= 2022Q4."""
    dev_eps = [e for e in _extract_w8_episodes(df, stride=2) if e["end"] <= Q_DEV_END]
    dev_o, _ = _extract_e5_origins(df)
    all_groups = sorted({e["group"] for e in dev_eps})
    all_economies = sorted({e["country"] for e in dev_eps})

    # --- LGO (4 folds): identity + MaskedTransformer E2/H1b + F0 Ridge E5 ---
    lgo_folds: dict[str, Any] = {}
    for gname in all_groups:
        tr_e = [e for e in dev_eps if e["group"] != gname]
        ev_e = [e for e in dev_eps if e["group"] == gname]
        tr_s = np.stack([e["shape"] for e in tr_e])
        ev_s = np.stack([e["shape"] for e in ev_e])
        tr_c = np.array([e["country"] for e in tr_e])

        # Fast dev-only donor bank for H1b check
        donors = [
            interventions.HistoricalWindow(
                values=tuple(float(v) for v in e["raw"]),
                start_quarter=e["start"],
                available_at=e["end"],
                break_free=True,
            )
            for e in tr_e
        ]
        scales = _make_edit_scales(tr_e, caliper=0.50)
        budget = interventions.EditBudget(valid=32, attempts=256)

        rep_fold = {}
        for rk in ("identity", "transformer"):
            enc = None if rk == "identity" else _fit_transformer_es(tr_s, seed=seed, max_epochs=60, patience=8)[0]
            tr_f = _encode_batch(enc, tr_s, kind=rk)
            ev_f = _encode_batch(enc, ev_s, kind=rk)
            med = prototypes.fit_observed(tr_f, tr_c, k_fixed, seed=seed, starts=10)
            ev_lab, ev_mar = prototypes.assign(ev_f, med)
            dk = float(np.mean(np.sum((ev_s - tr_s[med.indices][ev_lab]) ** 2, axis=1)))
            sil = float(silhouette_score(ev_s, ev_lab)) if len(np.unique(ev_lab)) >= 2 else None

            # H1b pre-gate check on up to 60 held-out episodes per group
            sub_idx = np.linspace(0, len(ev_e) - 1, min(len(ev_e), 60), dtype=int)
            ff_list, fm_list, df_xai, dm_xai = [], [], [], []
            for j in sub_idx:
                res = _paired_assay_episode(
                    ev_e[j], encoder_model=enc, kind=rk, med_vectors=med.vectors,
                    incumbent=int(ev_lab[j]), orig_margin=float(ev_mar[j]),
                    donors=donors, scales=scales, budget=budget, edit_seed=3711 + seed,
                )
                if res["fid_flip"] is not None:
                    ff_list.append(float(res["fid_flip"]))
                if res["fid_mdrop"] is not None:
                    fm_list.append(float(res["fid_mdrop"]))
                if res["aud_flip"] is not None and res["aud_plc_flip"] is not None:
                    df_xai.append(float(res["aud_flip"] - res["aud_plc_flip"]))
                if res["aud_mdrop"] is not None and res["aud_plc_mdrop"] is not None:
                    dm_xai.append(float(res["aud_mdrop"] - res["aud_plc_mdrop"]))
            rep_fold[rk] = {
                "distortion": round(dk, 4),
                "silhouette": None if sil is None else round(sil, 4),
                "frac_flip_zero": round(float(np.mean(np.array(ff_list) == 0.0)), 4) if ff_list else None,
                "frac_mdrop_pos": round(float(np.mean(np.array(fm_list) > 0.0)), 4) if fm_list else None,
                "h1b_delta_f_xai_flip": round(float(np.mean(df_xai)), 4) if df_xai else None,
                "h1b_delta_f_xai_mdrop": round(float(np.mean(dm_xai)), 4) if dm_xai else None,
                "n_aud": len(dm_xai),
            }

        # F0 Ridge LGO forecast MAE
        tr_o = [o for o in dev_o if o["group"] != gname]
        ev_o = [o for o in dev_o if o["group"] == gname]
        xtr = np.stack([o["feat"] for o in tr_o])
        ytr = np.stack([o["target"] for o in tr_o])
        wtr = _country_balanced_weights(np.array([o["country"] for o in tr_o]))
        xev = np.stack([o["feat"] for o in ev_o])
        yev = np.stack([o["target"] for o in ev_o])
        cev = np.array([o["country"] for o in ev_o])
        fit_f0 = forecasting.fit_f0_direct_ridge(xtr, ytr, wtr, alpha_rid=0.01)
        pred_f0 = forecasting.predict_ridge(fit_f0, xev)
        sn_pred = comparators.predict_seasonal_naive_changes(np.stack([o["hist"] for o in ev_o]), horizon=HORIZON)

        lgo_folds[gname] = {
            "n_train_eps": len(tr_e),
            "n_eval_eps": len(ev_e),
            "n_eval_origins": len(ev_o),
            "representations": rep_fold,
            "f0_ridge_path_mae_cb": _eval_forecast_metrics(yev, pred_f0, cev)["path_mae_cb"],
            "seasonal_naive_path_mae_cb": _eval_forecast_metrics(yev, sn_pred, cev)["path_mae_cb"],
        }

    # --- LOEO (28 folds): identity E2 + F0 Ridge E5 ---
    loeo_rows = []
    for eco in all_economies:
        tr_e = [e for e in dev_eps if e["country"] != eco]
        ev_e = [e for e in dev_eps if e["country"] == eco]
        if not ev_e:
            continue
        tr_s = np.stack([e["shape"] for e in tr_e])
        ev_s = np.stack([e["shape"] for e in ev_e])
        tr_c = np.array([e["country"] for e in tr_e])
        med = prototypes.fit_observed(tr_s, tr_c, k_fixed, seed=seed, starts=6)
        ev_lab, _ = prototypes.assign(ev_s, med)
        dk = float(np.mean(np.sum((ev_s - tr_s[med.indices][ev_lab]) ** 2, axis=1)))
        d2_all = np.sum((tr_s[:, None, :] - tr_s[None, :, :]) ** 2, axis=2)
        m1 = int(np.argmin(d2_all.mean(axis=1)))
        d1 = float(np.mean(np.sum((ev_s - tr_s[m1][None, :]) ** 2, axis=1)))
        gk = float(1.0 - dk / d1) if d1 > 1e-12 else None

        tr_o = [o for o in dev_o if o["country"] != eco]
        ev_o = [o for o in dev_o if o["country"] == eco]
        f0_mae, sn_mae = None, None
        if ev_o:
            xtr = np.stack([o["feat"] for o in tr_o])
            ytr = np.stack([o["target"] for o in tr_o])
            wtr = _country_balanced_weights(np.array([o["country"] for o in tr_o]))
            fit_f0 = forecasting.fit_f0_direct_ridge(xtr, ytr, wtr, alpha_rid=0.01)
            p_f0 = forecasting.predict_ridge(fit_f0, np.stack([o["feat"] for o in ev_o]))
            p_sn = comparators.predict_seasonal_naive_changes(np.stack([o["hist"] for o in ev_o]), horizon=HORIZON)
            ye = np.stack([o["target"] for o in ev_o])
            f0_mae = float(np.abs(ye - p_f0).mean())
            sn_mae = float(np.abs(ye - p_sn).mean())
        loeo_rows.append({
            "economy": eco,
            "group": ev_e[0]["group"],
            "n_eval_eps": len(ev_e),
            "n_eval_origins": len(ev_o),
            "distortion_identity": round(dk, 4),
            "G_K_identity": None if gk is None else round(gk, 4),
            "f0_path_mae": None if f0_mae is None else round(f0_mae, 4),
            "sn_path_mae": None if sn_mae is None else round(sn_mae, 4),
        })

    f0_vals = [r["f0_path_mae"] for r in loeo_rows if r["f0_path_mae"] is not None]
    sn_vals = [r["sn_path_mae"] for r in loeo_rows if r["sn_path_mae"] is not None]
    dk_vals = [r["distortion_identity"] for r in loeo_rows]
    gk_vals = [r["G_K_identity"] for r in loeo_rows if r["G_K_identity"] is not None]
    f0_beats_sn = sum(1 for r in loeo_rows if r["f0_path_mae"] is not None and r["f0_path_mae"] < r["sn_path_mae"])

    return {
        "lgo_4_folds": lgo_folds,
        "loeo_28_folds": {
            "n_economies": len(loeo_rows),
            "mean_distortion_identity": round(float(np.mean(dk_vals)), 4),
            "sd_distortion_identity": round(float(np.std(dk_vals, ddof=1)), 4),
            "mean_G_K_identity": round(float(np.mean(gk_vals)), 4),
            "mean_f0_path_mae": round(float(np.mean(f0_vals)), 4),
            "sd_f0_path_mae": round(float(np.std(f0_vals, ddof=1)), 4),
            "mean_sn_path_mae": round(float(np.mean(sn_vals)), 4),
            "f0_better_than_sn_count": int(f0_beats_sn),
            "folds": loeo_rows,
        },
    }


def _w4_pandemic_sensitivity(df: pd.DataFrame, *, seed: int = 1701, k_fixed: int = 3) -> dict[str, Any]:
    """W=4 pandemic stress test (2020Q2-2021Q4, 1 shared shock) vs non-pandemic replay (2023Q1-2025Q4)."""
    w4_eps = []
    for country, grp in df.groupby("country", sort=True):
        g = grp.sort_values("quarter").reset_index(drop=True)
        qs = g["quarter"].to_numpy(dtype=np.int64)
        vals = g["une15"].to_numpy(dtype=np.float64)
        brks = g["brk"].to_numpy(dtype=np.int64)
        for end_i in range(7, len(g)):
            span = qs[end_i - 7 : end_i + 1]
            if len(span) != 8 or not np.all(np.diff(span) == 1) or np.any(brks[end_i - 7 : end_i + 1] > 0):
                continue
            adj = vals[end_i - 3 : end_i + 1] - vals[end_i - 7 : end_i - 3]
            c_adj = adj - adj.mean()
            norm = float(np.linalg.norm(c_adj))
            if not np.isfinite(norm) or norm <= MIN_INTENSITY:
                continue
            start_q, end_q = int(qs[end_i - 3]), int(qs[end_i])
            intersects_pand = not (end_q < Q_PANDEMIC_START or start_q > Q_PANDEMIC_END)
            inside_pand = (start_q >= Q_PANDEMIC_START and end_q <= Q_PANDEMIC_END)
            w4_eps.append({
                "country": str(country),
                "start": start_q,
                "end": end_q,
                "shape": (c_adj / norm).astype(np.float64),
                "raw": adj.astype(np.float64),
                "intersects_pand": intersects_pand,
                "inside_pand": inside_pand,
            })

    # Train strictly excludes ANY window intersecting 2020Q2-2021Q4
    tr_w4 = [e for e in w4_eps if e["end"] < Q_PANDEMIC_START and not e["intersects_pand"]]
    pand_w4 = [e for e in w4_eps if e["inside_pand"]]
    post_w4 = [e for e in w4_eps if Q_REPLAY_START <= e["end"] <= Q_REPLAY_END]

    tr_s = np.stack([e["shape"] for e in tr_w4])
    tr_c = np.array([e["country"] for e in tr_w4])
    med = prototypes.fit_observed(tr_s, tr_c, k_fixed, seed=seed, starts=10)

    def _eval_w4(eps):
        ev_s = np.stack([e["shape"] for e in eps])
        lab, mar = prototypes.assign(ev_s, med)
        dk = float(np.mean(np.sum((ev_s - tr_s[med.indices][lab]) ** 2, axis=1)))
        sil = float(silhouette_score(ev_s, lab)) if len(np.unique(lab)) >= 2 else None
        return {
            "n_episodes": len(eps),
            "n_economies": len({e["country"] for e in eps}),
            "distortion": round(dk, 4),
            "silhouette": None if sil is None else round(sil, 4),
            "mean_margin": round(float(np.mean(mar)), 4),
        }

    # No-pandemic E5 Track U sensitivity: drop dev origins whose input or target intersects 2020Q2-2021Q4
    dev_o, rep_o = _extract_e5_origins(df)
    dev_nopand = [
        o for o in dev_o
        if (o["target_end_q"] < Q_PANDEMIC_START) or (o["origin_q"] - 7 > Q_PANDEMIC_END)
    ]
    xtr_all = np.stack([o["feat"] for o in dev_o])
    ytr_all = np.stack([o["target"] for o in dev_o])
    wtr_all = _country_balanced_weights(np.array([o["country"] for o in dev_o]))
    xtr_np = np.stack([o["feat"] for o in dev_nopand])
    ytr_np = np.stack([o["target"] for o in dev_nopand])
    wtr_np = _country_balanced_weights(np.array([o["country"] for o in dev_nopand]))
    xrp = np.stack([o["feat"] for o in rep_o])
    yrp = np.stack([o["target"] for o in rep_o])
    crp = np.array([o["country"] for o in rep_o])

    f0_all = forecasting.predict_ridge(forecasting.fit_f0_direct_ridge(xtr_all, ytr_all, wtr_all, alpha_rid=0.001), xrp)
    f0_np = forecasting.predict_ridge(forecasting.fit_f0_direct_ridge(xtr_np, ytr_np, wtr_np, alpha_rid=0.001), xrp)

    return {
        "note": "Pandemic 2020Q2-2021Q4 is ONE shared shock (descriptive stress test, never 28 independent shocks).",
        "w4_train_n": len(tr_w4),
        "w4_pandemic_stress": _eval_w4(pand_w4),
        "w4_post_replay_2023_2025": _eval_w4(post_w4),
        "e5_f0_with_pandemic_train": {
            "n_train": len(dev_o),
            **_eval_forecast_metrics(yrp, f0_all, crp),
        },
        "e5_f0_excl_pandemic_train": {
            "n_train": len(dev_nopand),
            **_eval_forecast_metrics(yrp, f0_np, crp),
        },
    }


def _one_neural_seed(task: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread()
    seed = int(task["seed"])
    x_tr, y_tr, w_tr = task["x_tr"], task["y_tr"], task["w_tr"]
    x_rp, y_rp, c_rp = task["x_rp"], task["y_rp"], task["c_rp"]
    out: dict[str, Any] = {"seed": seed}
    for name, ctor in (
        ("Shallow-MLP", lambda: comparators.ShallowMLP(x_tr.shape[1], hidden=32, out_dim=HORIZON, dropout=0.1)),
        ("Compact-N-HiTS", lambda: comparators.CompactNHiTS(x_tr.shape[1], out_dim=HORIZON, hidden=32, pools=(4, 2, 1))),
        ("Compact-TFT", lambda: comparators.CompactTFT(x_tr.shape[1], d_model=16, out_dim=HORIZON, n_heads=2, dropout=0.1)),
    ):
        m, ep_run, ns = _train_torch_es(ctor(), x_tr, y_tr, w_tr, seed=seed, max_epochs=80, patience=8)
        with torch.no_grad():
            pred = m(torch.tensor((x_rp - ns["mean"]) / ns["std"], dtype=torch.float32)).cpu().numpy().astype(np.float64)
        out[name] = {**_eval_forecast_metrics(y_rp, pred, c_rp), "epochs_run": int(ep_run), "pred": pred}
    return out


def _run_10seed_e5(df: pd.DataFrame, *, workers: int = 10) -> dict[str, Any]:
    dev_o, rep_o = _extract_e5_origins(df)
    x_tr = np.stack([o["feat"] for o in dev_o])
    y_tr = np.stack([o["target"] for o in dev_o])
    w_tr = _country_balanced_weights(np.array([o["country"] for o in dev_o]))
    x_rp = np.stack([o["feat"] for o in rep_o])
    y_rp = np.stack([o["target"] for o in rep_o])
    c_rp = np.array([o["country"] for o in rep_o])

    tasks = [{"seed": s, "x_tr": x_tr, "y_tr": y_tr, "w_tr": w_tr, "x_rp": x_rp, "y_rp": y_rp, "c_rp": c_rp} for s in SEEDS_10]
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_one_neural_seed, tasks))

    neural_summary: dict[str, Any] = {}
    for name in ("Shallow-MLP", "Compact-N-HiTS", "Compact-TFT"):
        pms = [r[name]["path_mae_cb"] for r in rows]
        h1s = [r[name]["mae_h1_cb"] for r in rows]
        h4s = [r[name]["mae_h4_cb"] for r in rows]
        chs = [r[name]["change_mae_cb"] for r in rows]
        eps = [r[name]["epochs_run"] for r in rows]
        # Ensemble mean across 10 seeds
        ens_pred = np.mean([r[name]["pred"] for r in rows], axis=0)
        neural_summary[name] = {
            "n_seeds": len(rows),
            "path_mae_cb_mean": round(float(np.mean(pms)), 4),
            "path_mae_cb_sd": round(float(np.std(pms, ddof=1)), 4),
            "mae_h1_cb_mean": round(float(np.mean(h1s)), 4),
            "mae_h1_cb_sd": round(float(np.std(h1s, ddof=1)), 4),
            "mae_h4_cb_mean": round(float(np.mean(h4s)), 4),
            "mae_h4_cb_sd": round(float(np.std(h4s, ddof=1)), 4),
            "change_mae_cb_mean": round(float(np.mean(chs)), 4),
            "mean_epochs": round(float(np.mean(eps)), 1),
            "seed_ensemble_metrics": _eval_forecast_metrics(y_rp, ens_pred, c_rp),
        }

    # Deterministic anchors + paired bootstrap vs F0
    alpha_f0, gamma_cp = _select_ridge_alpha(x_tr, y_tr, w_tr)
    f0_pred = forecasting.predict_ridge(forecasting.fit_f0_direct_ridge(x_tr, y_tr, w_tr, alpha_rid=alpha_f0), x_rp)
    sn_pred = comparators.predict_seasonal_naive_changes(np.stack([o["hist"] for o in rep_o]), horizon=HORIZON)
    sar_pred = comparators.predict_local_sarima_changes([o["prefix"] for o in rep_o], horizon=HORIZON)

    return {
        "seeds": list(SEEDS_10),
        "n_dev_origins": len(dev_o),
        "n_replay_origins": len(rep_o),
        "n_replay_economies": int(len(np.unique(c_rp))),
        "deterministic": {
            "Seasonal-Naive": _eval_forecast_metrics(y_rp, sn_pred, c_rp),
            "Local-SARIMA(1,0,0)(1,0,0,4)": _eval_forecast_metrics(y_rp, sar_pred, c_rp),
            "F0-Direct-Ridge": _eval_forecast_metrics(y_rp, f0_pred, c_rp),
        },
        "neural_10_seeds": neural_summary,
        "paired_f0_minus_sn_path_mae": _eco_bootstrap(
            np.abs(y_rp - sn_pred).mean(axis=1) - np.abs(y_rp - f0_pred).mean(axis=1), c_rp, n_boot=4999
        ),
        "paired_f0_minus_sarima_path_mae": _eco_bootstrap(
            np.abs(y_rp - sar_pred).mean(axis=1) - np.abs(y_rp - f0_pred).mean(axis=1), c_rp, n_boot=4999
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Real ILOSTAT E4 + E6 (LOEO/LGO/W4 pandemic) + 10-seed E5.")
    parser.add_argument("--panel", type=Path, default=Path("../../.papersmith/cache/oe1-r05/ilostat/panel.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args(argv)

    _set_single_thread()
    t0 = time.perf_counter()
    p = args.panel.resolve()
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise ValueError(f"SHA mismatch: {sha} != {EXPECTED_SHA256}")
    df = pd.read_csv(p)

    out = {
        "protocol_context": "FG-TPL r09/v10 real ILOSTAT E4 + E6 (LOEO/LGO/W4 pandemic) + 10-seed E5 (CC BY 4.0 only; no Eurostat, no PSANH, no shift)",
        "proposal_sha256": R09_SHA256,
        "protocol_sha256": V10_SHA256,
        "panel_sha256": sha,
        "stamp": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
        "e4_structural_triplets": _run_e4_triplets(df),
        "e6_transfer_lgo_loeo": _e6_lgo_loeo(df),
        "e6_w4_pandemic_sensitivity": _w4_pandemic_sensitivity(df),
        "e5_10seed_replay": _run_10seed_e5(df, workers=args.workers),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    od = args.output_dir.resolve()
    od.mkdir(parents=True, exist_ok=True)
    (od / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
