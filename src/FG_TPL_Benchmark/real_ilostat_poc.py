"""First real-panel FG-TPL proof-of-concept strictly on `oe1-ilostat-quarterly` (CC BY 4.0).

Strict scope & leakage guards:
- Reads ONLY `.papersmith/cache/oe1-r05/ilostat/panel.csv` and verifies exact SHA-256
  `2068f33fb771239df052eda6776a2013aa29a6095ce3b965713bde74c74f5f50` before loading.
- ZERO use of `oe1-eurostat-breaks` (local-only exception), ZERO `PSANH`/`OE2` inputs,
  ZERO access to sealed `shift` synthetic panels.
- Exact `v10` calendar partition:
  - Development: `period <= 2022Q4` (`quarter <= 8091`) — fitting, K selection, thresholds, donors.
  - Historical replay (descriptive only): `2023Q1 <= origin <= 2024Q4` with `origin + 4 <= 2025Q4` (`8103`).
  - Partial 2026 (`quarter >= 8104`): counted in E0 only, excluded from complete 4-lead targets.
- Runs:
  - E0: calendar, strata, missingness, break flags, and duplicate-key audit.
  - E2: W=8 shape comparators (`identity`, `MaskedTransformer`, `k-Shape`, `UMAP+KMeans`,
    `Local-Biplot(PCA)`) under development leave-one-group-out & train/replay evaluation.
  - E3: real-panel `H1b` pre-gate audit comparing binary flip `F_i` vs continuous `Delta M_i`,
    `B_i^cond` vs full-refit `B_i` (`R=30`), zero-flip certainty paradox diagnostics on REAL data,
    and native acceptance of `B7_flip+B5`, `B7_margin+B5_M`, and `null_placebo_a0.10+B5_M`.
  - E5: Track U forecasting ladder (`Seasonal-Naive`, `Local-SARIMA`, `F0-Direct-Ridge`,
    `Coupled-Ridge Eq.38`, `ElasticNet`, `GP-RBF-Aniso`, `Shallow-MLP`, `Compact-N-HiTS`,
    `Compact-TFT`) + donor-adjusted `F5_margin` (`B7_margin+B5_M`) & `Eq. 39` source contributions
    on identical common replay origins.
"""

from __future__ import annotations

import argparse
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
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import KFold

from FG_TPL import comparators, forecasting, interventions, prototypes
from FG_TPL.margin_faithfulness import b7_margin_decision, null_quantile_threshold
from FG_TPL_Benchmark.e3_campaign import _fit_transformer_es, _full_refit_b, _set_single_thread
from FG_TPL_Benchmark.e3_concept import BLOCK_LENGTH, MIN_INTENSITY, WINDOW, _conditional_stability, _encode_batch, _inner_select_k, _make_edit_scales
from FG_TPL_Benchmark.e3_margin_drop import _paired_assay_episode

EXPECTED_SHA256 = "2068f33fb771239df052eda6776a2013aa29a6095ce3b965713bde74c74f5f50"
R09_SHA256 = "d7e7774ad273e3dfe143bdd7fa7ea49e6b6ca310c36bec872c7617d7e1796813"
V10_SHA256 = "30ac48a23593cfc1e2a2f5424ed50bc235c3c51c31a1a960292ece577d09fb28"
Q_DEV_END = 8091     # 2022Q4
Q_REPLAY_START = 8092  # 2023Q1
Q_REPLAY_END = 8103    # 2025Q4
Q_2026_START = 8104    # 2026Q1
HORIZON = 4


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return None
    return float(spearmanr(a[m], b[m]).statistic)


def _e0_audit(df: pd.DataFrame, sha: str) -> dict[str, Any]:
    return {
        "sha256": sha,
        "sha256_verified": sha == EXPECTED_SHA256,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "n_economies": int(df["country"].nunique()),
        "strata_counts": {k: int(v) for k, v in df.groupby("group")["country"].nunique().to_dict().items()},
        "period_min": str(df.loc[df["quarter"].idxmin(), "period"]),
        "period_max": str(df.loc[df["quarter"].idxmax(), "period"]),
        "rows_dev_le_2022Q4": int((df["quarter"] <= Q_DEV_END).sum()),
        "rows_replay_2023Q1_2025Q4": int(((df["quarter"] >= Q_REPLAY_START) & (df["quarter"] <= Q_REPLAY_END)).sum()),
        "rows_partial_2026": int((df["quarter"] >= Q_2026_START).sum()),
        "ilostat_breaks_total": int(df["brk"].sum()),
        "ilostat_breaks_dev": int(df.loc[df["quarter"] <= Q_DEV_END, "brk"].sum()),
        "une15_missing": int(df["une15"].isna().sum()),
        "duplicate_country_quarter": int(df.duplicated(["country", "quarter"]).sum()),
        "eurostat_breaks_used": False,
        "external_models_used": False,
    }


def _extract_w8_episodes(df: pd.DataFrame, *, stride: int = 2) -> list[dict[str, Any]]:
    """Extract contiguous, break-free W=8 episodes with past-only seasonal adjustment (o-15..o-8)."""
    rows: list[dict[str, Any]] = []
    for country, grp in df.groupby("country", sort=True):
        g = grp.sort_values("quarter").reset_index(drop=True)
        group_name = str(g["group"].iloc[0])
        qs = g["quarter"].to_numpy(dtype=np.int64)
        vals = g["une15"].to_numpy(dtype=np.float64)
        brks = g["brk"].to_numpy(dtype=np.int64)
        periods = g["period"].tolist()
        for end_i in range(15, len(g)):
            if end_i % stride != (len(g) - 1) % stride and stride > 1:
                continue
            win_idx = slice(end_i - WINDOW + 1, end_i + 1)
            prev_idx = slice(end_i - 2 * WINDOW + 1, end_i - WINDOW + 1)
            # Require contiguous quarters with zero breaks in [o-15 .. o]
            full_q = qs[end_i - 2 * WINDOW + 1 : end_i + 1]
            if len(full_q) != 2 * WINDOW or not np.all(np.diff(full_q) == 1):
                continue
            if np.any(brks[end_i - 2 * WINDOW + 1 : end_i + 1] > 0):
                continue
            raw_cur = vals[win_idx]
            raw_prev = vals[prev_idx]
            if not np.isfinite(raw_cur).all() or not np.isfinite(raw_prev).all():
                continue
            # Past-only seasonal adjustment: subtract corresponding quarter one year prior (o-11..o-8 -> o-7..o-4, etc.)
            adj = raw_cur - raw_prev
            centered = adj - adj.mean()
            intensity = float(np.linalg.norm(centered))
            if not np.isfinite(intensity) or intensity <= MIN_INTENSITY:
                continue
            shape = centered / intensity
            rows.append(
                {
                    "country": str(country),
                    "group": group_name,
                    "start": int(qs[end_i - WINDOW + 1]),
                    "end": int(qs[end_i]),
                    "period_end": str(periods[end_i]),
                    "replicate": int(qs[end_i] // 16),  # chronological group block for inner select_k
                    "raw": adj.astype(np.float64),
                    "raw_unadj": raw_cur.astype(np.float64),
                    "shape": shape.astype(np.float64),
                    "key": f"{country}:{int(qs[end_i])}",
                    "origin_idx_in_country": int(end_i),
                }
            )
    return rows


def _extract_e5_origins(df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract contiguous break-free W=8 -> H=4 forecast origins on unadjusted une15."""
    dev_rows, rep_rows = [], []
    for country, grp in df.groupby("country", sort=True):
        g = grp.sort_values("quarter").reset_index(drop=True)
        qs = g["quarter"].to_numpy(dtype=np.int64)
        vals = g["une15"].to_numpy(dtype=np.float64)
        brks = g["brk"].to_numpy(dtype=np.int64)
        periods = g["period"].tolist()
        for orig_i in range(WINDOW - 1, len(g) - HORIZON):
            span_q = qs[orig_i - WINDOW + 1 : orig_i + HORIZON + 1]
            if len(span_q) != WINDOW + HORIZON or not np.all(np.diff(span_q) == 1):
                continue
            if np.any(brks[orig_i - WINDOW + 1 : orig_i + HORIZON + 1] > 0):
                continue
            hist = vals[orig_i - WINDOW + 1 : orig_i + 1]
            fut = vals[orig_i + 1 : orig_i + 1 + HORIZON]
            if not np.isfinite(hist).all() or not np.isfinite(fut).all():
                continue
            q_mod = int(qs[orig_i] % 4)
            ang = 2.0 * np.pi * q_mod / 4.0
            feat = np.concatenate([hist, [np.sin(ang), np.cos(ang)]])
            target = fut - vals[orig_i]
            row = {
                "country": str(country),
                "group": str(g["group"].iloc[0]),
                "origin_q": int(qs[orig_i]),
                "target_end_q": int(qs[orig_i + HORIZON]),
                "period": str(periods[orig_i]),
                "feat": feat,
                "hist": hist,
                "prefix": vals[: orig_i + 1],
                "target": target,
                "origin_rate": float(vals[orig_i]),
            }
            if row["target_end_q"] <= Q_DEV_END:
                dev_rows.append(row)
            elif row["origin_q"] >= Q_REPLAY_START and row["target_end_q"] <= Q_REPLAY_END:
                rep_rows.append(row)
    return dev_rows, rep_rows


def _country_balanced_weights(countries: np.ndarray) -> np.ndarray:
    uniq, counts = np.unique(countries, return_counts=True)
    cmap = {u: 1.0 / (len(uniq) * c) for u, c in zip(uniq, counts)}
    return np.array([cmap[c] for c in countries], dtype=np.float64)


def _train_torch_es(
    model: nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    *,
    seed: int = 1701,
    max_epochs: int = 80,
    patience: int = 8,
    batch_size: int = 32,
    lr: float = 1e-3,
) -> tuple[nn.Module, int, dict[str, np.ndarray]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean = x_tr.mean(axis=0, keepdims=True)
    std = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
    xs = (x_tr - mean) / std
    n = len(xs)
    perm = rng.permutation(n)
    n_val = max(16, int(round(0.2 * n)))
    vi, ti = perm[:n_val], perm[n_val:]

    xt = torch.tensor(xs[ti], dtype=torch.float32)
    yt = torch.tensor(y_tr[ti], dtype=torch.float32)
    wt = torch.tensor(w_tr[ti] / w_tr[ti].sum(), dtype=torch.float32)
    xv = torch.tensor(xs[vi], dtype=torch.float32)
    yv = torch.tensor(y_tr[vi], dtype=torch.float32)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    wait = 0
    ep_run = 0
    for _ in range(max_epochs):
        model.train()
        order = rng.permutation(len(xt))
        for st in range(0, len(xt), batch_size):
            idx = order[st : st + batch_size]
            pred = model(xt[idx])
            per_row = F.mse_loss(pred, yt[idx], reduction="none").mean(dim=1)
            loss = (per_row * (wt[idx] / wt[idx].sum())).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(torch.abs(model(xv) - yv).mean().item())
        ep_run += 1
        if np.isfinite(vl) and vl < best_val - 1e-6:
            best_val = vl
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state, strict=True)
    model.eval()
    return model, ep_run, {"mean": mean, "std": std}


def _eval_forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray, countries: np.ndarray) -> dict[str, Any]:
    err = np.abs(y_true - y_pred)
    uniq = np.unique(countries)
    cb_leads = np.mean([err[countries == c].mean(axis=0) for c in uniq], axis=0)
    return {
        "mae_by_lead_cb": [round(float(v), 4) for v in cb_leads],
        "path_mae_cb": round(float(cb_leads.mean()), 4),
        "path_mae_micro": round(float(err.mean()), 4),
        "mae_h1_cb": round(float(cb_leads[0]), 4),
        "mae_h4_cb": round(float(cb_leads[3]), 4),
        "change_mae_cb": round(
            float(np.mean([np.abs(np.diff(y_true[countries == c], axis=1) - np.diff(y_pred[countries == c], axis=1)).mean() for c in uniq])),
            4,
        ),
        "bias_cb": round(float(np.mean([(y_pred[countries == c] - y_true[countries == c]).mean() for c in uniq])), 4),
    }


def _paired_bootstrap_ci(diff_by_row: np.ndarray, countries: np.ndarray, *, n_boot: int = 2000, seed: int = 1701) -> dict[str, float]:
    """Economy-clustered bootstrap CI for paired difference."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(countries)
    c_means = np.array([diff_by_row[countries == c].mean() for c in uniq], dtype=np.float64)
    obs = float(c_means.mean())
    boots = np.array([c_means[rng.integers(0, len(uniq), size=len(uniq))].mean() for _ in range(n_boot)])
    return {
        "mean": round(obs, 4),
        "upper_95_one_sided": round(float(np.quantile(boots, 0.95)), 4),
        "ci95_lo": round(float(np.quantile(boots, 0.025)), 4),
        "ci95_hi": round(float(np.quantile(boots, 0.975)), 4),
    }


def _select_ridge_alpha(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    kf = KFold(n_splits=4, shuffle=True, random_state=1701)
    best_a, best_mae = 0.01, float("inf")
    for a in (0.001, 0.01, 0.1, 1.0):
        maes = []
        for ti, vi in kf.split(x):
            fit = forecasting.fit_f0_direct_ridge(x[ti], y[ti], w[ti] / w[ti].sum(), alpha_rid=a)
            maes.append(float(np.abs(y[vi] - forecasting.predict_ridge(fit, x[vi])).mean()))
        if np.mean(maes) < best_mae:
            best_mae, best_a = float(np.mean(maes)), a
    best_g, best_gm = 0.0, float("inf")
    for g in (0.0, 0.01, 0.1, 1.0):
        maes = []
        for ti, vi in kf.split(x):
            fit = forecasting.fit_coupled_horizon_ridge(x[ti], y[ti], w[ti] / w[ti].sum(), alpha_rid=best_a, gamma_lead=g)
            maes.append(float(np.abs(y[vi] - forecasting.predict_ridge(fit, x[vi])).mean()))
        if np.mean(maes) < best_gm:
            best_gm, best_g = float(np.mean(maes)), g
    return best_a, best_g


def run_real_poc(
    *,
    panel_path: Path,
    output_dir: Path,
    n_refits: int = 30,
    valid_draws: int = 64,
    max_attempts: int = 512,
    caliper: float = 0.50,
    seed: int = 1701,
) -> dict[str, Any]:
    _set_single_thread()
    t_all = time.perf_counter()

    sha = _sha256(panel_path)
    if sha != EXPECTED_SHA256:
        raise ValueError(f"ILOSTAT SHA-256 mismatch: {sha} != {EXPECTED_SHA256}")

    df = pd.read_csv(panel_path)
    e0 = _e0_audit(df, sha)

    # --- E2 / E3 Episode Extraction (development <= 2022Q4; replay 2023Q1-2025Q4) ---
    dev_eps_all = _extract_w8_episodes(df, stride=2)
    dev_eps = [e for e in dev_eps_all if e["end"] <= Q_DEV_END]
    # Split dev chronologically into train (<= 2018Q4 = 8075) / calib (2019Q1..2022Q4) for E3 threshold calibration
    Q_TR_END = 8075
    tr_eps = [e for e in dev_eps if e["end"] <= Q_TR_END]
    ca_eps = [e for e in dev_eps if Q_TR_END < e["end"] <= Q_DEV_END]
    all_eps_s1 = _extract_w8_episodes(df, stride=1)
    rep_eps = [e for e in all_eps_s1 if Q_REPLAY_START <= e["end"] <= Q_REPLAY_END]

    tr_s = np.stack([e["shape"] for e in tr_eps])
    ca_s = np.stack([e["shape"] for e in ca_eps])
    rep_s = np.stack([e["shape"] for e in rep_eps])
    tr_c = np.array([e["country"] for e in tr_eps])

    # E2 comparators (fitted strictly on tr_eps, audited on replay rep_eps in common normalized shape space)
    def _shape_dist_and_sil(ev_shapes, tr_shapes, lab_ev, med_idx):
        dk = float(np.mean(np.sum((ev_shapes - tr_shapes[med_idx][lab_ev]) ** 2, axis=1)))
        d2_all = np.sum((tr_shapes[:, None, :] - tr_shapes[None, :, :]) ** 2, axis=2)
        m1 = int(np.argmin(d2_all.mean(axis=1)))
        d1 = float(np.mean(np.sum((ev_shapes - tr_shapes[m1][None, :]) ** 2, axis=1)))
        gk = float(1.0 - dk / d1) if d1 > 1e-12 else None
        sil = float(silhouette_score(ev_shapes, lab_ev)) if len(np.unique(lab_ev)) >= 2 else None
        return dk, gk, sil

    e2_results: dict[str, Any] = {}
    donors = [
        interventions.HistoricalWindow(
            values=tuple(float(v) for v in e["raw"]),
            start_quarter=e["start"],
            available_at=e["end"],
            break_free=True,
        )
        for e in tr_eps
    ]
    scales = _make_edit_scales(tr_eps, caliper=caliper)
    budget = interventions.EditBudget(valid=valid_draws, attempts=max_attempts)

    e3_results: dict[str, Any] = {}
    rep_gate_accepts: dict[str, np.ndarray] = {}
    rep_med_info: dict[str, Any] = {}

    for rk in ("identity", "transformer"):
        if rk == "identity":
            enc, ref_ep = None, 0
        else:
            enc, ref_ep, _ = _fit_transformer_es(tr_s, seed=seed, max_epochs=80, patience=8)

        tr_f = _encode_batch(enc, tr_s, kind=rk)
        ca_f = _encode_batch(enc, ca_s, kind=rk)
        rep_f = _encode_batch(enc, rep_s, kind=rk)

        chosen_k, k_table = _inner_select_k(tr_eps, tr_f, tr_s, tr_c, n_refits=3, seed=seed + 3000)
        med = prototypes.fit_observed(tr_f, tr_c, chosen_k, seed=seed, starts=10)
        rep_lab, rep_mar = prototypes.assign(rep_f, med)
        dk, gk, sil = _shape_dist_and_sil(rep_s, tr_s, rep_lab, med.indices)

        # Full-refit B_i vs conditional B_i^cond on calib and replay
        ca_b_cond = _conditional_stability(tr_f, tr_c, med, ca_f, n_resamples=min(n_refits, 30), seed=4711 + seed)
        rep_b_cond = _conditional_stability(tr_f, tr_c, med, rep_f, n_resamples=min(n_refits, 30), seed=4712 + seed)
        ca_b_full, ca_ok, _ = _full_refit_b(
            tr_s, tr_c, enc, med, ca_s, kind=rk, n_refits=n_refits, max_epochs=80, patience=8, seed=4711 + seed
        )
        rep_b_full, rep_ok, _ = _full_refit_b(
            tr_s, tr_c, enc, med, rep_s, kind=rk, n_refits=n_refits, max_epochs=80, patience=8, seed=4712 + seed
        )

        e2_results[rk] = {
            "selected_k": int(chosen_k),
            "ref_epochs": int(ref_ep),
            "distortion_replay": round(dk, 4),
            "G_K_replay": None if gk is None else round(gk, 4),
            "silhouette_replay_raw_shape": None if sil is None else round(sil, 4),
            "mean_b_cond_replay": round(float(np.nanmean(rep_b_cond)), 4),
            "mean_b_full_replay": round(float(np.nanmean(rep_b_full)), 4),
            "spearman_cond_vs_full": _safe_spearman(rep_b_cond, rep_b_full),
            "mae_cond_vs_full": round(float(np.nanmean(np.abs(rep_b_cond - rep_b_full))), 4),
        }

        def _audit_split(eps, feats, stab, e_seed):
            labs, mars = prototypes.assign(feats, med)
            rows = []
            for idx, ep in enumerate(eps):
                res = _paired_assay_episode(
                    ep,
                    encoder_model=enc,
                    kind=rk,
                    med_vectors=med.vectors,
                    incumbent=int(labs[idx]),
                    orig_margin=float(mars[idx]),
                    donors=donors,
                    scales=scales,
                    budget=budget,
                    edit_seed=e_seed,
                )
                rows.append({"margin": float(mars[idx]), "stability": float(stab[idx]) if np.isfinite(stab[idx]) else None, **res})
            return rows

        ca_rows = _audit_split(ca_eps, ca_f, ca_b_full, 3711 + seed)
        rp_rows = _audit_split(rep_eps, rep_f, rep_b_full, 3721 + seed)

        def _mf(vals, floor):
            arr = [float(v) for v in vals if v is not None and np.isfinite(v)]
            return max(floor, float(np.median(arr))) if arr else floor

        tau_m = _mf([r["margin"] for r in ca_rows], 0.05)
        tau_b = _mf([r["stability"] for r in ca_rows], 0.05)
        tau_f = _mf([r["fid_flip"] for r in ca_rows], 0.05)
        tau_rf = _mf([None if r["gen_flip"] is None else 1.0 - r["gen_flip"] for r in ca_rows], 0.05)
        tau_dm = _mf([r["fid_mdrop"] for r in ca_rows], 1e-4)
        tau_rm = _mf([None if r["gen_mdrop"] is None else 1.0 - r["gen_mdrop"] for r in ca_rows], 1e-4)
        plc_vals = np.array([r["plc_mdrop"] for r in ca_rows if r["plc_mdrop"] is not None and np.isfinite(r["plc_mdrop"])])
        tau_dm_plc10 = null_quantile_threshold(plc_vals, alpha_gate=0.10, min_floor=1e-4)

        b7_flip_b5 = np.array([
            (r["margin"] is not None and r["margin"] >= tau_m)
            and (r["stability"] is not None and r["stability"] >= tau_b)
            and (r["fid_flip"] is not None and r["fid_flip"] >= tau_f)
            and (r["gen_flip"] is not None and (1.0 - r["gen_flip"]) >= tau_rf)
            for r in rp_rows
        ], dtype=bool)
        b7_m = np.array([
            b7_margin_decision(
                margin=r["margin"], stability=r["stability"], delta_m=r["fid_mdrop"],
                resistance_m=None if r["gen_mdrop"] is None else 1.0 - float(r["gen_mdrop"]),
                tau_margin=tau_m, tau_stability=tau_b, tau_delta_m=tau_dm, tau_resistance_m=tau_rm,
                require_resistance=False,
            ).accepted
            for r in rp_rows
        ], dtype=bool)
        b7_m_b5m = np.array([
            b7_margin_decision(
                margin=r["margin"], stability=r["stability"], delta_m=r["fid_mdrop"],
                resistance_m=None if r["gen_mdrop"] is None else 1.0 - float(r["gen_mdrop"]),
                tau_margin=tau_m, tau_stability=tau_b, tau_delta_m=tau_dm, tau_resistance_m=tau_rm,
                require_resistance=True,
            ).accepted
            for r in rp_rows
        ], dtype=bool)
        b7_m_plc10_b5m = np.array([
            b7_margin_decision(
                margin=r["margin"], stability=r["stability"], delta_m=r["fid_mdrop"],
                resistance_m=None if r["gen_mdrop"] is None else 1.0 - float(r["gen_mdrop"]),
                tau_margin=tau_m, tau_stability=tau_b, tau_delta_m=tau_dm_plc10, tau_resistance_m=tau_rm,
                require_resistance=True,
            ).accepted
            for r in rp_rows
        ], dtype=bool)
        rep_gate_accepts[rk] = b7_m_b5m
        rep_med_info[rk] = {"med": med, "enc": enc, "lab": rep_lab, "mar": rep_mar}

        def _arr(key):
            return np.array([np.nan if r[key] is None else float(r[key]) for r in rp_rows], dtype=np.float64)

        af, apf, am, apm = _arr("aud_flip"), _arr("aud_plc_flip"), _arr("aud_mdrop"), _arr("aud_plc_mdrop")
        ff, fm, mar = _arr("fid_flip"), _arr("fid_mdrop"), _arr("margin")
        m_f = np.isfinite(af) & np.isfinite(apf)
        m_m = np.isfinite(am) & np.isfinite(apm)

        e3_results[rk] = {
            "n_train": len(tr_eps),
            "n_calib": len(ca_eps),
            "n_replay": len(rp_rows),
            "refits_ok": {"calib": int(ca_ok), "replay": int(rep_ok)},
            "thresholds": {
                "margin": round(tau_m, 4),
                "stability": round(tau_b, 4),
                "fid_flip": round(tau_f, 4),
                "res_flip": round(tau_rf, 4),
                "fid_mdrop_dev": round(tau_dm, 4),
                "fid_mdrop_plc_a10": round(tau_dm_plc10, 4),
                "res_mdrop": round(tau_rm, 4),
            },
            "h1b_replay_flip": {
                "n_auditable": int(m_f.sum()),
                "f_pop": round(float(af[m_f].mean()), 4) if m_f.any() else None,
                "delta_f_xai": round(float((af[m_f] - apf[m_f]).mean()), 4) if m_f.any() else None,
            },
            "h1b_replay_margin": {
                "n_auditable": int(m_m.sum()),
                "f_pop": round(float(am[m_m].mean()), 4) if m_m.any() else None,
                "delta_f_xai": round(float((am[m_m] - apm[m_m]).mean()), 4) if m_m.any() else None,
            },
            "zero_flip_diagnostics_real": {
                "frac_flip_zero": round(float(np.mean(ff[np.isfinite(ff)] == 0.0)), 4) if np.isfinite(ff).any() else None,
                "frac_mdrop_pos": round(float(np.mean(fm[np.isfinite(fm)] > 0.0)), 4) if np.isfinite(fm).any() else None,
                "spearman_flip_vs_margin": _safe_spearman(ff, mar),
                "spearman_mdrop_vs_margin": _safe_spearman(fm, mar),
                "mean_gen_flip": round(float(np.nanmean(_arr("gen_flip"))), 4),
                "mean_gen_mdrop": round(float(np.nanmean(_arr("gen_mdrop"))), 4),
            },
            "native_coverage_replay": {
                "B7_flip_and_B5": round(float(b7_flip_b5.mean()), 4),
                "B7_margin_dev": round(float(b7_m.mean()), 4),
                "B7_margin_dev+B5_M": round(float(b7_m_b5m.mean()), 4),
                "null_placebo_a0.10+B5_M": round(float(b7_m_plc10_b5m.mean()), 4),
            },
        }

    # Add classical E2 comparators on identical real splits (k=selected K of identity)
    k_ref = e2_results["identity"]["selected_k"]
    ks = comparators.fit_kshape_comparator(tr_s, rep_s, k=k_ref, seed=seed)
    um = comparators.fit_umap_kmeans_comparator(tr_s, rep_s, k=k_ref, seed=seed, n_neighbors=12)
    # Pin compatibility_layout check noted in Phase 5.7
    bp = comparators.fit_local_biplot_comparator(tr_s, rep_s, n_components=2)
    e2_results["k-Shape"] = {"k": k_ref, "distortion_replay": round(ks.distortion_eval, 4)}
    e2_results["UMAP+KMeans"] = {"k": k_ref, "distortion_replay": round(um.distortion_eval, 4)}
    e2_results["Local-Biplot(PCA)"] = {"explained_variance_ratio": [round(v, 4) for v in bp["explained_variance_ratio"]]}

    # --- E5 Track U Forecasting Ladder (dev <= 2022Q4 -> replay 2023Q1-2025Q4) ---
    dev_o, rep_o = _extract_e5_origins(df)
    x_tr = np.stack([r["feat"] for r in dev_o])
    y_tr = np.stack([r["target"] for r in dev_o])
    c_tr = np.array([r["country"] for r in dev_o])
    w_tr = _country_balanced_weights(c_tr)

    x_rp = np.stack([r["feat"] for r in rep_o])
    y_rp = np.stack([r["target"] for r in rep_o])
    c_rp = np.array([r["country"] for r in rep_o])
    hist_rp = np.stack([r["hist"] for r in rep_o])
    pref_rp = [r["prefix"] for r in rep_o]

    alpha_f0, gamma_cp = _select_ridge_alpha(x_tr, y_tr, w_tr)
    fit_f0 = forecasting.fit_f0_direct_ridge(x_tr, y_tr, w_tr, alpha_rid=alpha_f0)
    fit_cp = forecasting.fit_coupled_horizon_ridge(x_tr, y_tr, w_tr, alpha_rid=alpha_f0, gamma_lead=gamma_cp)
    pred_f0 = forecasting.predict_ridge(fit_f0, x_rp)
    pred_cp = forecasting.predict_ridge(fit_cp, x_rp)

    e5_preds: dict[str, np.ndarray] = {
        "Seasonal-Naive": comparators.predict_seasonal_naive_changes(hist_rp, horizon=HORIZON),
        "Local-SARIMA(1,0,0)(1,0,0,4)": comparators.predict_local_sarima_changes(pref_rp, horizon=HORIZON),
        "F0-Direct-Ridge": pred_f0,
        "Coupled-Ridge(Eq.38)": pred_cp,
    }
    p_en, _ = comparators.fit_predict_elastic_net(x_tr, y_tr, x_rp, l1_ratio=0.5, alpha=0.01, seed=seed)
    e5_preds["ElasticNet"] = p_en
    p_gp, _ = comparators.fit_predict_gp(x_tr, y_tr, x_rp, seed=seed, max_train=200)
    e5_preds["GP-RBF-Aniso"] = p_gp

    neural_meta: dict[str, Any] = {}
    for name, ctor in (
        ("Shallow-MLP", lambda: comparators.ShallowMLP(x_tr.shape[1], hidden=32, out_dim=HORIZON, dropout=0.1)),
        ("Compact-N-HiTS", lambda: comparators.CompactNHiTS(x_tr.shape[1], out_dim=HORIZON, hidden=32, pools=(4, 2, 1))),
        ("Compact-TFT", lambda: comparators.CompactTFT(x_tr.shape[1], d_model=16, out_dim=HORIZON, n_heads=2, dropout=0.1)),
    ):
        m, ep_run, norm_s = _train_torch_es(ctor(), x_tr, y_tr, w_tr, seed=seed, max_epochs=80, patience=8)
        with torch.no_grad():
            xr_t = torch.tensor((x_rp - norm_s["mean"]) / norm_s["std"], dtype=torch.float32)
            e5_preds[name] = m(xr_t).cpu().numpy().astype(np.float64)
        neural_meta[name] = {"epochs_run": int(ep_run)}

    # --- F5_margin donor correction on top of F0 using identity B7_margin+B5_M gate ---
    # Build dev donor error bank from F0 predictions on dev_o (leave-recipient-out by country)
    dev_f0_pred = forecasting.predict_ridge(fit_f0, x_tr)
    dev_f0_err = y_tr - dev_f0_pred
    dev_shapes = np.stack([
        (r["hist"] - r["hist"].mean()) / max(float(np.linalg.norm(r["hist"] - r["hist"].mean())), MIN_INTENSITY)
        for r in dev_o
    ])
    rep_key_acc = {rep_eps[i]["key"]: bool(rep_gate_accepts["identity"][i]) for i in range(len(rep_eps))}

    lam = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    f5_pred = pred_f0.copy()
    donor_errs, donor_ws, donor_srcs, accepted_flags = [], [], [], []
    base_rates = np.array([r["origin_rate"] for r in rep_o])[:, None] + pred_f0
    true_rates = np.array([r["origin_rate"] for r in rep_o])[:, None] + y_rp

    for i, r in enumerate(rep_o):
        key = f"{r['country']}:{r['origin_q']}"
        acc = bool(rep_key_acc.get(key, False))
        accepted_flags.append(acc)
        sh = (r["hist"] - r["hist"].mean()) / max(float(np.linalg.norm(r["hist"] - r["hist"].mean())), MIN_INTENSITY)
        elig = (c_tr != r["country"])
        dists = np.linalg.norm(dev_shapes[elig] - sh[None, :], axis=1)
        top_local = np.argsort(dists)[:5]
        global_idx = np.flatnonzero(elig)[top_local]
        d_w = 1.0 / np.maximum(dists[top_local], 1e-3)
        d_w = d_w / d_w.sum()
        d_e = dev_f0_err[global_idx]
        d_s = [str(c_tr[j]) for j in global_idx]
        donor_errs.append(d_e)
        donor_ws.append(d_w)
        donor_srcs.append(d_s)
        if acc:
            f5_pred[i] = pred_f0[i] + lam * (d_w @ d_e)

    e5_preds["F5_margin(B7_m+B5_M)"] = f5_pred
    e5_metrics = {name: _eval_forecast_metrics(y_rp, pred, c_rp) for name, pred in e5_preds.items()}

    # Lead-1 non-inferiority check: F5_margin - F0
    h1_diff = np.abs(y_rp[:, 0] - f5_pred[:, 0]) - np.abs(y_rp[:, 0] - pred_f0[:, 0])
    ni_h1 = _paired_bootstrap_ci(h1_diff, c_rp, n_boot=2000, seed=seed)

    # Eq. 39 directed source contributions (n_min = 5)
    eq39 = forecasting.source_contributions_and_deletion(
        true_rates, base_rates, donor_errs, donor_ws, donor_srcs,
        [str(c) for c in c_rp], accepted_flags, lam, min_exposure=5,
    )
    resolved_edges = {k: v for k, v in eq39["edges"].items() if v["status"] == "resolved"}

    result = {
        "protocol_context": "FG-TPL r09/v10 FIRST REAL-PANEL PoC (oe1-ilostat-quarterly CC BY 4.0 ONLY; no Eurostat, no PSANH, no shift)",
        "proposal_sha256": R09_SHA256,
        "protocol_sha256": V10_SHA256,
        "stamp": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
        "e0_audit": e0,
        "e2_representations": e2_results,
        "e3_real_panel_faithfulness": e3_results,
        "e5_forecast_ladder_replay": {
            "n_dev_origins": len(dev_o),
            "n_replay_origins": len(rep_o),
            "n_replay_economies": int(len(np.unique(c_rp))),
            "selected_f0_alpha": float(alpha_f0),
            "selected_coupled_gamma": float(gamma_cp),
            "neural_epochs": neural_meta,
            "metrics": e5_metrics,
            "f5_margin_use_rate": round(float(np.mean(accepted_flags)), 4),
            "f5_margin_minus_f0_h1_pp": ni_h1,
            "eq39_edges_total": len(eq39["edges"]),
            "eq39_edges_resolved_nmin5": len(resolved_edges),
        },
        "elapsed_seconds": round(time.perf_counter() - t_all, 3),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="First real-panel FG-TPL PoC on oe1-ilostat-quarterly (CC BY 4.0).")
    parser.add_argument("--panel", type=Path, default=Path("../../.papersmith/cache/oe1-r05/ilostat/panel.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-refits", type=int, default=30)
    args = parser.parse_args(argv)
    out = run_real_poc(panel_path=args.panel.resolve(), output_dir=args.output_dir.resolve(), n_refits=args.n_refits)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
