"""Real ILOSTAT bridge: E5g (F6 vs F7 trajectory explainability), simultaneous H=1..4 bands, Track X iTransformer (10 seeds), and 4-group cluster profile.

Strictly on `oe1-ilostat-quarterly` (CC BY 4.0, SHA-256 verified):
- ZERO Eurostat breaks, ZERO PSANH/OE2, ZERO sealed `shift` family.
- Exact `v10` partitions (`dev <= 2022Q4`, `replay 2023Q1-2025Q4`, `partial 2026` excluded).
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
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from FG_TPL import comparators, forecasting, prototypes
from FG_TPL.geometry import interior_starts
from FG_TPL.margin_faithfulness import incumbent_margin
from FG_TPL_Benchmark.e3_campaign import _set_single_thread
from FG_TPL_Benchmark.e3_concept import BLOCK_LENGTH, MIN_INTENSITY, WINDOW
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
    _paired_bootstrap_ci,
)

TRACK_X_VARS = ("une15", "une1524", "une25", "part15", "emp15", "une_bas", "une_int", "une_adv")
GROUPS_4 = {
    "age": ("une1524", "une25"),
    "education": ("une_bas", "une_int", "une_adv"),
    "part_emp": ("part15", "emp15"),
    "duration": ("ltu12",),
}
SEEDS_10 = tuple(range(1701, 1711))


def _simultaneous_bands(dev_o: list[dict[str, Any]], rep_o: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute past-calibrated 80% and 95% simultaneous 4-lead path bands for F0-Direct-Ridge."""
    out: dict[str, Any] = {}
    for label, tr_end, ca_lo, ca_hi in (
        ("calib_2019_2022_incl_pand", 8075, 8076, Q_DEV_END),
        ("calib_2017_2019_prepand", 8067, 8068, 8079),
    ):
        tr = [o for o in dev_o if o["target_end_q"] <= tr_end]
        ca = [o for o in dev_o if ca_lo <= o["origin_q"] and o["target_end_q"] <= ca_hi]
        xtr = np.stack([o["feat"] for o in tr])
        ytr = np.stack([o["target"] for o in tr])
        wtr = _country_balanced_weights(np.array([o["country"] for o in tr]))
        fit = forecasting.fit_f0_direct_ridge(xtr, ytr, wtr, alpha_rid=0.001)

        ca_pred = forecasting.predict_ridge(fit, np.stack([o["feat"] for o in ca]))
        ca_y = np.stack([o["target"] for o in ca])
        ca_res = np.abs(ca_y - ca_pred)
        ca_max = ca_res.max(axis=1)

        rp_pred = forecasting.predict_ridge(fit, np.stack([o["feat"] for o in rep_o]))
        rp_y = np.stack([o["target"] for o in rep_o])
        rp_res = np.abs(rp_y - rp_pred)
        rp_max = rp_res.max(axis=1)

        levels = {}
        for alpha in (0.20, 0.05):
            # Finite-sample conformal quantile ceil((n+1)*(1-alpha))/n
            n = len(ca_max)
            q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
            rad_sim = float(np.quantile(ca_max, q_level))
            rad_lead = np.quantile(ca_res, q_level, axis=0)
            levels[f"{int(round((1-alpha)*100))}%"] = {
                "sim_half_width_pp": round(rad_sim, 4),
                "sim_full_width_pp": round(2.0 * rad_sim, 4),
                "emp_sim_coverage": round(float(np.mean(rp_max <= rad_sim)), 4),
                "emp_per_lead_coverage_under_sim": [round(float(np.mean(rp_res[:, h] <= rad_sim)), 4) for h in range(4)],
                "per_lead_half_width_pp": [round(float(v), 4) for v in rad_lead],
                "emp_per_lead_coverage_marginal": [round(float(np.mean(rp_res[:, h] <= rad_lead[h])), 4) for h in range(4)],
            }
        out[label] = {"n_train": len(tr), "n_calib": len(ca), "n_replay": len(rep_o), "bands": levels}
    return out


def _lead_rank_agreements(
    origins: list[dict[str, Any]],
    med: prototypes.MedoidModel,
    f0_fit,
    dev_bank_blocks: np.ndarray,
    *,
    seed: int = 1701,
    n_draws: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-origin continuous cluster sensitivity map a_i(s), F0 lead sensitivity maps b_{i,h}(s),
    and exact Eq. (29)-(30) alignment statistic T_i (using matched decoy episodes)."""
    rng = np.random.default_rng(seed)
    starts = tuple(interior_starts(WINDOW, BLOCK_LENGTH))  # 5 interior positions (1..5)
    n_pos = len(starts)
    a_maps = np.empty((len(origins), n_pos), dtype=np.float64)
    b_maps = np.empty((len(origins), HORIZON, n_pos), dtype=np.float64)

    for i, o in enumerate(origins):
        hist = o["hist"]
        q_mod = int(o["origin_q"] % 4)
        ang = 2.0 * np.pi * q_mod / 4.0
        sc = np.array([np.sin(ang), np.cos(ang)], dtype=np.float64)
        sh0 = (hist - hist.mean()) / max(float(np.linalg.norm(hist - hist.mean())), MIN_INTENSITY)
        lab0, mar0 = prototypes.assign(sh0[None, :], med)
        inc = int(lab0[0])
        m0 = float(mar0[0])
        y0 = forecasting.predict_ridge(f0_fit, np.concatenate([hist, sc])[None, :])[0]

        for pi, s in enumerate(starts):
            picks = rng.integers(0, len(dev_bank_blocks), size=n_draws)
            repls = dev_bank_blocks[picks]
            # Level-anchor block to query block mean
            repls = repls - repls.mean(axis=1, keepdims=True) + hist[s : s + BLOCK_LENGTH].mean()
            edited = np.repeat(hist[None, :], n_draws, axis=0)
            edited[:, s : s + BLOCK_LENGTH] = repls
            cent = edited - edited.mean(axis=1, keepdims=True)
            norms = np.maximum(np.linalg.norm(cent, axis=1, keepdims=True), MIN_INTENSITY)
            sh_e = cent / norms
            m_after = incumbent_margin(sh_e, med.vectors, inc)
            a_maps[i, pi] = float(np.mean(m0 - m_after))

            feats_e = np.concatenate([edited, np.repeat(sc[None, :], n_draws, axis=0)], axis=1)
            y_e = forecasting.predict_ridge(f0_fit, feats_e)
            b_maps[i, :, pi] = np.mean(np.abs(y_e - y0[None, :]), axis=0)

    # Same-episode rank agreement per lead vs matched-decoy (shifted circular index)
    raw_rho = np.full((len(origins), HORIZON), np.nan, dtype=np.float64)
    decoy_rho = np.full((len(origins), HORIZON), np.nan, dtype=np.float64)
    for i in range(len(origins)):
        if np.std(a_maps[i]) <= 1e-12:
            continue
        for h in range(HORIZON):
            if np.std(b_maps[i, h]) <= 1e-12:
                continue
            raw_rho[i, h] = float(spearmanr(a_maps[i], b_maps[i, h]).statistic)
            # Matched decoys: average correlation of a_i against 3 other origins' b_{j,h}
            decs = []
            for shift in (7, 19, 31):
                j = (i + shift) % len(origins)
                if np.std(b_maps[j, h]) > 1e-12:
                    decs.append(float(spearmanr(a_maps[i], b_maps[j, h]).statistic))
            if decs:
                decoy_rho[i, h] = float(np.mean(decs))
    return a_maps, b_maps, raw_rho, decoy_rho


def _run_e5g(dev_o: list[dict[str, Any]], rep_o: list[dict[str, Any]], *, seed: int = 1701) -> dict[str, Any]:
    """E5g (H1g): real-panel F6 vs F7 utility comparison on identical donor adjustments."""
    x_tr = np.stack([o["feat"] for o in dev_o])
    y_tr = np.stack([o["target"] for o in dev_o])
    c_tr = np.array([o["country"] for o in dev_o])
    w_tr = _country_balanced_weights(c_tr)
    f0_fit = forecasting.fit_f0_direct_ridge(x_tr, y_tr, w_tr, alpha_rid=0.001)

    dev_pred = forecasting.predict_ridge(f0_fit, x_tr)
    dev_err = y_tr - dev_pred
    dev_sh = np.stack([
        (o["hist"] - o["hist"].mean()) / max(float(np.linalg.norm(o["hist"] - o["hist"].mean())), MIN_INTENSITY)
        for o in dev_o
    ])
    med = prototypes.fit_observed(dev_sh, c_tr, 3, seed=seed, starts=10)

    # Build donor block bank from dev histories
    rng = np.random.default_rng(seed)
    blocks = []
    for o in dev_o:
        for s in interior_starts(WINDOW, BLOCK_LENGTH):
            blocks.append(o["hist"][s : s + BLOCK_LENGTH])
    bank_blocks = np.asarray(blocks, dtype=np.float64)

    # Candidate leave-recipient-out 5-NN donor adjustments (lam=0.25) on both dev & replay
    lam = 0.25
    def _proposals(origins, ref_sh, ref_err, ref_c, is_dev: bool):
        adj = np.empty((len(origins), HORIZON), dtype=np.float64)
        disp = np.empty(len(origins), dtype=np.float64)
        mar = np.empty(len(origins), dtype=np.float64)
        for i, o in enumerate(origins):
            sh = (o["hist"] - o["hist"].mean()) / max(float(np.linalg.norm(o["hist"] - o["hist"].mean())), MIN_INTENSITY)
            _, m_i = prototypes.assign(sh[None, :], med)
            mar[i] = float(m_i[0])
            elig = (ref_c != o["country"])
            if is_dev:
                elig &= True
            d = np.linalg.norm(ref_sh[elig] - sh[None, :], axis=1)
            top = np.argsort(d)[:5]
            w = 1.0 / np.maximum(d[top], 1e-3)
            w /= w.sum()
            de = ref_err[np.flatnonzero(elig)[top]]
            adj[i] = lam * (w @ de)
            mean_de = w @ de
            disp[i] = float(np.sum(w * np.sum((de - mean_de[None, :]) ** 2, axis=1)))
        return adj, disp, mar

    adj_tr, disp_tr, mar_tr = _proposals(dev_o, dev_sh, dev_err, c_tr, True)
    adj_rp, disp_rp, mar_rp = _proposals(rep_o, dev_sh, dev_err, c_tr, False)

    _, _, raw_tr, dec_tr = _lead_rank_agreements(dev_o, med, f0_fit, bank_blocks, seed=seed)
    _, _, raw_rp, dec_rp = _lead_rank_agreements(rep_o, med, f0_fit, bank_blocks, seed=seed + 100)

    def _align_t(adj, raw_r, dec_r):
        t_vals = np.zeros(len(adj), dtype=np.float64)
        valid = np.ones(len(adj), dtype=bool)
        for i in range(len(adj)):
            mag = np.abs(adj[i])
            if mag.sum() <= 1e-12 or not np.isfinite(raw_r[i]).all() or not np.isfinite(dec_r[i]).all():
                valid[i] = False
                continue
            shares = mag / mag.sum()
            t_vals[i] = float(np.sum((shares - 0.25) * (raw_r[i] - dec_r[i])))
        return t_vals, valid

    t_tr, v_tr = _align_t(adj_tr, raw_tr, dec_tr)
    t_rp, v_rp = _align_t(adj_rp, raw_rp, dec_rp)

    # Utility gain target: mean_h(|y - f0| - |y - (f0 + adj)|)
    rp_pred_f0 = forecasting.predict_ridge(f0_fit, np.stack([o["feat"] for o in rep_o]))
    rp_y = np.stack([o["target"] for o in rep_o])
    c_rp = np.array([o["country"] for o in rep_o])

    u_tr = (np.abs(y_tr - dev_pred) - np.abs(y_tr - (dev_pred + adj_tr))).mean(axis=1)
    u_rp = (np.abs(rp_y - rp_pred_f0) - np.abs(rp_y - (rp_pred_f0 + adj_rp))).mean(axis=1)

    # Nested utility regressors: F6 (no T) vs F7 (with T)
    z6_tr = np.column_stack([adj_tr, mar_tr, disp_tr])
    z6_rp = np.column_stack([adj_rp, mar_rp, disp_rp])
    mu6, sd6 = z6_tr[v_tr].mean(axis=0), np.maximum(z6_tr[v_tr].std(axis=0), 1e-6)
    z6_trs, z6_rps = (z6_tr[v_tr] - mu6) / sd6, (z6_rp[v_rp] - mu6) / sd6

    t_mu, t_sd = t_tr[v_tr].mean(), max(float(t_tr[v_tr].std()), 1e-6)
    z7_trs = np.column_stack([z6_trs, (t_tr[v_tr] - t_mu) / t_sd])
    z7_rps = np.column_stack([z6_rps, (t_rp[v_rp] - t_mu) / t_sd])

    f6 = Ridge(alpha=1.0).fit(z6_trs, u_tr[v_tr])
    f7 = Ridge(alpha=1.0).fit(z7_trs, u_tr[v_tr])
    s6, s7 = f6.predict(z6_rps), f7.predict(z7_rps)

    # Equal-coverage F6 vs F7 comparison on valid replay support
    yv, pv0, adjv, cv = rp_y[v_rp], rp_pred_f0[v_rp], adj_rp[v_rp], c_rp[v_rp]
    f0_path_err = np.abs(yv - pv0).mean(axis=1)
    corr_path_err = np.abs(yv - (pv0 + adjv)).mean(axis=1)
    n_v = int(v_rp.sum())
    cov_grid = {}
    for c in (0.1, 0.2, 0.3, 0.5):
        k = max(1, int(round(c * n_v)))
        top6 = np.zeros(n_v, dtype=bool)
        top6[np.argsort(s6)[-k:]] = True
        top7 = np.zeros(n_v, dtype=bool)
        top7[np.argsort(s7)[-k:]] = True
        err6 = np.where(top6, corr_path_err, f0_path_err)
        err7 = np.where(top7, corr_path_err, f0_path_err)
        # Positive means F7 better than F6
        cov_grid[f"{c:.1f}"] = {
            "n_selected": int(k),
            "swaps": int(np.sum(top6 != top7)),
            "mae_f0": round(float(f0_path_err.mean()), 4),
            "mae_f6": round(float(err6.mean()), 4),
            "mae_f7": round(float(err7.mean()), 4),
            "f6_minus_f7": _paired_bootstrap_ci(err6 - err7, cv, n_boot=2000, seed=seed),
        }

    return {
        "n_dev_valid": int(v_tr.sum()),
        "n_replay_valid": int(v_rp.sum()),
        "raw_lead_agreement_replay_mean": [round(float(np.nanmean(raw_rp[:, h])), 4) for h in range(4)],
        "decoy_lead_agreement_replay_mean": [round(float(np.nanmean(dec_rp[:, h])), 4) for h in range(4)],
        "excess_lead_agreement_replay_mean": [round(float(np.nanmean(raw_rp[:, h] - dec_rp[:, h])), 4) for h in range(4)],
        "mean_T_replay": round(float(np.mean(t_rp[v_rp])), 6),
        "coef_T_in_f7": round(float(f7.coef_[-1]), 6),
        "equal_coverage_f6_vs_f7": cov_grid,
    }


def _train_itf_seed(task: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread()
    seed = int(task["seed"])
    xv_tr, y_tr, w_tr = task["xv_tr"], task["y_tr"], task["w_tr"]
    xv_rp, y_rp, c_rp = task["xv_rp"], task["y_rp"], task["c_rp"]

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu = xv_tr.mean(axis=(0, 2), keepdims=True)
    sd = np.maximum(xv_tr.std(axis=(0, 2), keepdims=True), 1e-6)
    xs = (xv_tr - mu) / sd
    perm = rng.permutation(len(xs))
    nv = max(16, int(round(0.2 * len(xs))))
    vi, ti = perm[:nv], perm[nv:]

    xt = torch.tensor(xs[ti], dtype=torch.float32)
    yt = torch.tensor(y_tr[ti], dtype=torch.float32)
    wt = torch.tensor(w_tr[ti] / w_tr[ti].sum(), dtype=torch.float32)
    xv_v = torch.tensor(xs[vi], dtype=torch.float32)
    yv_v = torch.tensor(y_tr[vi], dtype=torch.float32)
    xr = torch.tensor((xv_rp - mu) / sd, dtype=torch.float32)

    m = comparators.CompactITransformer(n_vars=xv_tr.shape[1], window=WINDOW, out_dim=HORIZON, d_model=32, n_heads=2, n_layers=2, dropout=0.1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    best_v = float("inf")
    best_st = {k: v.detach().clone() for k, v in m.state_dict().items()}
    wait, ep_run = 0, 0
    for _ in range(80):
        m.train()
        order = rng.permutation(len(xt))
        for st in range(0, len(xt), 32):
            idx = order[st : st + 32]
            pr = m(xt[idx])
            row_l = torch.nn.functional.mse_loss(pr, yt[idx], reduction="none").mean(dim=1)
            loss = (row_l * (wt[idx] / wt[idx].sum())).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            vl = float(torch.abs(m(xv_v) - yv_v).mean().item())
        ep_run += 1
        if np.isfinite(vl) and vl < best_v - 1e-6:
            best_v = vl
            best_st = {k: v.detach().clone() for k, v in m.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 8:
                break
    m.load_state_dict(best_st, strict=True)
    m.eval()
    with torch.no_grad():
        pred = m(xr).cpu().numpy().astype(np.float64)
    return {"seed": seed, "epochs_run": ep_run, "pred": pred, **_eval_forecast_metrics(y_rp, pred, c_rp)}


def _run_track_x(df: pd.DataFrame, *, workers: int = 10) -> dict[str, Any]:
    """Track X multivariate complete-case roster: F0 (U) vs F0 (X) vs iTransformer (10 seeds)."""
    dev_u, dev_x, dev_yv, dev_c, dev_fu = [], [], [], [], []
    rep_u, rep_x, rep_yv, rep_c, rep_fu = [], [], [], [], []

    for country, grp in df.groupby("country", sort=True):
        g = grp.sort_values("quarter").reset_index(drop=True)
        qs = g["quarter"].to_numpy(dtype=np.int64)
        brks = g["brk"].to_numpy(dtype=np.int64)
        u_vals = g["une15"].to_numpy(dtype=np.float64)
        mat_all = g[list(TRACK_X_VARS)].to_numpy(dtype=np.float64)
        for oi in range(WINDOW - 1, len(g) - HORIZON):
            span = qs[oi - WINDOW + 1 : oi + HORIZON + 1]
            if len(span) != WINDOW + HORIZON or not np.all(np.diff(span) == 1):
                continue
            if np.any(brks[oi - WINDOW + 1 : oi + HORIZON + 1] > 0):
                continue
            mv = mat_all[oi - WINDOW + 1 : oi + 1].T  # [8 vars, W=8]
            fut = u_vals[oi + 1 : oi + 1 + HORIZON]
            if not np.isfinite(mv).all() or not np.isfinite(fut).all():
                continue
            ang = 2.0 * np.pi * int(qs[oi] % 4) / 4.0
            fu = np.concatenate([u_vals[oi - WINDOW + 1 : oi + 1], [np.sin(ang), np.cos(ang)]])
            fx = np.concatenate([mv.reshape(-1), [np.sin(ang), np.cos(ang)]])
            tgt = fut - u_vals[oi]
            if int(qs[oi + HORIZON]) <= Q_DEV_END:
                dev_u.append(fu); dev_x.append(fx); dev_yv.append(tgt); dev_c.append(str(country)); dev_fu.append(mv)
            elif int(qs[oi]) >= Q_REPLAY_START and int(qs[oi + HORIZON]) <= Q_REPLAY_END:
                rep_u.append(fu); rep_x.append(fx); rep_yv.append(tgt); rep_c.append(str(country)); rep_fu.append(mv)

    xu_tr, xu_rp = np.asarray(dev_u), np.asarray(rep_u)
    xx_tr, xx_rp = np.asarray(dev_x), np.asarray(rep_x)
    xv_tr, xv_rp = np.asarray(dev_fu), np.asarray(rep_fu)
    y_tr, y_rp = np.asarray(dev_yv), np.asarray(rep_yv)
    c_tr, c_rp = np.asarray(dev_c), np.asarray(rep_c)
    w_tr = _country_balanced_weights(c_tr)

    f0_u = forecasting.predict_ridge(forecasting.fit_f0_direct_ridge(xu_tr, y_tr, w_tr, alpha_rid=0.01), xu_rp)
    f0_x = forecasting.predict_ridge(forecasting.fit_f0_direct_ridge(xx_tr, y_tr, w_tr, alpha_rid=1.0), xx_rp)

    tasks = [{"seed": s, "xv_tr": xv_tr, "y_tr": y_tr, "w_tr": w_tr, "xv_rp": xv_rp, "y_rp": y_rp, "c_rp": c_rp} for s in SEEDS_10]
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_train_itf_seed, tasks))

    pms = [r["path_mae_cb"] for r in rows]
    h1s = [r["mae_h1_cb"] for r in rows]
    h4s = [r["mae_h4_cb"] for r in rows]
    ens = np.mean([r["pred"] for r in rows], axis=0)

    return {
        "n_vars": len(TRACK_X_VARS),
        "vars": list(TRACK_X_VARS),
        "n_dev_origins": len(y_tr),
        "n_replay_origins": len(y_rp),
        "n_replay_economies": int(len(np.unique(c_rp))),
        "F0_TrackU_on_X_roster": _eval_forecast_metrics(y_rp, f0_u, c_rp),
        "F0_TrackX_Ridge": _eval_forecast_metrics(y_rp, f0_x, c_rp),
        "iTransformer_10seeds": {
            "path_mae_cb_mean": round(float(np.mean(pms)), 4),
            "path_mae_cb_sd": round(float(np.std(pms, ddof=1)), 4),
            "mae_h1_cb_mean": round(float(np.mean(h1s)), 4),
            "mae_h4_cb_mean": round(float(np.mean(h4s)), 4),
            "mean_epochs": round(float(np.mean([r["epochs_run"] for r in rows])), 1),
            "seed_ensemble": _eval_forecast_metrics(y_rp, ens, c_rp),
        },
        "iTransformer_ens_minus_F0U": _paired_bootstrap_ci(
            np.abs(y_rp - ens).mean(axis=1) - np.abs(y_rp - f0_u).mean(axis=1), c_rp, n_boot=4999
        ),
    }


def _four_group_cluster_profile(df: pd.DataFrame, *, seed: int = 1701) -> dict[str, Any]:
    """Descriptive between-cluster variance share (eta^2) for the 4 labor-indicator groups across K=3."""
    rows = []
    for country, grp in df[df["quarter"] <= Q_DEV_END].groupby("country", sort=True):
        g = grp.sort_values("quarter").reset_index(drop=True)
        qs = g["quarter"].to_numpy(dtype=np.int64)
        vals = g["une15"].to_numpy(dtype=np.float64)
        brks = g["brk"].to_numpy(dtype=np.int64)
        for ei in range(15, len(g), 2):
            span = qs[ei - 15 : ei + 1]
            if len(span) != 16 or not np.all(np.diff(span) == 1) or np.any(brks[ei - 15 : ei + 1] > 0):
                continue
            adj = vals[ei - 7 : ei + 1] - vals[ei - 15 : ei - 7]
            c = adj - adj.mean()
            nrm = float(np.linalg.norm(c))
            if not np.isfinite(nrm) or nrm <= MIN_INTENSITY:
                continue
            gmeans = {}
            for gn, cols in GROUPS_4.items():
                mat = g.loc[ei - 7 : ei, list(cols)].to_numpy(dtype=np.float64)
                gmeans[gn] = mat.mean(axis=0) if np.isfinite(mat).all() else None
            rows.append({"country": str(country), "shape": c / nrm, "gmeans": gmeans})

    sh = np.stack([r["shape"] for r in rows])
    cs = np.array([r["country"] for r in rows])
    med = prototypes.fit_observed(sh, cs, 3, seed=seed, starts=10)
    labs, _ = prototypes.assign(sh, med)

    profile: dict[str, Any] = {}
    for gn in GROUPS_4:
        idx = [i for i, r in enumerate(rows) if r["gmeans"][gn] is not None]
        if len(idx) < 10:
            profile[gn] = {"n": len(idx), "eta2_between": None}
            continue
        x = np.stack([rows[i]["gmeans"][gn] for i in idx])
        x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-6)
        ll = labs[idx]
        mu_all = x.mean(axis=0)
        ss_tot = float(np.sum((x - mu_all) ** 2))
        ss_bet = sum(float(np.sum(ll == k) * np.sum((x[ll == k].mean(axis=0) - mu_all) ** 2)) for k in range(3) if np.any(ll == k))
        profile[gn] = {
            "n_episodes": len(idx),
            "n_economies": len({rows[i]["country"] for i in idx}),
            "cluster_counts": [int(np.sum(ll == k)) for k in range(3)],
            "eta2_between_cluster": round(ss_bet / ss_tot, 4) if ss_tot > 0 else None,
        }
    return {"k": 3, "n_dev_episodes": len(rows), "groups": profile}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Real ILOSTAT E5g + simultaneous bands + Track X iTransformer + 4-group profile.")
    parser.add_argument("--panel", type=Path, default=Path("../../.papersmith/cache/oe1-r05/ilostat/panel.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args(argv)

    _set_single_thread()
    t0 = time.perf_counter()
    p = args.panel.resolve()
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise ValueError(f"SHA mismatch: {sha}")
    df = pd.read_csv(p)
    dev_o, rep_o = _extract_e5_origins(df)

    out = {
        "protocol_context": "FG-TPL r09/v10 real ILOSTAT E5g + simultaneous H=1..4 bands + Track X iTransformer (10 seeds) + 4-group profile",
        "proposal_sha256": R09_SHA256,
        "protocol_sha256": V10_SHA256,
        "panel_sha256": sha,
        "simultaneous_bands_h1_to_h4": _simultaneous_bands(dev_o, rep_o),
        "e5g_f6_vs_f7_alignment": _run_e5g(dev_o, rep_o),
        "track_x_itransformer_10seeds": _run_track_x(df, workers=args.workers),
        "four_group_between_cluster_profile": _four_group_cluster_profile(df),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    od = args.output_dir.resolve()
    od.mkdir(parents=True, exist_ok=True)
    (od / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
