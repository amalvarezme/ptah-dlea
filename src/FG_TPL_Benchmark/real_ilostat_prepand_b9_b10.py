"""Q1 upgrade: real ILOSTAT pre-pandemic calibration (2017Q1-2019Q4) with B9, B10 & 5-seed Transformer.

Strictly on `oe1-ilostat-quarterly` (CC BY 4.0, SHA-256 verified):
- ZERO Eurostat, ZERO PSANH/OE2, ZERO pandemic rows in `train` (<= 2016Q4) or `calib` (2017Q1-2019Q4)!
- Evaluates on `2023Q1-2025Q4` historical replay (`stride=1`, ~255 episodes, 212 E5 origins).
- Evaluates B7_flip+B5, B7_margin_dev, B7_margin_dev+B5_M, null_placebo_a0.10+B5_M,
  B9_flip, B9_margin (frozen surrogate), and B10 (shortest CF distance, censored explicitly).
- Runs 5 stochastic seeds (1701..1705) for MaskedTransformer (identity is deterministic) and
  evaluates F5_margin vs F0 under strict pre-pandemic gate calibration.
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

from FG_TPL import forecasting, interventions, prototypes
from FG_TPL.margin_faithfulness import null_quantile_threshold
from FG_TPL_Benchmark.e3_campaign import _fit_transformer_es, _full_refit_b, _set_single_thread
from FG_TPL_Benchmark.e3_concept import _encode_batch, _inner_select_k, _make_edit_scales
from FG_TPL_Benchmark.e3_shift_25_b9_b10 import _mf, assay_episode_with_b9_b10, fit_surrogate
from FG_TPL_Benchmark.real_ilostat_poc import (
    EXPECTED_SHA256,
    MIN_INTENSITY,
    Q_REPLAY_END,
    Q_REPLAY_START,
    _country_balanced_weights,
    _eval_forecast_metrics,
    _extract_e5_origins,
    _extract_w8_episodes,
    _paired_bootstrap_ci,
)

Q_TR_END_PP = 8067     # 2016Q4 (strictly pre-pandemic)
Q_CA_START_PP = 8068   # 2017Q1
Q_CA_END_PP = 8079     # 2019Q4 (strictly pre-pandemic!)
TR_SEEDS = (1701, 1702, 1703, 1704, 1705)


def margin_stability_decision(*, margin, stability, tau_m, tau_b) -> tuple[bool, float | None]:
    """Decision and min-ratio score of the margin + stability rule (B4). A missing quantity is a refusal."""
    if any(v is None or not np.isfinite(v) for v in (margin, stability)):
        return False, None
    return bool(margin >= tau_m and stability >= tau_b), float(min(margin / tau_m, stability / tau_b))


def _run_rep(task: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread()
    rk = str(task["rep"])
    seed = int(task["seed"])
    tr_eps = task["tr_eps"]
    ca_eps = task["ca_eps"]
    rep_eps = task["rep_eps"]
    n_refits = int(task["n_refits"])

    tr_s = np.stack([e["shape"] for e in tr_eps])
    ca_s = np.stack([e["shape"] for e in ca_eps])
    rep_s = np.stack([e["shape"] for e in rep_eps])
    tr_c = np.array([e["country"] for e in tr_eps])

    donors = [
        interventions.HistoricalWindow(
            values=tuple(float(v) for v in e["raw"]), start_quarter=e["start"], available_at=e["end"], break_free=True
        )
        for e in tr_eps
    ]
    scales = _make_edit_scales(tr_eps, caliper=0.50)
    budget = interventions.EditBudget(valid=64, attempts=512)

    enc = None if rk == "identity" else _fit_transformer_es(tr_s, seed=seed, max_epochs=80, patience=8)[0]
    tr_f = _encode_batch(enc, tr_s, kind=rk)
    ca_f = _encode_batch(enc, ca_s, kind=rk)
    rep_f = _encode_batch(enc, rep_s, kind=rk)

    chosen_k, _ = _inner_select_k(tr_eps, tr_f, tr_s, tr_c, n_refits=3, seed=seed + 3000)
    med = prototypes.fit_observed(tr_f, tr_c, chosen_k, seed=seed, starts=10)
    tr_lab, _ = prototypes.assign(tr_f, med)
    rep_lab, _ = prototypes.assign(rep_f, med)
    surr_sc, surr_clf = fit_surrogate(tr_s, tr_lab, seed=seed)
    surr_acc = float(np.mean(surr_clf.predict(surr_sc.transform(rep_s)) == rep_lab))

    ca_b, _, _ = _full_refit_b(tr_s, tr_c, enc, med, ca_s, kind=rk, n_refits=n_refits, max_epochs=80, patience=8, seed=4711 + seed)
    rep_b, _, _ = _full_refit_b(tr_s, tr_c, enc, med, rep_s, kind=rk, n_refits=n_refits, max_epochs=80, patience=8, seed=4712 + seed)

    def _collect(eps, feats, stab, e_seed):
        labs, mars = prototypes.assign(feats, med)
        rows = []
        for idx, ep in enumerate(eps):
            res = assay_episode_with_b9_b10(
                ep, encoder_model=enc, kind=rk, med_vectors=med.vectors,
                incumbent=int(labs[idx]), orig_margin=float(mars[idx]),
                surr_scaler=surr_sc, surr_clf=surr_clf,
                donors=donors, scales=scales, budget=budget, edit_seed=e_seed,
            )
            rows.append({"key": ep["key"], "margin": float(mars[idx]), "stability": float(stab[idx]) if np.isfinite(stab[idx]) else None, **res})
        return rows

    ca_rows = _collect(ca_eps, ca_f, ca_b, 3711 + seed)
    rp_rows = _collect(rep_eps, rep_f, rep_b, 3721 + seed)

    tau_m = _mf([r["margin"] for r in ca_rows], 0.05)
    tau_b = _mf([r["stability"] for r in ca_rows], 0.05)
    tau_f = _mf([r["fid_flip"] for r in ca_rows], 0.05)
    tau_rf = _mf([None if r["gen_flip"] is None else 1.0 - r["gen_flip"] for r in ca_rows], 0.05)
    tau_dm = _mf([r["fid_mdrop"] for r in ca_rows], 1e-4)
    tau_rm = _mf([None if r["gen_mdrop"] is None else 1.0 - r["gen_mdrop"] for r in ca_rows], 1e-4)
    tau_b9f = _mf([r["fid_b9_flip"] for r in ca_rows], 0.05)
    tau_b9m = _mf([r["fid_b9_mdrop"] for r in ca_rows], 1e-4)
    tau_cf = _mf([r["cf_dist"] for r in ca_rows], 0.05)
    plc_ca = np.array([r["plc_mdrop"] for r in ca_rows if r["plc_mdrop"] is not None and np.isfinite(r["plc_mdrop"])])
    tau_dm_plc10 = null_quantile_threshold(plc_ca, alpha_gate=0.10, min_floor=1e-4)

    def _ok(v): return v is not None and np.isfinite(v)
    def _acc_all(pairs): return all(_ok(v) and float(v) >= c for v, c in pairs)

    acc_map: dict[str, list[bool]] = {
        "B4": [], "B7_flip_and_B5": [], "B7_margin_dev": [], "B7_margin_dev+B5_M": [],
        "null_placebo_a0.10+B5_M": [], "B9_flip": [], "B9_margin": [], "B10_found_ge_tau": [],
    }
    for r in rp_rows:
        base = [(r["margin"], tau_m), (r["stability"], tau_b)]
        rf = None if not _ok(r["gen_flip"]) else 1.0 - float(r["gen_flip"])
        rm = None if not _ok(r["gen_mdrop"]) else 1.0 - float(r["gen_mdrop"])
        acc_map["B4"].append(_acc_all(base))
        acc_map["B7_flip_and_B5"].append(_acc_all([*base, (r["fid_flip"], tau_f), (rf, tau_rf)]))
        acc_map["B7_margin_dev"].append(_acc_all([*base, (r["fid_mdrop"], tau_dm)]))
        acc_map["B7_margin_dev+B5_M"].append(_acc_all([*base, (r["fid_mdrop"], tau_dm), (rm, tau_rm)]))
        acc_map["null_placebo_a0.10+B5_M"].append(_acc_all([*base, (r["fid_mdrop"], tau_dm_plc10), (rm, tau_rm)]))
        acc_map["B9_flip"].append(_acc_all([*base, (r["fid_b9_flip"], tau_b9f)]))
        acc_map["B9_margin"].append(_acc_all([*base, (r["fid_b9_mdrop"], tau_b9m)]))
        acc_map["B10_found_ge_tau"].append(bool(r["cf_found"] and _ok(r["cf_dist"]) and float(r["cf_dist"]) >= tau_cf))

    def _arr(key): return np.array([np.nan if r[key] is None else float(r[key]) for r in rp_rows], dtype=np.float64)
    af, apf, am, apm, ab9 = _arr("aud_flip"), _arr("aud_plc_flip"), _arr("aud_mdrop"), _arr("aud_plc_mdrop"), _arr("aud_b9_mdrop")
    ff, fm = _arr("fid_flip"), _arr("fid_mdrop")
    mf_ok, mm_ok, mb9 = np.isfinite(af) & np.isfinite(apf), np.isfinite(am) & np.isfinite(apm), np.isfinite(ab9) & np.isfinite(apm)

    return {
        "rep": rk, "seed": seed, "selected_k": int(chosen_k),
        "surrogate_acc_replay": round(surr_acc, 4),
        "cf_found_rate_replay": round(float(np.mean([bool(r["cf_found"]) for r in rp_rows])), 4),
        "frac_flip_zero": round(float(np.mean(ff[np.isfinite(ff)] == 0.0)), 4) if np.isfinite(ff).any() else None,
        "frac_mdrop_pos": round(float(np.mean(fm[np.isfinite(fm)] > 0.0)), 4) if np.isfinite(fm).any() else None,
        "h1b_delta_xai_flip": round(float((af[mf_ok] - apf[mf_ok]).mean()), 4) if mf_ok.any() else None,
        "h1b_delta_xai_mdrop": round(float((am[mm_ok] - apm[mm_ok]).mean()), 4) if mm_ok.any() else None,
        "h1b_delta_xai_b9_mdrop": round(float((ab9[mb9] - apm[mb9]).mean()), 4) if mb9.any() else None,
        "native_coverage": {k: round(float(np.mean(v)), 4) for k, v in acc_map.items()},
        "key_acc_margin": {rp_rows[i]["key"]: bool(acc_map["B7_margin_dev+B5_M"][i]) for i in range(len(rp_rows))},
        "key_acc_b4": {r["key"]: margin_stability_decision(margin=r["margin"], stability=r["stability"], tau_m=tau_m, tau_b=tau_b)[0]
                       for r in rp_rows},
        "key_score_b4": {r["key"]: margin_stability_decision(margin=r["margin"], stability=r["stability"], tau_m=tau_m, tau_b=tau_b)[1]
                         for r in rp_rows},
        "thresholds_b4": {"margin": float(tau_m), "stability": float(tau_b)},
    }


def _ms(vals):
    a = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not a: return {"n": 0, "mean": None, "sd": None}
    return {"n": len(a), "mean": round(float(np.mean(a)), 4), "sd": round(float(np.std(a, ddof=1)), 4) if len(a) > 1 else 0.0}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-pandemic real ILOSTAT E3 + B9/B10 + 5-seed Transformer.")
    parser.add_argument("--panel", type=Path, default=Path("../../.papersmith/cache/oe1-r05/ilostat/panel.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--n-refits", type=int, default=30)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    p = args.panel.resolve()
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise ValueError(f"SHA mismatch: {sha} != {EXPECTED_SHA256}")
    df = pd.read_csv(p)

    dev_s2 = _extract_w8_episodes(df, stride=2)
    tr_eps = [e for e in dev_s2 if e["end"] <= Q_TR_END_PP]
    ca_eps = [e for e in dev_s2 if Q_CA_START_PP <= e["end"] <= Q_CA_END_PP]
    rep_s1 = _extract_w8_episodes(df, stride=1)
    rep_eps = [e for e in rep_s1 if Q_REPLAY_START <= e["end"] <= Q_REPLAY_END]

    tasks = [{"rep": "identity", "seed": 1701, "tr_eps": tr_eps, "ca_eps": ca_eps, "rep_eps": rep_eps, "n_refits": args.n_refits}]
    for s in TR_SEEDS:
        tasks.append({"rep": "transformer", "seed": s, "tr_eps": tr_eps, "ca_eps": ca_eps, "rep_eps": rep_eps, "n_refits": args.n_refits})

    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_run_rep, tasks))

    id_res = results[0]
    tr_rows = results[1:]
    cov_keys = list(id_res["native_coverage"].keys())
    tr_summary = {
        "n_seeds": len(tr_rows),
        "surrogate_acc_replay": _ms([r["surrogate_acc_replay"] for r in tr_rows]),
        "cf_found_rate_replay": _ms([r["cf_found_rate_replay"] for r in tr_rows]),
        "frac_flip_zero": _ms([r["frac_flip_zero"] for r in tr_rows]),
        "frac_mdrop_pos": _ms([r["frac_mdrop_pos"] for r in tr_rows]),
        "h1b_delta_xai_flip": _ms([r["h1b_delta_xai_flip"] for r in tr_rows]),
        "h1b_delta_xai_mdrop": _ms([r["h1b_delta_xai_mdrop"] for r in tr_rows]),
        "h1b_delta_xai_b9_mdrop": _ms([r["h1b_delta_xai_b9_mdrop"] for r in tr_rows]),
        "native_coverage": {k: _ms([r["native_coverage"][k] for r in tr_rows]) for k in cov_keys},
    }

    # Check F5_margin vs F0 on 2023-2025 replay using STRICT pre-pandemic identity gate + pre-pandemic dev origins
    dev_o, rep_o = _extract_e5_origins(df)
    dev_pp = [o for o in dev_o if o["target_end_q"] <= Q_CA_END_PP]
    x_tr = np.stack([o["feat"] for o in dev_pp])
    y_tr = np.stack([o["target"] for o in dev_pp])
    c_tr = np.array([o["country"] for o in dev_pp])
    w_tr = _country_balanced_weights(c_tr)
    x_rp = np.stack([o["feat"] for o in rep_o])
    y_rp = np.stack([o["target"] for o in rep_o])
    c_rp = np.array([o["country"] for o in rep_o])

    fit_f0 = forecasting.fit_f0_direct_ridge(x_tr, y_tr, w_tr, alpha_rid=0.001)
    pred_f0 = forecasting.predict_ridge(fit_f0, x_rp)
    dev_err = y_tr - forecasting.predict_ridge(fit_f0, x_tr)
    dev_sh = np.stack([(o["hist"] - o["hist"].mean()) / max(float(np.linalg.norm(o["hist"] - o["hist"].mean())), MIN_INTENSITY) for o in dev_pp])

    lam = np.full(4, 0.25)
    f5_pred = pred_f0.copy()
    acc_flags = []
    for i, r in enumerate(rep_o):
        acc = bool(id_res["key_acc_margin"].get(f"{r['country']}:{r['origin_q']}", False))
        acc_flags.append(acc)
        if acc:
            sh = (r["hist"] - r["hist"].mean()) / max(float(np.linalg.norm(r["hist"] - r["hist"].mean())), MIN_INTENSITY)
            elig = c_tr != r["country"]
            d = np.linalg.norm(dev_sh[elig] - sh[None, :], axis=1)
            top = np.argsort(d)[:5]
            w = 1.0 / np.maximum(d[top], 1e-3)
            w /= w.sum()
            f5_pred[i] = pred_f0[i] + lam * (w @ dev_err[np.flatnonzero(elig)[top]])

    id_clean = {k: v for k, v in id_res.items() if k not in {"key_acc_margin", "key_acc_b4", "key_score_b4", "thresholds_b4"}}
    out = {
        "protocol_context": "FG-TPL r09/v10 Q1 UPGRADE: REAL ILOSTAT STRICT PRE-PANDEMIC (tr<=2016Q4, ca=2017Q1-2019Q4) + B9/B10 + 5-seed Transformer",
        "panel_sha256": sha,
        "splits": {"train_eps": len(tr_eps), "calib_eps_prepand": len(ca_eps), "replay_eps": len(rep_eps), "e5_dev_prepand": len(dev_pp), "e5_replay": len(rep_o)},
        "identity": id_clean,
        "transformer_5seeds": tr_summary,
        "f5_margin_prepand_replay": {
            "f0_metrics": _eval_forecast_metrics(y_rp, pred_f0, c_rp),
            "f5_margin_metrics": _eval_forecast_metrics(y_rp, f5_pred, c_rp),
            "use_rate": round(float(np.mean(acc_flags)), 4),
            "n_used": int(sum(acc_flags)),
            "f5_minus_f0_h1_pp": _paired_bootstrap_ci(np.abs(y_rp[:, 0] - f5_pred[:, 0]) - np.abs(y_rp[:, 0] - pred_f0[:, 0]), c_rp, n_boot=4999),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    od = args.output_dir.resolve()
    od.mkdir(parents=True, exist_ok=True)
    (od / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
