"""Cross-subpopulation E3 robustness check inside `oe1-ilostat-quarterly` (CC BY 4.0).

Tests whether the zero-flip certainty paradox and the continuous margin-drop remedy
(`B7_margin_dev+B5_M`, `null_placebo_a0.10+B5_M`) vs binary `B7_flip+B5`, `B9`, and `B10`
replicate across distinct unemployment subpopulations with different volatilities:
- `une15`   : headline unemployment (15+)
- `une1524` : youth unemployment (15-24, higher volatility)
- `une25`   : adult unemployment (25+, lower volatility)

Strict pre-pandemic split (`train <= 2016Q4`, `calib = 2017Q1-2019Q4`, `replay = 2023Q1-2025Q4`).
ZERO Eurostat breaks, ZERO PSANH/OE2, ZERO sealed `shift`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from FG_TPL import interventions, prototypes
from FG_TPL.margin_faithfulness import null_quantile_threshold
from FG_TPL_Benchmark.e3_campaign import _fit_transformer_es, _full_refit_b, _set_single_thread
from FG_TPL_Benchmark.e3_concept import MIN_INTENSITY, WINDOW, _encode_batch, _inner_select_k, _make_edit_scales
from FG_TPL_Benchmark.e3_shift_25_b9_b10 import _mf, assay_episode_with_b9_b10, fit_surrogate
from FG_TPL_Benchmark.real_ilostat_poc import EXPECTED_SHA256, Q_REPLAY_END, Q_REPLAY_START, _safe_spearman
from FG_TPL_Benchmark.real_ilostat_prepand_b9_b10 import Q_CA_END_PP, Q_CA_START_PP, Q_TR_END_PP


def _extract_col_w8(df: pd.DataFrame, col: str, *, stride: int = 2) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for country, grp in df.groupby("country", sort=True):
        g = grp.sort_values("quarter").reset_index(drop=True)
        group_name = str(g["group"].iloc[0])
        qs = g["quarter"].to_numpy(dtype=np.int64)
        vals = g[col].to_numpy(dtype=np.float64)
        brks = g["brk"].to_numpy(dtype=np.int64)
        for end_i in range(15, len(g)):
            if stride > 1 and end_i % stride != (len(g) - 1) % stride:
                continue
            full_q = qs[end_i - 2 * WINDOW + 1 : end_i + 1]
            if len(full_q) != 2 * WINDOW or not np.all(np.diff(full_q) == 1):
                continue
            if np.any(brks[end_i - 2 * WINDOW + 1 : end_i + 1] > 0):
                continue
            cur = vals[end_i - WINDOW + 1 : end_i + 1]
            prev = vals[end_i - 2 * WINDOW + 1 : end_i - WINDOW + 1]
            if not np.isfinite(cur).all() or not np.isfinite(prev).all():
                continue
            adj = cur - prev
            centered = adj - adj.mean()
            intensity = float(np.linalg.norm(centered))
            if not np.isfinite(intensity) or intensity <= MIN_INTENSITY:
                continue
            rows.append({
                "country": str(country),
                "group": group_name,
                "start": int(qs[end_i - WINDOW + 1]),
                "end": int(qs[end_i]),
                "replicate": int(qs[end_i] // 16),
                "raw": adj.astype(np.float64),
                "intensity": intensity,
                "shape": (centered / intensity).astype(np.float64),
                "key": f"{col}:{country}:{int(qs[end_i])}",
            })
    return rows


def _run_one(task: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread()
    col = str(task["col"])
    rk = str(task["rep"])
    seed = int(task["seed"])
    df = pd.read_csv(task["panel_path"])

    dev_s2 = _extract_col_w8(df, col, stride=2)
    tr_eps = [e for e in dev_s2 if e["end"] <= Q_TR_END_PP]
    ca_eps = [e for e in dev_s2 if Q_CA_START_PP <= e["end"] <= Q_CA_END_PP]
    rep_s1 = _extract_col_w8(df, col, stride=1)
    rep_eps = [e for e in rep_s1 if Q_REPLAY_START <= e["end"] <= Q_REPLAY_END]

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

    ca_b, _, _ = _full_refit_b(tr_s, tr_c, enc, med, ca_s, kind=rk, n_refits=30, max_epochs=80, patience=8, seed=4711 + seed)
    rep_b, _, _ = _full_refit_b(tr_s, tr_c, enc, med, rep_s, kind=rk, n_refits=30, max_epochs=80, patience=8, seed=4712 + seed)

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
            rows.append({"margin": float(mars[idx]), "stability": float(stab[idx]) if np.isfinite(stab[idx]) else None, **res})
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
    plc_ca = np.array([r["plc_mdrop"] for r in ca_rows if r["plc_mdrop"] is not None and np.isfinite(r["plc_mdrop"])])
    tau_dm_plc10 = null_quantile_threshold(plc_ca, alpha_gate=0.10, min_floor=1e-4)

    def _ok(v): return v is not None and np.isfinite(v)
    def _acc(pairs): return all(_ok(v) and float(v) >= c for v, c in pairs)

    cov = {
        "B4": float(np.mean([_acc([(r["margin"], tau_m), (r["stability"], tau_b)]) for r in rp_rows])),
        "B7_flip_and_B5": float(np.mean([_acc([(r["margin"], tau_m), (r["stability"], tau_b), (r["fid_flip"], tau_f), (None if not _ok(r["gen_flip"]) else 1.0 - r["gen_flip"], tau_rf)]) for r in rp_rows])),
        "B9_flip": float(np.mean([_acc([(r["margin"], tau_m), (r["stability"], tau_b), (r["fid_b9_flip"], tau_b9f)]) for r in rp_rows])),
        "B9_margin": float(np.mean([_acc([(r["margin"], tau_m), (r["stability"], tau_b), (r["fid_b9_mdrop"], tau_b9m)]) for r in rp_rows])),
        "B7_margin_dev": float(np.mean([_acc([(r["margin"], tau_m), (r["stability"], tau_b), (r["fid_mdrop"], tau_dm)]) for r in rp_rows])),
        "B7_margin_dev+B5_M": float(np.mean([_acc([(r["margin"], tau_m), (r["stability"], tau_b), (r["fid_mdrop"], tau_dm), (None if not _ok(r["gen_mdrop"]) else 1.0 - r["gen_mdrop"], tau_rm)]) for r in rp_rows])),
        "null_placebo_a0.10+B5_M": float(np.mean([_acc([(r["margin"], tau_m), (r["stability"], tau_b), (r["fid_mdrop"], tau_dm_plc10), (None if not _ok(r["gen_mdrop"]) else 1.0 - r["gen_mdrop"], tau_rm)]) for r in rp_rows])),
    }

    def _arr(k): return np.array([np.nan if r[k] is None else float(r[k]) for r in rp_rows], dtype=np.float64)
    af, apf, am, apm, ab9 = _arr("aud_flip"), _arr("aud_plc_flip"), _arr("aud_mdrop"), _arr("aud_plc_mdrop"), _arr("aud_b9_mdrop")
    ff, fm, mar = _arr("fid_flip"), _arr("fid_mdrop"), _arr("margin")
    mf_ok, mm_ok, mb9 = np.isfinite(af) & np.isfinite(apf), np.isfinite(am) & np.isfinite(apm), np.isfinite(ab9) & np.isfinite(apm)

    return {
        "col": col, "rep": rk, "selected_k": int(chosen_k),
        "n_train": len(tr_eps), "n_calib": len(ca_eps), "n_replay": len(rp_rows),
        "median_intensity_pp": round(float(np.median([e["intensity"] for e in rep_eps])), 4),
        "surrogate_acc": round(surr_acc, 4),
        "cf_found_rate": round(float(np.mean([bool(r["cf_found"]) for r in rp_rows])), 4),
        "frac_flip_zero": round(float(np.mean(ff[np.isfinite(ff)] == 0.0)), 4),
        "frac_mdrop_pos": round(float(np.mean(fm[np.isfinite(fm)] > 0.0)), 4),
        "rho_flip_margin": _safe_spearman(ff, mar),
        "rho_mdrop_margin": _safe_spearman(fm, mar),
        "h1b_delta_xai_flip": round(float((af[mf_ok] - apf[mf_ok]).mean()), 4) if mf_ok.any() else None,
        "h1b_delta_xai_mdrop": round(float((am[mm_ok] - apm[mm_ok]).mean()), 4) if mm_ok.any() else None,
        "h1b_delta_xai_b9_mdrop": round(float((ab9[mb9] - apm[mb9]).mean()), 4) if mb9.any() else None,
        "native_coverage": {k: round(v, 4) for k, v in cov.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, default=Path("../../.papersmith/cache/oe1-r05/ilostat/panel.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    p = args.panel.resolve()
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise ValueError(f"SHA mismatch: {sha}")

    tasks = [
        {"panel_path": str(p), "col": col, "rep": rk, "seed": 1701}
        for col in ("une15", "une1524", "une25")
        for rk in ("identity", "transformer")
    ]
    with cf.ProcessPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(_run_one, tasks))

    out = {
        "protocol_context": "FG-TPL r09/v10 cross-subpopulation E3 robustness (une15, une1524 youth, une25 adult; pre-pandemic calib)",
        "panel_sha256": sha,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "results": results,
    }
    od = args.output_dir.resolve()
    od.mkdir(parents=True, exist_ok=True)
    (od / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
