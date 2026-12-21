"""ONE-SHOT frozen held-out `shift` evaluation (r09 Eqs. 40-42 / v10 H1b & H1c).

AUTHORIZED BY OPERATOR (2026-12-21).
Strict zero-tuning / zero-leakage protocol:
- Trains encoders, medoids (K=4), donor bank, edit scales, and ALL decision thresholds
  STRICTLY on `discrete` (`role="development"`).
- Evaluates zero-shot on unseen held-out `shift` panels (`role="heldout"`, delayed second shock
  and sign-flipped factor loadings after the halfway regime boundary).
- NEVER fits, selects, or calibrates any parameter on `shift`.
- Uses identical disjoint `phase_rng` streams and paired draws for binary flip `F_i` and
  continuous margin drop `Delta M_i` (`identity` + `MaskedTransformer`, full-refit `B_i`).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from FG_TPL import evaluation, interventions, policies, prototypes, simulation
from FG_TPL.margin_faithfulness import b7_margin_decision, null_quantile_threshold
from FG_TPL_Benchmark.e3_campaign import _fit_transformer_es, _full_refit_b, _set_single_thread
from FG_TPL_Benchmark.e3_concept import _donor_pool, _encode_batch, _make_edit_scales
from FG_TPL_Benchmark.e3_margin_drop import (
    COVERAGES,
    _extract_event_aligned,
    _matched_coverage_curves,
    _paired_assay_episode,
)

R09_SHA256 = "d7e7774ad273e3dfe143bdd7fa7ea49e6b6ca310c36bec872c7617d7e1796813"
V10_SHA256 = "30ac48a23593cfc1e2a2f5424ed50bc235c3c51c31a1a960292ece577d09fb28"
SEEDS = (1701, 1702, 1703, 1704, 1705)


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return None
    return float(spearmanr(a[m], b[m]).statistic)


def _mf(vals: list[float | None], floor: float) -> float:
    arr = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return max(floor, float(np.median(arr))) if arr else floor


def _run_seed(task: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread()
    import torch

    seed = int(task["seed"])
    n_refits = int(task["n_refits"])
    valid_draws = int(task["valid_draws"])
    max_attempts = int(task["max_attempts"])
    caliper = float(task["caliper"])
    t0 = time.perf_counter()

    # 1) Development discrete train (20 panels) & calib (10 panels) — NO shift seen!
    rep_off = (seed - 1701) * 40
    tr_eps, ca_eps = [], []
    for rep in range(30):
        p = simulation.simulate_panel(
            "discrete", seed=2711, countries=8, quarters=40, replicate=rep_off + rep, role="development"
        )
        eps = _extract_event_aligned(p, replicate=rep_off + rep)
        (tr_eps if rep < 20 else ca_eps).extend(eps)

    # 2) Held-out shift evaluation (20 unseen panels, disjoint simulation seed 8711, role="heldout")
    sh_off = (seed - 1701) * 20
    sh_eps = []
    for rep in range(20):
        p = simulation.simulate_panel(
            "shift", seed=8711, countries=8, quarters=40, replicate=sh_off + rep, role="heldout"
        )
        sh_eps.extend(_extract_event_aligned(p, replicate=sh_off + rep))

    donors = _donor_pool(tr_eps)
    scales = _make_edit_scales(tr_eps, caliper=caliper)
    budget = interventions.EditBudget(valid=valid_draws, attempts=max_attempts)
    tr_c = np.array([e["country"] for e in tr_eps])
    tr_s = np.stack([e["shape"] for e in tr_eps])
    ca_s = np.stack([e["shape"] for e in ca_eps])
    sh_s = np.stack([e["shape"] for e in sh_eps])

    arms = (
        "B4",
        "B5",
        "B5_M",
        "B7_flip",
        "B7_flip_and_B5",
        "B7_margin_dev",
        "B7_margin_dev+B5",
        "B7_margin_dev+B5_M",
        "null_placebo_a0.10+B5_M",
        "placebo_flip",
        "placebo_margin",
    )

    rep_out: dict[str, Any] = {}
    for rk in ("identity", "transformer"):
        enc = None if rk == "identity" else _fit_transformer_es(tr_s, seed=seed, max_epochs=80, patience=8)[0]
        tr_f = _encode_batch(enc, tr_s, kind=rk)
        ca_f = _encode_batch(enc, ca_s, kind=rk)
        sh_f = _encode_batch(enc, sh_s, kind=rk)

        med = prototypes.fit_observed(tr_f, tr_c, 4, seed=seed, starts=10)
        med_cls = np.array([tr_eps[int(i)]["label"] for i in med.indices])

        ca_b, ca_ok, _ = _full_refit_b(
            tr_s, tr_c, enc, med, ca_s, kind=rk, n_refits=n_refits, max_epochs=80, patience=8, seed=4711 + seed
        )
        sh_b, sh_ok, _ = _full_refit_b(
            tr_s, tr_c, enc, med, sh_s, kind=rk, n_refits=n_refits, max_epochs=80, patience=8, seed=4712 + seed
        )

        def _collect(eps, feats, stab, e_seed):
            labs, mars = prototypes.assign(feats, med)
            rows = []
            for idx, ep in enumerate(eps):
                res = _paired_assay_episode(
                    ep, encoder_model=enc, kind=rk, med_vectors=med.vectors,
                    incumbent=int(labs[idx]), orig_margin=float(mars[idx]),
                    donors=donors, scales=scales, budget=budget, edit_seed=e_seed,
                )
                rows.append({
                    "true_class": ep["label"],
                    "assigned": int(labs[idx]),
                    "margin": float(mars[idx]),
                    "stability": float(stab[idx]) if np.isfinite(stab[idx]) else None,
                    **res,
                })
            return rows

        # Calibrate ALL thresholds strictly on dev calib (ca_rows)
        ca_rows = _collect(ca_eps, ca_f, ca_b, 3711 + seed)
        tau_m = _mf([r["margin"] for r in ca_rows], 0.05)
        tau_b = _mf([r["stability"] for r in ca_rows], 0.05)
        tau_f = _mf([r["fid_flip"] for r in ca_rows], 0.05)
        tau_rf = _mf([None if r["gen_flip"] is None else 1.0 - r["gen_flip"] for r in ca_rows], 0.05)
        tau_dm = _mf([r["fid_mdrop"] for r in ca_rows], 1e-4)
        tau_rm = _mf([None if r["gen_mdrop"] is None else 1.0 - r["gen_mdrop"] for r in ca_rows], 1e-4)
        plc_ca = np.array([r["plc_mdrop"] for r in ca_rows if r["plc_mdrop"] is not None and np.isfinite(r["plc_mdrop"])])
        tau_dm_plc10 = null_quantile_threshold(plc_ca, alpha_gate=0.10, min_floor=1e-4)

        # Evaluate frozen rules zero-shot on held-out shift
        sh_rows = _collect(sh_eps, sh_f, sh_b, 6721 + seed)
        true_cls = np.array([r["true_class"] for r in sh_rows])
        assigned = np.array([r["assigned"] for r in sh_rows])
        losses = evaluation.mismatch(true_cls, assigned, med_cls, data_kind="synthetic").astype(np.float64)

        def _ok(v):
            return v is not None and np.isfinite(v)

        def _joint(pairs):
            if not all(_ok(v) for v, _ in pairs):
                return (None, False)
            return (float(min(float(v) / c for v, c in pairs)), bool(all(float(v) >= c for v, c in pairs)))

        def _single(v, cut):
            return (None, False) if not _ok(v) else (float(v), bool(float(v) >= cut))

        scored = []
        for r in sh_rows:
            base = [(r["margin"], tau_m), (r["stability"], tau_b)]
            rf = None if not _ok(r["gen_flip"]) else 1.0 - float(r["gen_flip"])
            rm = None if not _ok(r["gen_mdrop"]) else 1.0 - float(r["gen_mdrop"])
            scored.append({
                "B4": _joint(base),
                "B5": _single(rf, tau_rf),
                "B5_M": _single(rm, tau_rm),
                "B7_flip": _joint([*base, (r["fid_flip"], tau_f)]),
                "B7_flip_and_B5": _joint([*base, (r["fid_flip"], tau_f), (rf, tau_rf)]),
                "B7_margin_dev": _joint([*base, (r["fid_mdrop"], tau_dm)]),
                "B7_margin_dev+B5": _joint([*base, (r["fid_mdrop"], tau_dm), (rf, tau_rf)]),
                "B7_margin_dev+B5_M": _joint([*base, (r["fid_mdrop"], tau_dm), (rm, tau_rm)]),
                "null_placebo_a0.10+B5_M": _joint([*base, (r["fid_mdrop"], tau_dm_plc10), (rm, tau_rm)]),
                "placebo_flip": _joint([*base, (r["plc_flip"], tau_f)]),
                "placebo_margin": _joint([*base, (r["plc_mdrop"], tau_dm)]),
            })

        n_common, curves = _matched_coverage_curves(scored, losses, arms)

        def _arr(key):
            return np.array([np.nan if r[key] is None else float(r[key]) for r in sh_rows], dtype=np.float64)

        af, apf, am, apm = _arr("aud_flip"), _arr("aud_plc_flip"), _arr("aud_mdrop"), _arr("aud_plc_mdrop")
        ff, fm, mar = _arr("fid_flip"), _arr("fid_mdrop"), _arr("margin")
        mf_ok = np.isfinite(af) & np.isfinite(apf)
        mm_ok = np.isfinite(am) & np.isfinite(apm)

        rep_out[rk] = {
            "n_train": len(tr_eps),
            "n_calib": len(ca_eps),
            "n_shift_eval": len(sh_rows),
            "n_common": int(n_common),
            "classes_covered": int(len(np.unique(med_cls))),
            "full_mismatch": float(losses.mean()),
            "thresholds_frozen_from_dev": {
                "margin": tau_m, "stability": tau_b, "fid_flip": tau_f, "res_flip": tau_rf,
                "fid_mdrop_dev": tau_dm, "fid_mdrop_plc_a10": tau_dm_plc10, "res_mdrop": tau_rm,
            },
            "h1b_flip": {
                "n_auditable": int(mf_ok.sum()),
                "f_pop": float(af[mf_ok].mean()) if mf_ok.any() else None,
                "delta_f_xai": float((af[mf_ok] - apf[mf_ok]).mean()) if mf_ok.any() else None,
            },
            "h1b_margin": {
                "n_auditable": int(mm_ok.sum()),
                "f_pop": float(am[mm_ok].mean()) if mm_ok.any() else None,
                "delta_f_xai": float((am[mm_ok] - apm[mm_ok]).mean()) if mm_ok.any() else None,
            },
            "diagnostics": {
                "frac_flip_zero": float(np.mean(ff[np.isfinite(ff)] == 0.0)) if np.isfinite(ff).any() else None,
                "frac_mdrop_pos": float(np.mean(fm[np.isfinite(fm)] > 0.0)) if np.isfinite(fm).any() else None,
                "spearman_flip_vs_margin": _safe_spearman(ff, mar),
                "spearman_mdrop_vs_margin": _safe_spearman(fm, mar),
                "spearman_flip_vs_error": _safe_spearman(ff, losses),
                "spearman_mdrop_vs_error": _safe_spearman(fm, losses),
            },
            "native_coverage": {a: float(np.mean([s[a][1] for s in scored])) for a in arms},
            "native_risk": {
                a: (float(losses[np.array([s[a][1] for s in scored], dtype=bool)].mean()) if any(s[a][1] for s in scored) else None)
                for a in arms
            },
            "matched_curve": curves,
            "refits_ok": {"calib": int(ca_ok), "shift": int(sh_ok)},
        }

    return {"seed": seed, "elapsed_seconds": round(time.perf_counter() - t0, 3), "representations": rep_out}


def _ms(vals: list[float | None]) -> dict[str, float | int | None]:
    arr = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not arr:
        return {"n": 0, "mean": None, "sd": None}
    return {"n": len(arr), "mean": float(np.mean(arr)), "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ONE-SHOT frozen held-out shift evaluation.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--n-refits", type=int, default=30)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    tasks = [{"seed": s, "n_refits": args.n_refits, "valid_draws": 64, "max_attempts": 512, "caliper": 0.50} for s in SEEDS]
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        shards = list(ex.map(_run_seed, tasks))

    summary: dict[str, Any] = {}
    for rk in ("identity", "transformer"):
        rows = [sh["representations"][rk] for sh in shards]
        arms = tuple(rows[0]["native_coverage"].keys())
        # Mean risk gain over 7-point coverage grid: R_ctrl - R_arm
        gains = {}
        for arm in ("B7_flip", "B7_margin_dev", "B7_margin_dev+B5_M", "null_placebo_a0.10+B5_M"):
            gains[arm] = {}
            for ctrl in ("B4", "B5", "placebo_flip", "placebo_margin"):
                seed_g = []
                for r in rows:
                    diffs = [
                        r["matched_curve"][f"{c:.1f}"][ctrl] - r["matched_curve"][f"{c:.1f}"][arm]
                        for c in COVERAGES
                        if r["matched_curve"][f"{c:.1f}"][ctrl] is not None and r["matched_curve"][f"{c:.1f}"][arm] is not None
                    ]
                    if len(diffs) == len(COVERAGES):
                        seed_g.append(float(np.mean(diffs)))
                gains[arm][f"vs_{ctrl}"] = _ms(seed_g)

        summary[rk] = {
            "n_shift_eval_mean": _ms([r["n_shift_eval"] for r in rows]),
            "n_common_mean": _ms([r["n_common"] for r in rows]),
            "classes_covered": _ms([r["classes_covered"] for r in rows]),
            "full_mismatch": _ms([r["full_mismatch"] for r in rows]),
            "h1b_flip": {
                "f_pop": _ms([r["h1b_flip"]["f_pop"] for r in rows]),
                "delta_f_xai": _ms([r["h1b_flip"]["delta_f_xai"] for r in rows]),
            },
            "h1b_margin": {
                "f_pop": _ms([r["h1b_margin"]["f_pop"] for r in rows]),
                "delta_f_xai": _ms([r["h1b_margin"]["delta_f_xai"] for r in rows]),
            },
            "diagnostics": {k: _ms([r["diagnostics"][k] for r in rows]) for k in rows[0]["diagnostics"].keys()},
            "native_coverage": {a: _ms([r["native_coverage"][a] for r in rows]) for a in arms},
            "native_risk": {a: _ms([r["native_risk"][a] for r in rows]) for a in arms},
            "matched_curve": {
                f"{c:.1f}": {a: _ms([r["matched_curve"][f"{c:.1f}"][a] for r in rows]) for a in arms}
                for c in COVERAGES
            },
            "mean_risk_gain_Rctrl_minus_Rarm": gains,
        }

    out = {
        "protocol_context": "FG-TPL r09/v10 AUTHORIZED ONE-SHOT HELD-OUT SHIFT EVALUATION (zero tuning on shift)",
        "proposal_sha256": R09_SHA256,
        "protocol_sha256": V10_SHA256,
        "seeds": list(SEEDS),
        "n_refits": args.n_refits,
        "edit_budget": {"valid": 64, "attempts": 512, "caliper_sd": 0.50},
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "summary": summary,
    }
    od = args.output_dir.resolve()
    od.mkdir(parents=True, exist_ok=True)
    (od / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
