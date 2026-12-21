"""Bounded synthetic E3 full-refit B_i vs. conditional B_i^cond pilot (FG-TPL r08 / v08).

Tests the exact question left open by pilots v1-v3:
1. How closely does frozen-encoder bank-resampling stability (B_i^cond) track true
   end-to-end full-refit stability (B_i, refitting MaskedTransformer on each resample)?
2. Does B7+B5 keep suppressing false acceptances on N0/N1 nulls under full-refit B_i?

Strictly synthetic development data only (no real data, no sealed `shift` family).
Writes output only when invoked with `--execute --output <new-path>`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

from FG_TPL import encoders, evaluation, interventions, policies, prototypes, simulation
from FG_TPL_Benchmark.e3_concept import (
    BLOCK_LENGTH,
    WINDOW,
    _assignment_fn,
    _conditional_stability,
    _donor_pool,
    _encode_batch,
    _extract_episodes,
    _inner_select_k,
    _make_edit_scales,
    _score_split,
)


def _fit_transformer(shapes: np.ndarray, *, seed: int, max_epochs: int = 12, batch_size: int = 32):
    """Compact bounded MaskedTransformer fit on CPU for synthetic concept refits."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = encoders.build_encoder("transformer", WINDOW, seed=seed)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x_all = torch.tensor(np.asarray(shapes, dtype=np.float32), dtype=torch.float32)
    n = len(x_all)
    if n == 0:
        raise ValueError("empty training set for MaskedTransformer refit")

    loss_curve = []
    for _ in range(max_epochs):
        order = rng.permutation(n)
        ep_losses = []
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            xb = x_all[idx]
            # Hide one adjacent 2-quarter block per window during reconstruction
            vis = torch.ones_like(xb, dtype=torch.bool)
            starts = rng.integers(0, WINDOW - BLOCK_LENGTH + 1, size=len(idx))
            for r, st in enumerate(starts):
                vis[r, st : st + BLOCK_LENGTH] = False
            pred = model(xb, vis)
            if isinstance(pred, tuple):
                pred = pred[0]
            loss = encoders.hidden_reconstruction_loss(pred, xb, vis)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_losses.append(float(loss.detach().cpu().item()))
        loss_curve.append(float(np.mean(ep_losses)))
    model.eval()
    return model, loss_curve


def _full_refit_stability(
    train_shapes: np.ndarray,
    train_countries: np.ndarray,
    ref_model_enc,
    ref_med: prototypes.MedoidModel,
    eval_shapes: np.ndarray,
    *,
    kind: str,
    n_refits: int = 4,
    max_epochs: int = 12,
    seed: int = 4801,
) -> tuple[np.ndarray, list[float], list[float]]:
    """Compute true end-to-end B_i by refitting encoder + medoids on country resamples."""
    rng = np.random.default_rng(seed)
    tr_ref_f = _encode_batch(ref_model_enc, train_shapes, kind=kind)
    ev_ref_f = _encode_batch(ref_model_enc, eval_shapes, kind=kind)
    ref_tr_labels, _ = prototypes.assign(tr_ref_f, ref_med)
    ref_ev_labels, _ = prototypes.assign(ev_ref_f, ref_med)
    k = len(ref_med.indices)
    unique_c = np.unique(train_countries)

    agreements = []
    final_losses = []
    for b in range(n_refits):
        chosen = rng.choice(unique_c, size=len(unique_c), replace=True)
        idx = np.concatenate([np.where(train_countries == c)[0] for c in chosen])
        if len(idx) < k:
            continue
        if kind == "identity":
            enc_b = None
        else:
            enc_b, curve = _fit_transformer(train_shapes[idx], seed=seed + 100 * (b + 1), max_epochs=max_epochs)
            final_losses.append(curve[-1])

        tr_b_f = _encode_batch(enc_b, train_shapes[idx], kind=kind)
        tr_all_b_f = _encode_batch(enc_b, train_shapes, kind=kind)
        ev_b_f = _encode_batch(enc_b, eval_shapes, kind=kind)

        try:
            med_b = prototypes.fit_observed(tr_b_f, train_countries[idx], k, seed=seed + b, starts=4)
        except Exception:
            continue
        cand_tr_labels, _ = prototypes.assign(tr_all_b_f, med_b)
        perm = prototypes.align_labels(cand_tr_labels, ref_tr_labels, k)
        cand_ev_labels, _ = prototypes.assign(ev_b_f, med_b)
        aligned_ev = np.asarray(perm)[cand_ev_labels]
        agreements.append((aligned_ev == ref_ev_labels).astype(np.float64))

    if not agreements:
        return np.full(len(eval_shapes), np.nan), [], final_losses
    mean_b = np.mean(agreements, axis=0)
    per_refit_match = [float(np.mean(a)) for a in agreements]
    return mean_b, per_refit_match, final_losses


def _corr_pair(a: np.ndarray, b: np.ndarray) -> dict[str, float | None]:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3 or np.std(a[mask]) == 0 or np.std(b[mask]) == 0:
        return {"n": int(mask.sum()), "pearson": None, "spearman": None, "mae": float(np.mean(np.abs(a[mask] - b[mask]))) if mask.any() else None}
    return {
        "n": int(mask.sum()),
        "pearson": float(pearsonr(a[mask], b[mask]).statistic),
        "spearman": float(spearmanr(a[mask], b[mask]).statistic),
        "mae": float(np.mean(np.abs(a[mask] - b[mask]))),
    }


def run_full_refit_pilot(
    *,
    families: tuple[str, ...] = ("discrete", "N0", "N1"),
    n_refits: int = 4,
    max_epochs: int = 12,
    valid_draws: int = 10,
    max_attempts: int = 80,
    execute: bool = False,
) -> dict[str, Any]:
    if "shift" in families:
        raise ValueError("Refusing sealed 'shift' family in development concept pilot")
    plan = {
        "mode": "execute" if execute else "plan",
        "protocol_context": "FG-TPL r08 / v08 full-refit B_i vs B_i^cond pilot (synthetic, non-confirmatory)",
        "families": list(families),
        "encoder": "MaskedTransformer (with identity control)",
        "n_refits": n_refits,
        "max_epochs_per_refit": max_epochs,
        "edit_budget": {"valid": valid_draws, "attempts": max_attempts},
        "caliper_sd": 0.25,
        "splits": {"train_reps": "0..2", "calib_reps": "3..4", "eval_reps": "5..7"},
    }
    if not execute:
        return plan

    t0 = time.perf_counter()
    results: dict[str, Any] = {}
    for fam in families:
        train_eps, calib_eps, eval_eps = [], [], []
        for rep in range(0, 8):
            p = simulation.simulate_panel(fam, seed=2711, countries=8, quarters=40, replicate=rep, role="development")
            eps = _extract_episodes(p, replicate=rep)
            if rep < 3:
                train_eps.extend(eps)
            elif rep < 5:
                calib_eps.extend(eps)
            else:
                eval_eps.extend(eps)

        donors = _donor_pool(train_eps)
        scales = _make_edit_scales(train_eps)
        budget = interventions.EditBudget(valid=valid_draws, attempts=max_attempts)
        tr_c = np.array([e["country"] for e in train_eps])
        tr_s = np.stack([e["shape"] for e in train_eps])
        ca_s = np.stack([e["shape"] for e in calib_eps])
        ev_s = np.stack([e["shape"] for e in eval_eps])

        # Fit fresh reference MaskedTransformer on training split only
        ref_enc, ref_curve = _fit_transformer(tr_s, seed=1701, max_epochs=max_epochs)
        tr_f = _encode_batch(ref_enc, tr_s, kind="transformer")
        ca_f = _encode_batch(ref_enc, ca_s, kind="transformer")
        ev_f = _encode_batch(ref_enc, ev_s, kind="transformer")

        chosen_k, _ = _inner_select_k(train_eps, tr_f, tr_s, tr_c, n_refits=3, seed=4701)
        med = prototypes.fit_observed(tr_f, tr_c, chosen_k, seed=1701, starts=8)

        # Compare B_i^cond vs true full-refit B_i on calib & eval
        ca_b_cond = _conditional_stability(tr_f, tr_c, med, ca_f, n_resamples=n_refits, seed=4711)
        ev_b_cond = _conditional_stability(tr_f, tr_c, med, ev_f, n_resamples=n_refits, seed=4712)
        ca_b_full, _, _ = _full_refit_stability(
            tr_s, tr_c, ref_enc, med, ca_s, kind="transformer", n_refits=n_refits, max_epochs=max_epochs, seed=4801
        )
        ev_b_full, refit_matches, refit_losses = _full_refit_stability(
            tr_s, tr_c, ref_enc, med, ev_s, kind="transformer", n_refits=n_refits, max_epochs=max_epochs, seed=4801
        )

        # Score assays once (frozen ref_enc + med), then evaluate policies with B_i^cond vs B_i^full
        ca_sigs_cond, _ = _score_split(
            calib_eps, ca_f, med, ca_b_cond, ref_enc,
            kind="transformer", donors=donors, scales=scales, budget=budget, edit_seed=3711,
        )
        ev_sigs_cond, ev_meta = _score_split(
            eval_eps, ev_f, med, ev_b_cond, ref_enc,
            kind="transformer", donors=donors, scales=scales, budget=budget, edit_seed=3721,
        )

        ca_sigs_full = [
            policies.EpisodeSignals(**{**s.__dict__, "stability": float(ca_b_full[i]) if np.isfinite(ca_b_full[i]) else None})
            for i, s in enumerate(ca_sigs_cond)
        ]
        ev_sigs_full = [
            policies.EpisodeSignals(**{**s.__dict__, "stability": float(ev_b_full[i]) if np.isfinite(ev_b_full[i]) else None})
            for i, s in enumerate(ev_sigs_cond)
        ]

        out_modes = {}
        for mode, c_sigs, e_sigs in (("conditional_B_cond", ca_sigs_cond, ev_sigs_cond), ("full_refit_B_full", ca_sigs_full, ev_sigs_full)):
            thr = policies.calibrate_thresholds(c_sigs)
            decs = [policies.score_episode(s, thr) for s in e_sigs]
            b7_acc = np.array([bool(d["B7"].accepted) for d in decs], dtype=bool)
            fid = np.array([np.nan if m["audit_fidelity"] is None else m["audit_fidelity"] for m in ev_meta])
            plc = np.array([np.nan if m["audit_placebo"] is None else m["audit_placebo"] for m in ev_meta])
            aud = evaluation.pre_gate_audit(fid, plc, b7_acc)
            out_modes[mode] = {
                "thresholds": {f: float(getattr(thr, f)) for f in ("margin", "stability", "faithfulness", "resistance")},
                "h1b_pre_gate_audit": {
                    "n_raw": int(aud.raw),
                    "n_auditable": int(aud.support),
                    "f_pop": None if aud.mean is None else float(aud.mean),
                    "delta_f_xai": None if aud.vs_placebo is None else float(aud.vs_placebo),
                },
                "native_coverage": {
                    "B4": float(np.mean([d["B4"].accepted for d in decs])),
                    "B7": float(np.mean([d["B7"].accepted for d in decs])),
                    "B7_and_B5": float(np.mean([d["B7"].accepted and d["B5"].accepted for d in decs])),
                    "placebo": float(np.mean([d["placebo"].accepted for d in decs])),
                },
            }

        results[fam] = {
            "counts": {"train": len(train_eps), "calib": len(calib_eps), "eval": len(eval_eps)},
            "selected_k": int(chosen_k),
            "ref_loss_start": float(ref_curve[0]),
            "ref_loss_end": float(ref_curve[-1]),
            "refit_final_losses": refit_losses,
            "refit_mean_agreement": refit_matches,
            "stability_stats": {
                "mean_b_cond": float(np.nanmean(ev_b_cond)),
                "mean_b_full": float(np.nanmean(ev_b_full)),
                "cond_vs_full": _corr_pair(ev_b_cond, ev_b_full),
            },
            "modes": out_modes,
        }

    return {
        **plan,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "verdict_scope": "concept_pilot_only_no_confirmatory_verdict",
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bounded synthetic E3 full-refit B_i vs B_i^cond pilot.")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--n-refits", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=12)
    args = parser.parse_args(argv)

    summary = run_full_refit_pilot(n_refits=args.n_refits, max_epochs=args.max_epochs, execute=args.execute)
    if args.output is not None:
        if not args.execute:
            raise SystemExit("Refusing --output without --execute")
        if args.output.exists():
            raise SystemExit(f"Refusing to overwrite existing file: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
