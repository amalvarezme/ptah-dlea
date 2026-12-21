"""Bounded synthetic E3 concept pilot v2 (identity + ESN + frozen ConvAE, train-only K selection).

Development-only concept check under FG-TPL r06 / v06:
- Uses synthetic panels only (`discrete`, `N0`, `N1`, `N2`); refuses `shift` and real data.
- Compares `identity`, `esn` (`EchoStateEncoder`), and frozen `MaskedConvAE` without optimization.
- Selects `K in {2..6}` on training-only inner folds via `prototypes.select_k` when `k=None`.
- Labels bank-resampling stability explicitly as conditional (`B_i^cond`), never full-refit `B_i`.
- Writes results only when explicitly invoked with `--execute --output <new-path>`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from FG_TPL import encoders, evaluation, interventions, policies, prototypes, simulation


DEFAULT_CHECKPOINT = "FG-TPL/Models/dynamic-v05-s1701/conv-w8-s1701-D0.npz"
DEFAULT_TRANSFORMER_CHECKPOINT = "FG-TPL/Models/dynamic-v05-s1701/transformer-w8-s1701-D0.npz"
WINDOW = 8
BLOCK_LENGTH = 2
STRIDE = 4
MIN_INTENSITY = 1e-6


def _extract_episodes(
    panel: simulation.SyntheticPanel,
    *,
    replicate: int,
    width: int = WINDOW,
    stride: int = STRIDE,
):
    """Extract break-free W-quarter windows with attached panel metadata (labels for scoring only)."""
    rows = []
    n_countries, n_quarters = panel.values.shape
    for c in range(n_countries):
        for start in range(0, n_quarters - width + 1, stride):
            stop = start + width
            raw = panel.values[c, start:stop]
            if not np.isfinite(raw).all():
                continue
            if hasattr(panel, "breaks") and np.any(panel.breaks[c, start:stop]):
                continue
            centered = raw - raw.mean()
            intensity = float(np.linalg.norm(centered))
            if not np.isfinite(intensity) or intensity <= MIN_INTENSITY:
                continue
            shape = centered / intensity
            rows.append(
                {
                    "panel_id": f"{panel.kind}:rep{replicate}",
                    "country": f"{panel.kind}_r{replicate}_c{c}",
                    "replicate": int(replicate),
                    "start": int(start),
                    "end": int(stop - 1),
                    "raw": raw.astype(np.float64),
                    "shape": shape.astype(np.float64),
                    "label": None if panel.labels is None else int(panel.labels[c]),
                    "key": f"{panel.kind}:r{replicate}:c{c}:t{start}",
                }
            )
    return rows


def _load_frozen_encoder(kind: str, checkpoint_path: Path, *, seed: int = 1701):
    """Load saved MaskedConvAE or MaskedTransformer weights in eval mode with no optimization."""
    import torch

    model = encoders.build_encoder(kind, WINDOW, seed=seed)
    data = np.load(checkpoint_path)
    state = {k: torch.tensor(data[k]) for k in data.files}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _build_esn(*, seed: int = 1701):
    model = encoders.build_encoder("esn", WINDOW, seed=seed)
    model.eval()
    return model


def _encode_batch(model, shapes: np.ndarray, *, kind: str) -> np.ndarray:
    """Map normalized W-quarter shapes to fixed coordinates without fitting."""
    if kind == "identity":
        return np.asarray(shapes, dtype=np.float64)
    import torch

    x_t = torch.tensor(np.asarray(shapes, dtype=np.float32), dtype=torch.float32)
    m_t = torch.ones_like(x_t, dtype=torch.bool)
    with torch.no_grad():
        out = model.encode(x_t, m_t)
    if isinstance(out, tuple):
        out = out[0]
    if hasattr(out, "detach"):
        out = out.detach().cpu().numpy()
    arr = np.asarray(out, dtype=np.float64)
    if kind.endswith("_norm"):
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = arr / np.maximum(norms, 1e-8)
    return arr


def _donor_pool(train_episodes: list[dict[str, Any]]) -> list[interventions.HistoricalWindow]:
    return [
        interventions.HistoricalWindow(
            values=tuple(float(v) for v in ep["raw"]),
            start_quarter=ep["start"],
            available_at=ep["end"],
            break_free=True,
        )
        for ep in train_episodes
    ]


def _make_edit_scales(train_episodes: list[dict[str, Any]], *, caliper: float = 0.25) -> interventions.EditScales:
    """Compute development-only scales from training windows."""
    jumps, norms = [], []
    for ep in train_episodes:
        r = ep["raw"]
        jumps.extend(np.abs(np.diff(r)).tolist())
        norms.append(float(np.linalg.norm(r - r.mean())))
    return interventions.EditScales(
        boundary=max(float(np.std(jumps)) if jumps else 1.0, 1e-3),
        raw=max(float(np.std(norms)) if norms else 1.0, 1e-3),
        shape=1.0,
        caliper=caliper,
        min_intensity=MIN_INTENSITY,
    )


def _inner_select_k(
    train_eps: list[dict[str, Any]],
    tr_f: np.ndarray,
    tr_shapes: np.ndarray,
    tr_countries: np.ndarray,
    *,
    n_refits: int = 4,
    seed: int = 4701,
) -> tuple[int, list[dict[str, Any]]]:
    """Select K in 2..6 using training-only inner folds grouped by panel replicate."""
    reps = sorted({ep["replicate"] for ep in train_eps})
    rng = np.random.default_rng(seed)
    folds = []
    for hold_rep in reps[:3]:
        val_mask = np.array([ep["replicate"] == hold_rep for ep in train_eps])
        tr_mask = ~val_mask
        sub_countries = tr_countries[tr_mask]
        unique_c = np.unique(sub_countries)
        resamples = []
        for _ in range(n_refits):
            chosen = rng.choice(unique_c, size=len(unique_c), replace=True)
            idx = np.concatenate([np.where(sub_countries == c)[0] for c in chosen])
            resamples.append(idx)
        folds.append(
            prototypes.InnerRepresentationFold(
                training_features=tr_f[tr_mask],
                training_shapes=tr_shapes[tr_mask],
                training_countries=sub_countries,
                validation_features=tr_f[val_mask],
                validation_shapes=tr_shapes[val_mask],
                resamples=tuple(resamples),
            )
        )
    sel = prototypes.select_k(folds, min_refits=2, seed=seed, starts=6)
    table = [
        {
            "k": int(c.k),
            "supported": bool(c.supported),
            "mean_ari": float(np.mean(c.ari_by_fold)) if c.supported and len(c.ari_by_fold) else None,
            "mean_distortion": float(np.mean(c.distortion_by_fold)) if c.supported and len(c.distortion_by_fold) else None,
            "excluded_reason": c.excluded_reason,
        }
        for c in sel.candidates
    ]
    chosen_k = int(sel.k) if sel.k is not None else 3
    return chosen_k, table


def _conditional_stability(
    train_feats: np.ndarray,
    train_countries: np.ndarray,
    ref_model: prototypes.MedoidModel,
    eval_feats: np.ndarray,
    *,
    n_resamples: int = 12,
    seed: int = 4711,
) -> np.ndarray:
    """Compute B_i^cond by resampling the training prototype bank with encoder frozen."""
    rng = np.random.default_rng(seed)
    unique_countries = np.unique(train_countries)
    resamples = []
    for _ in range(n_resamples):
        chosen = rng.choice(unique_countries, size=len(unique_countries), replace=True)
        idx = np.concatenate([np.where(train_countries == c)[0] for c in chosen])
        if len(idx) >= ref_model.indices.shape[0]:
            resamples.append(idx)
    if not resamples:
        return np.full(len(eval_feats), np.nan)
    fitted = prototypes.fit_stability(train_feats, train_countries, ref_model, resamples, seed=seed, starts=3)
    scores = prototypes.stability_scores(eval_feats, fitted)
    if isinstance(scores, tuple):
        return np.asarray(scores[0], dtype=np.float64)
    return np.asarray(scores.agreement, dtype=np.float64)


def _assignment_fn(model, medoid_model: prototypes.MedoidModel, *, kind: str):
    def _assign(raw_window: np.ndarray) -> int:
        centered = raw_window - raw_window.mean()
        norm = float(np.linalg.norm(centered))
        if norm <= MIN_INTENSITY or not np.isfinite(norm):
            raise ValueError("flat window")
        shape = (centered / norm)[None, :]
        feat = _encode_batch(model, shape, kind=kind)
        labels, _ = prototypes.assign(feat, medoid_model)
        return int(labels[0])

    return _assign


def _score_split(
    episodes: list[dict[str, Any]],
    feats: np.ndarray,
    medoid_model: prototypes.MedoidModel,
    stability: np.ndarray,
    encoder_model,
    *,
    kind: str,
    donors: list[interventions.HistoricalWindow],
    scales: interventions.EditScales,
    budget: interventions.EditBudget,
    edit_seed: int,
):
    assign_fn = _assignment_fn(encoder_model, medoid_model, kind=kind)
    labels, margins = prototypes.assign(feats, medoid_model)
    dists = np.linalg.norm(feats[:, None, :] - medoid_model.vectors[None, :, :], axis=2)
    min_dists = dists[np.arange(len(feats)), labels]

    signals, meta = [], []
    for idx, ep in enumerate(episodes):
        q_raw = ep["raw"]

        def _pos_source(start: int, length: int, rng: np.random.Generator, _donors=donors, _q=q_raw):
            pick = int(rng.integers(0, len(_donors)))
            blk = np.asarray(_donors[pick].values[start : start + length], dtype=np.float64)
            return blk - blk.mean() + _q[start : start + length].mean()

        assay = interventions.run_assay(
            ep["raw"],
            assign_fn,
            _pos_source,
            seed=edit_seed,
            episode_key=f"{kind}:{ep['key']}",
            length=BLOCK_LENGTH,
            budget=budget,
            scales=scales,
            paired_order=False,
        )
        g_sel = assay.gate.get("selected")
        g_plc = assay.gate.get("placebo")
        a_sel = assay.audit.get("selected")
        a_plc = assay.audit.get("placebo")

        signals.append(
            policies.EpisodeSignals(
                distance=float(min_dists[idx]),
                margin=float(margins[idx]),
                stability=float(stability[idx]) if np.isfinite(stability[idx]) else None,
                faithfulness=float(g_sel.ordered) if g_sel is not None else None,
                general_flip=float(assay.general_flip) if assay.general_flip is not None else None,
                placebo=float(g_plc.ordered) if g_plc is not None else None,
                counterfactual=float(assay.counterfactual.distance) if assay.counterfactual.distance is not None else None,
                random_score=float(np.random.default_rng(edit_seed + idx).random()),
            )
        )
        meta.append(
            {
                "panel_id": ep["panel_id"],
                "true_class": ep["label"],
                "assigned_cluster": int(labels[idx]),
                "margin": float(margins[idx]),
                "stability_cond": float(stability[idx]) if np.isfinite(stability[idx]) else None,
                "general_flip": float(assay.general_flip) if assay.general_flip is not None else None,
                "cf_distance": float(assay.counterfactual.distance) if assay.counterfactual.distance is not None else None,
                "audit_fidelity": float(a_sel.ordered) if a_sel is not None else None,
                "audit_placebo": float(a_plc.ordered) if a_plc is not None else None,
                "gate_reason": assay.reason,
            }
        )
    return signals, meta


def _mean_finite(values: list[float | None]) -> float | None:
    arr = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(arr)) if arr else None


def run_pilot(
    *,
    repo_root: Path,
    checkpoint_rel: str = DEFAULT_CHECKPOINT,
    transformer_checkpoint_rel: str = DEFAULT_TRANSFORMER_CHECKPOINT,
    families: tuple[str, ...] = ("discrete", "N0", "N1", "N2"),
    representations: tuple[str, ...] = (
        "identity",
        "conv_frozen",
        "conv_frozen_norm",
        "transformer_frozen",
        "transformer_frozen_norm",
    ),
    k: int | None = None,
    valid_draws: int = 12,
    max_attempts: int = 96,
    n_resamples: int = 12,
    execute: bool = False,
) -> dict[str, Any]:
    """Plan by default; execute bounded synthetic E3 concept pilot only when `execute=True`."""
    if "shift" in families:
        raise ValueError("Refusing sealed 'shift' family in development concept pilot")
    ckpt = repo_root / checkpoint_rel
    tr_ckpt = repo_root / transformer_checkpoint_rel
    plan = {
        "mode": "execute" if execute else "plan",
        "protocol_context": "FG-TPL r06 / v06 synthetic E3 concept pilot v3 (applied-AI diagnostic, non-confirmatory)",
        "checkpoint": checkpoint_rel,
        "checkpoint_exists": ckpt.exists(),
        "transformer_checkpoint": transformer_checkpoint_rel,
        "transformer_checkpoint_exists": tr_ckpt.exists(),
        "families": list(families),
        "representations": list(representations),
        "window": WINDOW,
        "block_length": BLOCK_LENGTH,
        "k_policy": "train_only_select_k_2_to_6" if k is None else f"fixed_{k}",
        "stability_type": "conditional_frozen_encoder (B_i^cond, not full-refit B_i)",
        "splits": {"train_reps": "0..4", "calib_reps": "5..7", "eval_reps": "8..12"},
        "edit_budget": {"valid": valid_draws, "attempts": max_attempts},
        "donor_rule": "position-matched training donor block level-anchored to query block mean",
        "caliper_sd": 0.25,
        "n_resamples": n_resamples,
        "seeds": {"simulation": 2711, "interventions": 3711, "resampling": 4711},
    }
    if not execute:
        return plan

    need_conv = any(r.startswith("conv_frozen") for r in representations)
    need_tr = any(r.startswith("transformer_frozen") for r in representations)
    if need_conv and not ckpt.exists():
        raise FileNotFoundError(f"Frozen conv checkpoint missing: {ckpt}")
    if need_tr and not tr_ckpt.exists():
        raise FileNotFoundError(f"Frozen transformer checkpoint missing: {tr_ckpt}")
    t0 = time.perf_counter()
    ckpt_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest() if ckpt.exists() else None
    tr_ckpt_sha = hashlib.sha256(tr_ckpt.read_bytes()).hexdigest() if tr_ckpt.exists() else None
    conv_obj = _load_frozen_encoder("conv", ckpt) if need_conv else None
    tr_obj = _load_frozen_encoder("transformer", tr_ckpt) if need_tr else None
    enc_map = {
        "identity": None,
        "esn": _build_esn(seed=1701) if "esn" in representations else None,
        "conv_frozen": conv_obj,
        "conv_frozen_norm": conv_obj,
        "transformer_frozen": tr_obj,
        "transformer_frozen_norm": tr_obj,
    }

    results: dict[str, Any] = {}
    for fam in families:
        train_eps, calib_eps, eval_eps = [], [], []
        for rep in range(0, 13):
            p = simulation.simulate_panel(fam, seed=2711, countries=8, quarters=40, replicate=rep, role="development")
            eps = _extract_episodes(p, replicate=rep)
            if rep < 5:
                train_eps.extend(eps)
            elif rep < 8:
                calib_eps.extend(eps)
            else:
                eval_eps.extend(eps)

        donors = _donor_pool(train_eps)
        scales = _make_edit_scales(train_eps)
        budget = interventions.EditBudget(valid=valid_draws, attempts=max_attempts)
        train_countries = np.array([e["country"] for e in train_eps])
        train_shapes = np.stack([e["shape"] for e in train_eps])
        calib_shapes = np.stack([e["shape"] for e in calib_eps])
        eval_shapes = np.stack([e["shape"] for e in eval_eps])

        fam_out: dict[str, Any] = {
            "counts": {"train": len(train_eps), "calib": len(calib_eps), "eval": len(eval_eps)},
            "representations": {},
        }
        for rep_kind in representations:
            enc_obj = enc_map[rep_kind]
            tr_f = _encode_batch(enc_obj, train_shapes, kind=rep_kind)
            ca_f = _encode_batch(enc_obj, calib_shapes, kind=rep_kind)
            ev_f = _encode_batch(enc_obj, eval_shapes, kind=rep_kind)

            if k is None:
                chosen_k, k_table = _inner_select_k(train_eps, tr_f, train_shapes, train_countries)
            else:
                chosen_k, k_table = int(k), []

            med = prototypes.fit_observed(tr_f, train_countries, chosen_k, seed=1701, starts=10)
            tr_labels, _ = prototypes.assign(tr_f, med)
            ca_stab = _conditional_stability(tr_f, train_countries, med, ca_f, n_resamples=n_resamples, seed=4711)
            ev_stab = _conditional_stability(tr_f, train_countries, med, ev_f, n_resamples=n_resamples, seed=4712)

            ca_sigs, _ = _score_split(
                calib_eps, ca_f, med, ca_stab, enc_obj,
                kind=rep_kind, donors=donors, scales=scales, budget=budget, edit_seed=3711,
            )
            thresholds = policies.calibrate_thresholds(ca_sigs)
            ev_sigs, ev_meta = _score_split(
                eval_eps, ev_f, med, ev_stab, enc_obj,
                kind=rep_kind, donors=donors, scales=scales, budget=budget, edit_seed=3721,
            )

            decisions = [policies.score_episode(s, thresholds) for s in ev_sigs]
            b7_acc = np.array([bool(d["B7"].accepted) for d in decisions], dtype=bool)
            fid = np.array([np.nan if m["audit_fidelity"] is None else m["audit_fidelity"] for m in ev_meta])
            plc = np.array([np.nan if m["audit_placebo"] is None else m["audit_placebo"] for m in ev_meta])
            audit = evaluation.pre_gate_audit(fid, plc, b7_acc)

            mean_gflip = _mean_finite([m["general_flip"] for m in ev_meta])
            ratio_f_s = (
                float(audit.mean / mean_gflip)
                if (audit.mean is not None and mean_gflip is not None and mean_gflip > 0)
                else None
            )

            rep_summary: dict[str, Any] = {
                "stability_type": "conditional_frozen_encoder",
                "selected_k": int(chosen_k),
                "k_selection_table": k_table,
                "medoid_train_counts": {str(int(lbl)): int((tr_labels == lbl).sum()) for lbl in np.unique(tr_labels)},
                "thresholds": {f: float(getattr(thresholds, f)) for f in ("margin", "stability", "faithfulness", "resistance")},
                "sensitivity_diagnostics": {
                    "mean_general_flip": mean_gflip,
                    "mean_margin": _mean_finite([m["margin"] for m in ev_meta]),
                    "mean_stability_cond": _mean_finite([m["stability_cond"] for m in ev_meta]),
                    "mean_cf_distance": _mean_finite([m["cf_distance"] for m in ev_meta]),
                    "ratio_fpop_to_general_flip": ratio_f_s,
                },
                "h1b_pre_gate_audit": {
                    "n_raw": int(audit.raw),
                    "n_auditable": int(audit.support),
                    "f_pop": None if audit.mean is None else float(audit.mean),
                    "delta_f_xai": None if audit.vs_placebo is None else float(audit.vs_placebo),
                    "f_acc": None if audit.accepted is None else float(audit.accepted),
                    "f_rej": None if audit.rejected is None else float(audit.rejected),
                    "coverage_on_auditable": None if audit.coverage is None else float(audit.coverage),
                },
                "native_coverage": {
                    **{
                        arm: float(np.mean([d[arm].accepted for d in decisions]))
                        for arm in ("B0", "B3", "B4", "B5", "B6", "B7", "placebo")
                    },
                    "B7_and_B5": float(np.mean([d["B7"].accepted and d["B5"].accepted for d in decisions])),
                },
            }

            if fam == "discrete":
                medoid_classes = np.array([train_eps[int(i)]["label"] for i in med.indices])
                true_cls = np.array([m["true_class"] for m in ev_meta])
                assigned = np.array([m["assigned_cluster"] for m in ev_meta])
                losses = evaluation.mismatch(true_cls, assigned, medoid_classes, data_kind="synthetic")
                arm_scores = {
                    arm: np.array([np.nan if d[arm].score is None else float(d[arm].score) for d in decisions])
                    for arm in ("B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "placebo")
                }
                native_risk = {}
                for arm in ("B0", "B3", "B4", "B5", "B6", "B7", "placebo"):
                    mask = np.array([d[arm].accepted for d in decisions], dtype=bool)
                    native_risk[arm] = float(losses[mask].mean()) if mask.any() else None
                matched_points = {}
                for cov in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                    q = policies.quota_from_raw(cov, len(losses))
                    if q <= 0:
                        continue
                    row = {}
                    for arm in ("B4", "B5", "B7", "placebo"):
                        sc = arm_scores[arm]
                        if np.isfinite(sc).all():
                            w = policies.quota_weights(sc, q)
                            row[arm] = float(np.sum(w * losses) / np.sum(w))
                        else:
                            row[arm] = None
                    matched_points[f"{cov:.1f}"] = row
                rep_summary["medoid_classes"] = [int(c) for c in medoid_classes]
                rep_summary["n_distinct_classes_covered"] = int(len(np.unique(medoid_classes)))
                rep_summary["h1c_full_coverage_mismatch_rate"] = float(losses.mean())
                rep_summary["h1c_native_mismatch_risk"] = native_risk
                rep_summary["h1c_matched_coverage_risk"] = matched_points

            fam_out["representations"][rep_kind] = rep_summary
        results[fam] = fam_out

    return {
        **plan,
        "checkpoint_sha256": ckpt_sha,
        "transformer_checkpoint_sha256": tr_ckpt_sha,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "verdict_scope": "concept_pilot_only_no_confirmatory_verdict",
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bounded synthetic E3 concept pilot v2 (plan by default).")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--execute", action="store_true", help="Explicitly run the synthetic CPU pilot.")
    parser.add_argument("--output", type=Path, default=None, help="New JSON output path (refuses overwrite).")
    parser.add_argument("--valid-draws", type=int, default=12)
    parser.add_argument("--max-attempts", type=int, default=96)
    args = parser.parse_args(argv)

    summary = run_pilot(
        repo_root=args.repo_root.resolve(),
        valid_draws=args.valid_draws,
        max_attempts=args.max_attempts,
        execute=args.execute,
    )
    if args.output is not None:
        if not args.execute:
            raise SystemExit("Refusing --output without --execute")
        if args.output.exists():
            raise SystemExit(f"Refusing to overwrite existing record: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
