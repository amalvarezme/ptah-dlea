"""Synthetic paired benchmark: hard-flip F_i vs continuous margin-drop ΔM_i (r08/v08 diagnostic).

Tests the direct Applied-AI remedy for the zero-flip certainty paradox observed in
`FG-TPL/Benchmarks/e1-e3-event-aligned`:
- Keeps all core `FG_TPL` modules untouched.
- Uses strictly synthetic development families (`discrete` event-aligned; `N0`, `N1`, `N2` stride-4).
  Refuses sealed `shift` and real data.
- Reuses identical panels, encodings (`identity`, `MaskedTransformer`), medoids, full-refit `B_i`,
  disjoint `phase_rng` streams, and level-anchored caliper-matched edit pairs for BOTH:
  - binary flip faithfulness `F_i = E[I(S*) - I(C)]`
  - continuous incumbent margin-drop faithfulness `ΔM_i = E[M(x_i; c_i) - M(x̃_{i,S*}; c_i)]
    - E[M(x_i; c_i) - M(x̃_{i,C}; c_i)] = E[M(x̃_{i,C}; c_i) - M(x̃_{i,S*}; c_i)]`
    where `M(z; c_i) = (min_{k≠c_i} d(z, μ_k) - d(z, μ_{c_i})) / (max(min_{k≠c_i} d(z, μ_k), d(z, μ_{c_i})) + ε)`.
- Reports matched-coverage risk `R_b(c)` on `discrete`, null false-acceptance rates on `N0/N1/N2`,
  `H1b` pre-gate audit vs placebo, and mechanism correlations with margin `M_i` and error.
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

from FG_TPL import encoders, evaluation, interventions, policies, prototypes, simulation
from FG_TPL.geometry import interior_starts
from FG_TPL_Benchmark.e3_campaign import (
    ALLOWED_FAMILIES,
    R08_SHA256,
    _fit_transformer_es,
    _full_refit_b,
    _set_single_thread,
)
from FG_TPL_Benchmark.e3_concept import (
    BLOCK_LENGTH,
    MIN_INTENSITY,
    WINDOW,
    _donor_pool,
    _encode_batch,
    _extract_episodes,
    _inner_select_k,
    _make_edit_scales,
)


COVERAGES = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
DEFAULT_SEEDS = (1701, 1702, 1703, 1704, 1705)
EPS = 1e-12


def _extract_event_aligned(
    panel: simulation.SyntheticPanel,
    *,
    replicate: int,
    width: int = WINDOW,
) -> list[dict[str, Any]]:
    """Extract one break-free W-quarter window centered on each country's event segment."""
    rows: list[dict[str, Any]] = []
    n_countries, n_quarters = panel.values.shape
    for c in range(n_countries):
        seg_idx = np.flatnonzero(panel.segments[c])
        if len(seg_idx) == 0:
            continue
        center = int(round(float(seg_idx.mean())))
        start = int(np.clip(center - width // 2, 0, n_quarters - width))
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


def incumbent_margin(feats: np.ndarray, vectors: np.ndarray, incumbent: int) -> np.ndarray:
    """Signed relative margin wrt fixed incumbent cluster `incumbent`, bounded in [-1, 1].

    Matches `prototypes.assign` margin exactly when `feats` stays assigned to `incumbent`,
    equals 0 on the boundary, and becomes strictly negative after flipping out.
    """
    dists = np.linalg.norm(feats[:, None, :] - vectors[None, :, :], axis=2)
    d_inc = dists[:, incumbent]
    rival = dists.copy()
    rival[:, incumbent] = np.inf
    d_riv = np.min(rival, axis=1)
    return (d_riv - d_inc) / (np.maximum(d_riv, d_inc) + EPS)


def _draw_phase_edits(
    x: np.ndarray,
    shape: np.ndarray,
    starts: tuple[int, ...],
    donors: list[interventions.HistoricalWindow],
    scales: interventions.EditScales,
    budget: interventions.EditBudget,
    rng: np.random.Generator,
) -> dict[int, list[tuple[np.ndarray, np.ndarray] | None]]:
    """Draw level-anchored donor block replacements and record scaled displacement metrics."""
    rows: dict[int, list[tuple[np.ndarray, np.ndarray] | None]] = {}
    n_donors = len(donors)
    for start in starts:
        stop = start + BLOCK_LENGTH
        q_blk_mean = float(x[start:stop].mean())
        col: list[tuple[np.ndarray, np.ndarray] | None] = []
        for _ in range(budget.attempts):
            pick = int(rng.integers(0, n_donors))
            blk = np.asarray(donors[pick].values[start:stop], dtype=np.float64)
            repl = blk - float(blk.mean()) + q_blk_mean
            edited = x.copy()
            edited[start:stop] = repl
            centered = edited - edited.mean()
            intensity = float(np.linalg.norm(centered))
            if not np.isfinite(intensity) or intensity <= scales.min_intensity:
                col.append(None)
                continue
            norm_s = centered / intensity
            metrics = np.array(
                [
                    (repl[0] - x[start]) / scales.boundary,
                    (repl[-1] - x[stop - 1]) / scales.boundary,
                    float(np.linalg.norm(edited - x)) / scales.raw,
                    float(np.linalg.norm(norm_s - shape)) / scales.shape,
                ],
                dtype=np.float64,
            )
            col.append((edited, metrics))
        rows[start] = col
    return rows


def _caliper_pairs(
    phase_rows: dict[int, list[tuple[np.ndarray, np.ndarray] | None]],
    a: int,
    b: int,
    *,
    budget: interventions.EditBudget,
    caliper: float,
) -> list[int]:
    if abs(a - b) < BLOCK_LENGTH:
        return []
    out: list[int] = []
    for i, (left, right) in enumerate(zip(phase_rows[a], phase_rows[b])):
        if left is not None and right is not None:
            if np.all(np.abs(left[1] - right[1]) <= caliper):
                out.append(i)
                if len(out) == budget.valid:
                    break
    return out


def _eval_block_outcomes(
    phase_rows: dict[int, list[tuple[np.ndarray, np.ndarray] | None]],
    start: int,
    idxs: list[int],
    *,
    encoder_model,
    kind: str,
    med_vectors: np.ndarray,
    incumbent: int,
    orig_margin: float,
    cache: dict[tuple[int, int], tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(flips, margin_drops)` arrays for edited windows at `(start, idxs)`."""
    missing = [(i, phase_rows[start][i][0]) for i in idxs if (start, i) not in cache]
    if missing:
        raw_batch = np.stack([w for _, w in missing])
        centered = raw_batch - raw_batch.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        shapes = centered / np.maximum(norms, MIN_INTENSITY)
        feats = _encode_batch(encoder_model, shapes, kind=kind)
        labels, _ = prototypes.assign(feats, med_vectors)
        m_after = incumbent_margin(feats, med_vectors, incumbent)
        for j, (idx, _) in enumerate(missing):
            flip = float(labels[j] != incumbent)
            mdrop = float(orig_margin - m_after[j])
            cache[(start, idx)] = (flip, mdrop)
    flips = np.array([cache[(start, i)][0] for i in idxs], dtype=np.float64)
    mdrops = np.array([cache[(start, i)][1] for i in idxs], dtype=np.float64)
    return flips, mdrops


def _paired_assay_episode(
    ep: dict[str, Any],
    *,
    encoder_model,
    kind: str,
    med_vectors: np.ndarray,
    incumbent: int,
    orig_margin: float,
    donors: list[interventions.HistoricalWindow],
    scales: interventions.EditScales,
    budget: interventions.EditBudget,
    edit_seed: int,
) -> dict[str, float | None]:
    """Run paired binary-flip and continuous margin-drop assays on disjoint phase streams."""
    x = ep["raw"]
    shape = ep["shape"]
    starts = tuple(interior_starts(len(x), BLOCK_LENGTH))
    ep_key = f"{kind}:{ep['key']}"

    def _run_phase(name: str):
        rng = interventions.phase_rng(edit_seed, ep_key, name)
        return _draw_phase_edits(x, shape, starts, donors, scales, budget, rng)

    disc_rows = _run_phase("discovery")
    candidates: dict[int, tuple[int, list[int]]] = {}
    pair_cache: dict[tuple[int, int], list[int]] = {}
    for a in starts:
        for b in starts:
            if a < b:
                pair_cache[(a, b)] = _caliper_pairs(disc_rows, a, b, budget=budget, caliper=scales.caliper)
    for a in starts:
        for b in starts:
            if a != b:
                idxs = pair_cache[(min(a, b), max(a, b))]
                if len(idxs) == budget.valid:
                    candidates[a] = (b, idxs)
                    break

    empty = {
        "fid_flip": None,
        "plc_flip": None,
        "aud_flip": None,
        "aud_plc_flip": None,
        "fid_mdrop": None,
        "plc_mdrop": None,
        "aud_mdrop": None,
        "aud_plc_mdrop": None,
        "gen_flip": None,
        "gen_mdrop": None,
    }
    if not candidates:
        return empty

    disc_cache: dict[tuple[int, int], tuple[float, float]] = {}
    flip_scores, mdrop_scores = {}, {}
    for a, (_, idxs) in candidates.items():
        fl, md = _eval_block_outcomes(
            disc_rows, a, idxs,
            encoder_model=encoder_model, kind=kind, med_vectors=med_vectors,
            incumbent=incumbent, orig_margin=orig_margin, cache=disc_cache,
        )
        flip_scores[a] = float(fl.mean())
        mdrop_scores[a] = float(md.mean())

    a_flip = max(flip_scores, key=flip_scores.get)
    a_mdrop = max(mdrop_scores, key=mdrop_scores.get)
    a_plc = int(interventions.phase_rng(edit_seed, ep_key, "placebo").choice(sorted(candidates)))

    nom_flip = (int(a_flip), int(candidates[a_flip][0]))
    nom_mdrop = (int(a_mdrop), int(candidates[a_mdrop][0]))
    nom_plc = (a_plc, int(candidates[a_plc][0]))

    def _measure_phase(name: str):
        prows = _run_phase(name)
        pcache: dict[tuple[int, int], tuple[float, float]] = {}

        def _contrast(nom: tuple[int, int], idx_metric: int) -> float | None:
            a, b = nom
            idxs = _caliper_pairs(prows, a, b, budget=budget, caliper=scales.caliper)
            if len(idxs) < budget.valid:
                return None
            fa, ma = _eval_block_outcomes(
                prows, a, idxs,
                encoder_model=encoder_model, kind=kind, med_vectors=med_vectors,
                incumbent=incumbent, orig_margin=orig_margin, cache=pcache,
            )
            fb, mb = _eval_block_outcomes(
                prows, b, idxs,
                encoder_model=encoder_model, kind=kind, med_vectors=med_vectors,
                incumbent=incumbent, orig_margin=orig_margin, cache=pcache,
            )
            return float((fa - fb).mean()) if idx_metric == 0 else float((ma - mb).mean())

        return (
            _contrast(nom_flip, 0),
            _contrast(nom_plc, 0),
            _contrast(nom_mdrop, 1),
            _contrast(nom_plc, 1),
        )

    g_ff, g_pf, g_fm, g_pm = _measure_phase("gate")
    a_ff, a_pf, a_fm, a_pm = _measure_phase("audit")

    # Dedicated comparators stream for general flip and general margin-drop sensitivity
    comp_rows = _run_phase("comparators")
    comp_cache: dict[tuple[int, int], tuple[float, float]] = {}
    blk_flips, blk_mdrops = [], []
    for s in starts:
        idxs = [i for i, e in enumerate(comp_rows[s]) if e is not None][: budget.valid]
        if len(idxs) == budget.valid:
            fl, md = _eval_block_outcomes(
                comp_rows, s, idxs,
                encoder_model=encoder_model, kind=kind, med_vectors=med_vectors,
                incumbent=incumbent, orig_margin=orig_margin, cache=comp_cache,
            )
            blk_flips.append(float(fl.mean()))
            blk_mdrops.append(float(md.mean()))

    return {
        "fid_flip": g_ff,
        "plc_flip": g_pf,
        "aud_flip": a_ff,
        "aud_plc_flip": a_pf,
        "fid_mdrop": g_fm,
        "plc_mdrop": g_pm,
        "aud_mdrop": a_fm,
        "aud_plc_mdrop": a_pm,
        "gen_flip": float(np.mean(blk_flips)) if blk_flips else None,
        "gen_mdrop": float(np.mean(blk_mdrops)) if blk_mdrops else None,
    }


def _finite_median(vals: list[float | None], *, floor: float) -> float:
    arr = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return max(floor, float(np.median(arr))) if arr else floor


def _calibrate(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "margin": _finite_median([r["margin"] for r in rows], floor=0.05),
        "stability": _finite_median([r["stability"] for r in rows], floor=0.05),
        "fid_flip": _finite_median([r["fid_flip"] for r in rows], floor=0.05),
        "fid_mdrop_raw": _finite_median([r["fid_mdrop"] for r in rows], floor=1e-4),
        "fid_mdrop_f05": _finite_median([r["fid_mdrop"] for r in rows], floor=0.05),
        "res_flip": _finite_median([None if r["gen_flip"] is None else 1.0 - r["gen_flip"] for r in rows], floor=0.05),
        "res_mdrop": _finite_median([None if r["gen_mdrop"] is None else 1.0 - r["gen_mdrop"] for r in rows], floor=1e-4),
    }


def _score_row(r: dict[str, Any], thr: dict[str, float]) -> dict[str, tuple[float | None, bool]]:
    def _ok(v):
        return v is not None and np.isfinite(v)

    def _single(v, cut):
        if not _ok(v):
            return (None, False)
        return (float(v), bool(v >= cut))

    def _joint(pairs):
        if not all(_ok(v) for v, _ in pairs):
            return (None, False)
        ratios = [float(v) / cut for v, cut in pairs]
        return (float(min(ratios)), bool(all(v >= cut for v, cut in pairs)))

    base = [(r["margin"], thr["margin"]), (r["stability"], thr["stability"])]
    rf = None if not _ok(r["gen_flip"]) else 1.0 - float(r["gen_flip"])
    rm = None if not _ok(r["gen_mdrop"]) else 1.0 - float(r["gen_mdrop"])

    b7_flip = _joint([*base, (r["fid_flip"], thr["fid_flip"])])
    b7_md = _joint([*base, (r["fid_mdrop"], thr["fid_mdrop_raw"])])
    b7_md_f05 = _joint([*base, (r["fid_mdrop"], thr["fid_mdrop_f05"])])
    b5 = _single(rf, thr["res_flip"])
    b5m = _single(rm, thr["res_mdrop"])

    return {
        "B4": _joint(base),
        "B5": b5,
        "B5_M": b5m,
        "B7_flip": b7_flip,
        "B7_flip_and_B5": _joint([*base, (r["fid_flip"], thr["fid_flip"]), (rf, thr["res_flip"])]),
        "B7_margin": b7_md,
        "B7_margin_f05": b7_md_f05,
        "B7_margin_and_B5": _joint([*base, (r["fid_mdrop"], thr["fid_mdrop_raw"]), (rf, thr["res_flip"])]),
        "B7_margin_and_B5M": _joint([*base, (r["fid_mdrop"], thr["fid_mdrop_raw"]), (rm, thr["res_mdrop"])]),
        "placebo_flip": _joint([*base, (r["plc_flip"], thr["fid_flip"])]),
        "placebo_margin": _joint([*base, (r["plc_mdrop"], thr["fid_mdrop_raw"])]),
    }


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return None
    return float(spearmanr(a[m], b[m]).statistic)


def _matched_coverage_curves(
    scored_rows: list[dict[str, tuple[float | None, bool]]],
    losses: np.ndarray,
    arms: tuple[str, ...],
) -> tuple[int, dict[str, dict[str, float | None]]]:
    n = len(scored_rows)
    common = np.ones(n, dtype=bool)
    for arm in arms:
        common &= np.array([r[arm][0] is not None and np.isfinite(r[arm][0]) for r in scored_rows], dtype=bool)
    n_common = int(common.sum())
    curves: dict[str, dict[str, float | None]] = {}
    if n_common < 5:
        return n_common, {f"{c:.1f}": {a: None for a in arms} for c in COVERAGES}
    c_losses = losses[common]
    for cov in COVERAGES:
        quota = policies.quota_from_raw(cov, n_common)
        blk: dict[str, float | None] = {}
        for arm in arms:
            scores = np.array([scored_rows[i][arm][0] for i in np.flatnonzero(common)], dtype=np.float64)
            w = policies.quota_weights(scores, quota)
            blk[arm] = None if w is None else float(np.sum(w * c_losses) / np.sum(w))
        curves[f"{cov:.1f}"] = blk
    return n_common, curves


def _run_unit(task: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread()
    import torch

    fam = str(task["family"])
    seed = int(task["seed"])
    out_path = Path(task["shard_path"])
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    if fam not in ALLOWED_FAMILIES:
        raise ValueError(f"Disallowed simulation family: {fam}")

    n_refits = int(task["n_refits"])
    max_epochs = int(task["max_epochs"])
    patience = int(task["patience"])
    valid_draws = int(task["valid_draws"])
    max_attempts = int(task["max_attempts"])
    caliper = float(task["caliper"])
    reps = tuple(task["representations"])

    t0 = time.perf_counter()
    train_eps, calib_eps, eval_eps = [], [], []
    if fam == "discrete":
        rep_offset = (seed - 1701) * 40
        for rep in range(40):
            p = simulation.simulate_panel(
                fam, seed=2711, countries=8, quarters=40, replicate=rep_offset + rep, role="development"
            )
            eps = _extract_event_aligned(p, replicate=rep_offset + rep)
            if rep < 20:
                train_eps.extend(eps)
            elif rep < 30:
                calib_eps.extend(eps)
            else:
                eval_eps.extend(eps)
    else:
        rep_offset = (seed - 1701) * 13
        for rep in range(13):
            p = simulation.simulate_panel(
                fam, seed=2711, countries=8, quarters=40, replicate=rep_offset + rep, role="development"
            )
            eps = _extract_episodes(p, replicate=rep_offset + rep)
            if rep < 5:
                train_eps.extend(eps)
            elif rep < 8:
                calib_eps.extend(eps)
            else:
                eval_eps.extend(eps)

    donors = _donor_pool(train_eps)
    scales = _make_edit_scales(train_eps, caliper=caliper)
    budget = interventions.EditBudget(valid=valid_draws, attempts=max_attempts)
    tr_c = np.array([e["country"] for e in train_eps])
    tr_s = np.stack([e["shape"] for e in train_eps])
    ca_s = np.stack([e["shape"] for e in calib_eps])
    ev_s = np.stack([e["shape"] for e in eval_eps])

    rep_results: dict[str, Any] = {}
    arms = (
        "B4",
        "B5",
        "B5_M",
        "B7_flip",
        "B7_flip_and_B5",
        "B7_margin",
        "B7_margin_f05",
        "B7_margin_and_B5",
        "B7_margin_and_B5M",
        "placebo_flip",
        "placebo_margin",
    )

    for rep_kind in reps:
        if rep_kind == "identity":
            ref_enc = None
        elif rep_kind == "transformer":
            ref_enc, _, _ = _fit_transformer_es(
                tr_s, seed=seed, max_epochs=max_epochs, patience=patience
            )
        else:
            raise ValueError(f"Unsupported representation: {rep_kind}")

        tr_f = _encode_batch(ref_enc, tr_s, kind=rep_kind)
        ca_f = _encode_batch(ref_enc, ca_s, kind=rep_kind)
        ev_f = _encode_batch(ref_enc, ev_s, kind=rep_kind)

        if fam == "discrete":
            chosen_k = 4
        else:
            chosen_k, _ = _inner_select_k(train_eps, tr_f, tr_s, tr_c, n_refits=3, seed=seed + 3000)

        med = prototypes.fit_observed(tr_f, tr_c, chosen_k, seed=seed, starts=10)
        ca_b, ca_ok, _ = _full_refit_b(
            tr_s, tr_c, ref_enc, med, ca_s,
            kind=rep_kind, n_refits=n_refits, max_epochs=max_epochs, patience=patience, seed=4711 + seed,
        )
        ev_b, ev_ok, _ = _full_refit_b(
            tr_s, tr_c, ref_enc, med, ev_s,
            kind=rep_kind, n_refits=n_refits, max_epochs=max_epochs, patience=patience, seed=4712 + seed,
        )

        def _collect(eps, feats, stab, e_seed):
            labels, margins = prototypes.assign(feats, med)
            rows = []
            for idx, ep in enumerate(eps):
                res = _paired_assay_episode(
                    ep,
                    encoder_model=ref_enc,
                    kind=rep_kind,
                    med_vectors=med.vectors,
                    incumbent=int(labels[idx]),
                    orig_margin=float(margins[idx]),
                    donors=donors,
                    scales=scales,
                    budget=budget,
                    edit_seed=e_seed,
                )
                rows.append(
                    {
                        "true_class": ep["label"],
                        "assigned": int(labels[idx]),
                        "margin": float(margins[idx]),
                        "stability": float(stab[idx]) if np.isfinite(stab[idx]) else None,
                        **res,
                    }
                )
            return rows

        ca_rows = _collect(calib_eps, ca_f, ca_b, 3711 + seed)
        ev_rows = _collect(eval_eps, ev_f, ev_b, 3721 + seed)
        thr = _calibrate(ca_rows)
        scored = [_score_row(r, thr) for r in ev_rows]

        def _arr(key):
            return np.array([np.nan if r[key] is None else float(r[key]) for r in ev_rows], dtype=np.float64)

        aud_flip = evaluation.pre_gate_audit(
            _arr("aud_flip"), _arr("aud_plc_flip"), np.array([s["B7_flip"][1] for s in scored], dtype=bool)
        )
        aud_mdrop = evaluation.pre_gate_audit(
            _arr("aud_mdrop"), _arr("aud_plc_mdrop"), np.array([s["B7_margin"][1] for s in scored], dtype=bool)
        )

        fid_f = _arr("fid_flip")
        fid_m = _arr("fid_mdrop")
        marg = _arr("margin")

        entry: dict[str, Any] = {
            "selected_k": int(chosen_k),
            "extraction": "event_aligned" if fam == "discrete" else "stride4_all",
            "n_eval": len(ev_rows),
            "refits_completed": {"calib": int(ca_ok), "eval": int(ev_ok)},
            "thresholds": thr,
            "native_coverage": {
                arm: float(np.mean([s[arm][1] for s in scored])) for arm in arms
            },
            "h1b_flip": {
                "n_auditable": int(aud_flip.support),
                "f_pop": None if aud_flip.mean is None else float(aud_flip.mean),
                "delta_f_xai": None if aud_flip.vs_placebo is None else float(aud_flip.vs_placebo),
            },
            "h1b_margin": {
                "n_auditable": int(aud_mdrop.support),
                "f_pop": None if aud_mdrop.mean is None else float(aud_mdrop.mean),
                "delta_f_xai": None if aud_mdrop.vs_placebo is None else float(aud_mdrop.vs_placebo),
            },
            "diagnostics": {
                "frac_flip_zero": float(np.mean(fid_f[np.isfinite(fid_f)] == 0.0)) if np.isfinite(fid_f).any() else None,
                "frac_mdrop_pos": float(np.mean(fid_m[np.isfinite(fid_m)] > 0.0)) if np.isfinite(fid_m).any() else None,
                "spearman_flip_vs_margin": _safe_spearman(fid_f, marg),
                "spearman_mdrop_vs_margin": _safe_spearman(fid_m, marg),
                "mean_gen_flip": float(np.nanmean(_arr("gen_flip"))),
                "mean_gen_mdrop": float(np.nanmean(_arr("gen_mdrop"))),
            },
        }
        if fam == "discrete":
            medoid_classes = np.array([train_eps[int(i)]["label"] for i in med.indices])
            true_cls = np.array([r["true_class"] for r in ev_rows])
            assigned = np.array([r["assigned"] for r in ev_rows])
            losses = evaluation.mismatch(true_cls, assigned, medoid_classes, data_kind="synthetic").astype(np.float64)
            n_common, curves = _matched_coverage_curves(scored, losses, arms)
            entry["classes_covered"] = int(len(np.unique(medoid_classes)))
            entry["full_mismatch"] = float(losses.mean())
            entry["n_common"] = int(n_common)
            entry["matched_curve"] = curves
            entry["native_risk"] = {
                arm: (
                    float(losses[np.array([s[arm][1] for s in scored], dtype=bool)].mean())
                    if any(s[arm][1] for s in scored)
                    else None
                )
                for arm in arms
            }
            entry["diagnostics"]["spearman_flip_vs_error"] = _safe_spearman(fid_f, losses)
            entry["diagnostics"]["spearman_mdrop_vs_error"] = _safe_spearman(fid_m, losses)

        rep_results[rep_kind] = entry

    shard = {
        "family": fam,
        "seed": seed,
        "proposal_sha256": R08_SHA256,
        "counts": {"train": len(train_eps), "calib": len(calib_eps), "eval": len(eval_eps)},
        "stamp": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "pid": os.getpid(),
            "threads": 1,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "representations": rep_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(shard, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(out_path)
    return shard


def _ms(vals: list[float | None]) -> dict[str, float | int | None]:
    arr = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not arr:
        return {"n": 0, "mean": None, "sd": None}
    return {"n": len(arr), "mean": float(np.mean(arr)), "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0}


def aggregate_shards(shards: list[dict[str, Any]], *, meta: dict[str, Any]) -> dict[str, Any]:
    by_fr: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for sh in shards:
        for rk, rv in sh["representations"].items():
            by_fr.setdefault((sh["family"], rk), []).append(rv)

    summary: dict[str, Any] = {}
    for (fam, rk), rows in sorted(by_fr.items()):
        arms = tuple(rows[0]["native_coverage"].keys())
        blk: dict[str, Any] = {
            "n_seeds": len(rows),
            "extraction": rows[0]["extraction"],
            "n_eval_mean": _ms([r["n_eval"] for r in rows]),
            "selected_k_mean": _ms([r["selected_k"] for r in rows]),
            "h1b_flip": {
                "f_pop": _ms([r["h1b_flip"]["f_pop"] for r in rows]),
                "delta_f_xai": _ms([r["h1b_flip"]["delta_f_xai"] for r in rows]),
            },
            "h1b_margin": {
                "f_pop": _ms([r["h1b_margin"]["f_pop"] for r in rows]),
                "delta_f_xai": _ms([r["h1b_margin"]["delta_f_xai"] for r in rows]),
            },
            "native_coverage": {a: _ms([r["native_coverage"][a] for r in rows]) for a in arms},
            "thresholds_mean": {
                k: _ms([r["thresholds"][k] for r in rows]) for k in rows[0]["thresholds"].keys()
            },
            "diagnostics": {
                k: _ms([r["diagnostics"][k] for r in rows]) for k in rows[0]["diagnostics"].keys()
            },
        }
        if fam == "discrete":
            blk["classes_covered"] = _ms([r["classes_covered"] for r in rows])
            blk["full_mismatch"] = _ms([r["full_mismatch"] for r in rows])
            blk["n_common"] = _ms([r["n_common"] for r in rows])
            blk["native_risk"] = {a: _ms([r["native_risk"][a] for r in rows]) for a in arms}
            blk["matched_curve"] = {
                f"{c:.1f}": {a: _ms([r["matched_curve"][f"{c:.1f}"][a] for r in rows]) for a in arms}
                for c in COVERAGES
            }
        summary.setdefault(fam, {})[rk] = blk

    return {**meta, "n_shards": len(shards), "summary": summary}


def run_benchmark(
    *,
    output_dir: Path,
    families: tuple[str, ...] = ALLOWED_FAMILIES,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    representations: tuple[str, ...] = ("identity", "transformer"),
    n_refits: int = 30,
    max_epochs: int = 80,
    patience: int = 8,
    valid_draws: int = 64,
    max_attempts: int = 512,
    caliper: float = 0.50,
    workers: int = 10,
    execute: bool = False,
) -> dict[str, Any]:
    for fam in families:
        if fam not in ALLOWED_FAMILIES:
            raise ValueError(f"Refusing non-development or sealed family: {fam}")
    tasks = [
        {
            "family": fam,
            "seed": seed,
            "shard_path": str(output_dir / "shards" / f"{fam}_s{seed}.json"),
            "representations": list(representations),
            "n_refits": n_refits,
            "max_epochs": max_epochs,
            "patience": patience,
            "valid_draws": valid_draws,
            "max_attempts": max_attempts,
            "caliper": caliper,
        }
        for fam in families
        for seed in seeds
    ]
    meta = {
        "mode": "execute" if execute else "plan",
        "protocol_context": "FG-TPL r08/v08 synthetic paired comparison: hard-flip F_i vs continuous margin-drop ΔM_i",
        "proposal_sha256": R08_SHA256,
        "families": list(families),
        "seeds": list(seeds),
        "representations": list(representations),
        "n_refits": n_refits,
        "edit_budget": {"valid": valid_draws, "attempts": max_attempts, "caliper_sd": caliper},
        "workers": workers,
        "total_units": len(tasks),
        "existing_shards": sum(1 for t in tasks if Path(t["shard_path"]).exists()),
    }
    if not execute:
        return meta

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    if workers <= 1 or len(tasks) <= 1:
        shards = [_run_unit(t) for t in tasks]
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            shards = list(ex.map(_run_unit, tasks))
    meta["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    agg = aggregate_shards(shards, meta=meta)
    (output_dir / "summary.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    return agg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired flip vs margin-drop faithfulness benchmark (plan by default).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--n-refits", type=int, default=30)
    parser.add_argument("--valid-draws", type=int, default=64)
    parser.add_argument("--max-attempts", type=int, default=512)
    parser.add_argument("--caliper", type=float, default=0.50)
    args = parser.parse_args(argv)
    out = run_benchmark(
        output_dir=args.output_dir.resolve(),
        workers=args.workers,
        n_refits=args.n_refits,
        valid_draws=args.valid_draws,
        max_attempts=args.max_attempts,
        caliper=args.caliper,
        execute=args.execute,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
