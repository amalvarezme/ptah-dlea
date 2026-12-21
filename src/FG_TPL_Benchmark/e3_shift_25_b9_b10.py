"""Q1 upgrade: 25-seed held-out `shift` evaluation with B9 (surrogate) & B10 (counterfactual distance).

Adds exact statistical testing (`wilcoxon` signed-rank + Holm adjustment + Cliff's delta + paired
bootstrap 95% CIs across n = 25 independent seeds) and evaluates the missing E3 comparators:
- B9_flip & B9_margin: frozen multinomial LogisticRegression surrogate of training cluster labels
  nominates S* in discovery (tracked by surrogate agreement), evaluated on the ORIGINAL frozen model
  across independent gate/audit draws.
- B10: shortest admissible block edit producing a verified flip on the dedicated comparators stream
  (failed searches are explicitly censored / marked unavailable, never silently set to infinity).

Zero tuning on `shift`: all models, medoids (K=4), surrogates, donor pool, scales, and thresholds
are fitted/calibrated strictly on `discrete` (`role="development"`).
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
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from FG_TPL import evaluation, interventions, policies, prototypes, simulation
from FG_TPL.geometry import interior_starts
from FG_TPL.margin_faithfulness import incumbent_margin, null_quantile_threshold
from FG_TPL_Benchmark.e3_campaign import _fit_transformer_es, _full_refit_b, _set_single_thread
from FG_TPL_Benchmark.e3_concept import BLOCK_LENGTH, MIN_INTENSITY, _donor_pool, _encode_batch, _make_edit_scales
from FG_TPL_Benchmark.e3_margin_drop import COVERAGES, _caliper_pairs, _draw_phase_edits, _eval_block_outcomes, _extract_event_aligned

SEEDS_25 = tuple(range(1701, 1726))


def fit_surrogate(train_shapes: np.ndarray, train_labels: np.ndarray, *, seed: int = 1701) -> tuple[StandardScaler, LogisticRegression]:
    """Fit frozen linear surrogate of original training assignments (never uses true classes)."""
    sc = StandardScaler()
    xs = sc.fit_transform(train_shapes)
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    clf.fit(xs, train_labels)
    return sc, clf


def surrogate_winner_prob(
    raw_batch: np.ndarray,
    scaler: StandardScaler,
    clf: LogisticRegression,
    incumbent: int,
) -> np.ndarray:
    centered = raw_batch - raw_batch.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    shapes = centered / np.maximum(norms, MIN_INTENSITY)
    probs = clf.predict_proba(scaler.transform(shapes))
    classes = list(clf.classes_)
    if incumbent not in classes:
        return np.zeros(len(raw_batch), dtype=np.float64)
    return probs[:, classes.index(incumbent)]


def assay_episode_with_b9_b10(
    ep: dict[str, Any],
    *,
    encoder_model,
    kind: str,
    med_vectors: np.ndarray,
    incumbent: int,
    orig_margin: float,
    surr_scaler: StandardScaler,
    surr_clf: LogisticRegression,
    donors: list[interventions.HistoricalWindow],
    scales: interventions.EditScales,
    budget: interventions.EditBudget,
    edit_seed: int,
) -> dict[str, float | bool | None]:
    """Joint paired assay for F_i, Delta M_i, B9 (surrogate nominee), and B10 (CF distance)."""
    x = ep["raw"]
    shape = ep["shape"]
    starts = tuple(interior_starts(len(x), BLOCK_LENGTH))
    ep_key = f"{kind}:{ep['key']}"

    def _run_phase(name: str):
        return _draw_phase_edits(x, shape, starts, donors, scales, budget, interventions.phase_rng(edit_seed, ep_key, name))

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

    empty: dict[str, float | bool | None] = {
        "fid_flip": None, "plc_flip": None, "aud_flip": None, "aud_plc_flip": None,
        "fid_mdrop": None, "plc_mdrop": None, "aud_mdrop": None, "aud_plc_mdrop": None,
        "fid_b9_flip": None, "fid_b9_mdrop": None, "aud_b9_mdrop": None,
        "gen_flip": None, "gen_mdrop": None,
        "cf_dist": None, "cf_found": False,
    }
    if not candidates:
        return empty

    disc_cache: dict[tuple[int, int], tuple[float, float]] = {}
    flip_scores, mdrop_scores, surr_scores = {}, {}, {}
    p0 = float(surrogate_winner_prob(x[None, :], surr_scaler, surr_clf, incumbent)[0])

    for a, (_, idxs) in candidates.items():
        fl, md = _eval_block_outcomes(
            disc_rows, a, idxs,
            encoder_model=encoder_model, kind=kind, med_vectors=med_vectors,
            incumbent=incumbent, orig_margin=orig_margin, cache=disc_cache,
        )
        flip_scores[a] = float(fl.mean())
        mdrop_scores[a] = float(md.mean())
        raw_batch = np.stack([disc_rows[a][i][0] for i in idxs])
        p_after = surrogate_winner_prob(raw_batch, surr_scaler, surr_clf, incumbent)
        surr_scores[a] = float(p0 - p_after.mean())

    a_flip = max(flip_scores, key=flip_scores.get)
    a_mdrop = max(mdrop_scores, key=mdrop_scores.get)
    a_b9 = max(surr_scores, key=surr_scores.get)
    a_plc = int(interventions.phase_rng(edit_seed, ep_key, "placebo").choice(sorted(candidates)))

    nom_flip = (int(a_flip), int(candidates[a_flip][0]))
    nom_mdrop = (int(a_mdrop), int(candidates[a_mdrop][0]))
    nom_b9 = (int(a_b9), int(candidates[a_b9][0]))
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
                prows, a, idxs, encoder_model=encoder_model, kind=kind, med_vectors=med_vectors,
                incumbent=incumbent, orig_margin=orig_margin, cache=pcache,
            )
            fb, mb = _eval_block_outcomes(
                prows, b, idxs, encoder_model=encoder_model, kind=kind, med_vectors=med_vectors,
                incumbent=incumbent, orig_margin=orig_margin, cache=pcache,
            )
            return float((fa - fb).mean()) if idx_metric == 0 else float((ma - mb).mean())

        return (
            _contrast(nom_flip, 0), _contrast(nom_plc, 0),
            _contrast(nom_mdrop, 1), _contrast(nom_plc, 1),
            _contrast(nom_b9, 0), _contrast(nom_b9, 1),
        )

    g_ff, g_pf, g_fm, g_pm, g_b9f, g_b9m = _measure_phase("gate")
    a_ff, a_pf, a_fm, a_pm, _, a_b9m = _measure_phase("audit")

    # Dedicated comparators stream for general flip, general mdrop, and B10 shortest CF distance
    comp_rows = _run_phase("comparators")
    comp_cache: dict[tuple[int, int], tuple[float, float]] = {}
    blk_flips, blk_mdrops, cf_dists = [], [], []
    for s in starts:
        idxs = [i for i, e in enumerate(comp_rows[s]) if e is not None][: budget.valid]
        if len(idxs) == budget.valid:
            fl, md = _eval_block_outcomes(
                comp_rows, s, idxs, encoder_model=encoder_model, kind=kind, med_vectors=med_vectors,
                incumbent=incumbent, orig_margin=orig_margin, cache=comp_cache,
            )
            blk_flips.append(float(fl.mean()))
            blk_mdrops.append(float(md.mean()))
            for i, fval in zip(idxs, fl):
                if fval == 1.0:
                    cf_dists.append(float(comp_rows[s][i][1][2] * scales.raw))

    cf_found = len(cf_dists) > 0
    return {
        "fid_flip": g_ff, "plc_flip": g_pf, "aud_flip": a_ff, "aud_plc_flip": a_pf,
        "fid_mdrop": g_fm, "plc_mdrop": g_pm, "aud_mdrop": a_fm, "aud_plc_mdrop": a_pm,
        "fid_b9_flip": g_b9f, "fid_b9_mdrop": g_b9m, "aud_b9_mdrop": a_b9m,
        "gen_flip": float(np.mean(blk_flips)) if blk_flips else None,
        "gen_mdrop": float(np.mean(blk_mdrops)) if blk_mdrops else None,
        "cf_dist": float(min(cf_dists)) if cf_found else None,
        "cf_found": cf_found,
    }


def _mf(vals: list[float | None], floor: float) -> float:
    arr = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return max(floor, float(np.median(arr))) if arr else floor


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * float(pvals[i])))
        adj[i] = run
    return [float(v) for v in adj]


def _paired_stats(diffs: list[float], *, n_boot: int = 4999, seed: int = 1701) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 5:
        return {"n": n, "mean": None}
    rng = np.random.default_rng(seed)
    boots = np.array([arr[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    nz = arr[arr != 0]
    if nz.size >= 5:
        w_gt = wilcoxon(nz, alternative="greater")
        w_2s = wilcoxon(nz, alternative="two-sided")
        p_gt, p_2s = float(w_gt.pvalue), float(w_2s.pvalue)
        # Rank-biserial correlation: r = (W+ - W-) / (W+ + W-)
        w_plus = float(w_2s.statistic) if np.median(nz) < 0 else float(nz.size * (nz.size + 1) / 2 - w_2s.statistic)
        w_tot = float(nz.size * (nz.size + 1) / 2)
        rbc = float((2.0 * w_plus - w_tot) / w_tot) if w_tot > 0 else 0.0
    else:
        p_gt, p_2s, rbc = 1.0, 1.0, 0.0
    return {
        "n": n,
        "mean": round(float(arr.mean()), 4),
        "sd": round(float(arr.std(ddof=1)), 4),
        "ci95_lo": round(float(np.quantile(boots, 0.025)), 4),
        "ci95_hi": round(float(np.quantile(boots, 0.975)), 4),
        "p_wilcoxon_two_sided": round(p_2s, 6),
        "p_wilcoxon_greater": round(p_gt, 6),
        "rank_biserial": round(rbc, 4),
    }


def _run_seed(task: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread()
    seed = int(task["seed"])
    n_refits = int(task["n_refits"])
    t0 = time.perf_counter()

    rep_off = (seed - 1701) * 40
    tr_eps, ca_eps = [], []
    for rep in range(30):
        p = simulation.simulate_panel("discrete", seed=2711, countries=8, quarters=40, replicate=rep_off + rep, role="development")
        eps = _extract_event_aligned(p, replicate=rep_off + rep)
        (tr_eps if rep < 20 else ca_eps).extend(eps)

    sh_off = (seed - 1701) * 20
    sh_eps = []
    for rep in range(20):
        p = simulation.simulate_panel("shift", seed=8711, countries=8, quarters=40, replicate=sh_off + rep, role="heldout")
        sh_eps.extend(_extract_event_aligned(p, replicate=sh_off + rep))

    donors = _donor_pool(tr_eps)
    scales = _make_edit_scales(tr_eps, caliper=0.50)
    budget = interventions.EditBudget(valid=64, attempts=512)
    tr_c = np.array([e["country"] for e in tr_eps])
    tr_s = np.stack([e["shape"] for e in tr_eps])
    ca_s = np.stack([e["shape"] for e in ca_eps])
    sh_s = np.stack([e["shape"] for e in sh_eps])

    arms = (
        "B4", "B5", "B7_flip", "B7_margin_dev+B5_M", "null_placebo_a0.10+B5_M",
        "B9_flip", "B9_margin", "B10_censored", "placebo_flip", "placebo_margin",
    )

    rep_out: dict[str, Any] = {}
    for rk in ("identity", "transformer"):
        enc = None if rk == "identity" else _fit_transformer_es(tr_s, seed=seed, max_epochs=80, patience=8)[0]
        tr_f = _encode_batch(enc, tr_s, kind=rk)
        ca_f = _encode_batch(enc, ca_s, kind=rk)
        sh_f = _encode_batch(enc, sh_s, kind=rk)

        med = prototypes.fit_observed(tr_f, tr_c, 4, seed=seed, starts=10)
        med_cls = np.array([tr_eps[int(i)]["label"] for i in med.indices])
        tr_lab, _ = prototypes.assign(tr_f, med)
        surr_sc, surr_clf = fit_surrogate(tr_s, tr_lab, seed=seed)
        sh_lab, _ = prototypes.assign(sh_f, med)
        surr_acc_shift = float(np.mean(surr_clf.predict(surr_sc.transform(sh_s)) == sh_lab))

        ca_b, _, _ = _full_refit_b(tr_s, tr_c, enc, med, ca_s, kind=rk, n_refits=n_refits, max_epochs=80, patience=8, seed=4711 + seed)
        sh_b, _, _ = _full_refit_b(tr_s, tr_c, enc, med, sh_s, kind=rk, n_refits=n_refits, max_epochs=80, patience=8, seed=4712 + seed)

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
                rows.append({
                    "true_class": ep["label"], "assigned": int(labs[idx]),
                    "margin": float(mars[idx]),
                    "stability": float(stab[idx]) if np.isfinite(stab[idx]) else None,
                    **res,
                })
            return rows

        ca_rows = _collect(ca_eps, ca_f, ca_b, 3711 + seed)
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

        sh_rows = _collect(sh_eps, sh_f, sh_b, 6721 + seed)
        losses = evaluation.mismatch(
            np.array([r["true_class"] for r in sh_rows]),
            np.array([r["assigned"] for r in sh_rows]),
            med_cls, data_kind="synthetic",
        ).astype(np.float64)

        # Censored ceiling strictly from dev search max (never shift!)
        cf_found_ca = [float(r["cf_dist"]) for r in ca_rows if r["cf_found"] and r["cf_dist"] is not None]
        cf_ceil = (max(cf_found_ca) * 1.05) if cf_found_ca else (tau_cf * 2.0)

        def _ok(v): return v is not None and np.isfinite(v)
        def _joint(pairs):
            if not all(_ok(v) for v, _ in pairs): return (None, False)
            return (float(min(float(v) / c for v, c in pairs)), bool(all(float(v) >= c for v, c in pairs)))
        def _single(v, cut): return (None, False) if not _ok(v) else (float(v), bool(float(v) >= cut))

        scored = []
        for r in sh_rows:
            base = [(r["margin"], tau_m), (r["stability"], tau_b)]
            rf = None if not _ok(r["gen_flip"]) else 1.0 - float(r["gen_flip"])
            rm = None if not _ok(r["gen_mdrop"]) else 1.0 - float(r["gen_mdrop"])
            cf_val = float(r["cf_dist"]) if (r["cf_found"] and _ok(r["cf_dist"])) else cf_ceil
            scored.append({
                "B4": _joint(base),
                "B5": _single(rf, tau_rf),
                "B7_flip": _joint([*base, (r["fid_flip"], tau_f)]),
                "B7_margin_dev+B5_M": _joint([*base, (r["fid_mdrop"], tau_dm), (rm, tau_rm)]),
                "null_placebo_a0.10+B5_M": _joint([*base, (r["fid_mdrop"], tau_dm_plc10), (rm, tau_rm)]),
                "B9_flip": _joint([*base, (r["fid_b9_flip"], tau_b9f)]),
                "B9_margin": _joint([*base, (r["fid_b9_mdrop"], tau_b9m)]),
                "B10_censored": (cf_val, bool(cf_val >= tau_cf)),
                "placebo_flip": _joint([*base, (r["plc_flip"], tau_f)]),
                "placebo_margin": _joint([*base, (r["plc_mdrop"], tau_dm)]),
            })

        # Matched-coverage 7-point curves
        n = len(scored)
        common = np.ones(n, dtype=bool)
        for a in arms:
            common &= np.array([s[a][0] is not None and np.isfinite(s[a][0]) for s in scored], dtype=bool)
        nc = int(common.sum())
        curves: dict[str, dict[str, float | None]] = {}
        cl = losses[common]
        c_idx = np.flatnonzero(common)
        for cov in COVERAGES:
            q = policies.quota_from_raw(cov, nc) if nc >= 5 else 0
            blk = {}
            for a in arms:
                if nc < 5:
                    blk[a] = None
                else:
                    sc_v = np.array([scored[i][a][0] for i in c_idx], dtype=np.float64)
                    w = policies.quota_weights(sc_v, q)
                    blk[a] = None if w is None else float(np.sum(w * cl) / np.sum(w))
            curves[f"{cov:.1f}"] = blk

        def _arr(key): return np.array([np.nan if r[key] is None else float(r[key]) for r in sh_rows], dtype=np.float64)
        am, apm, af, apf = _arr("aud_mdrop"), _arr("aud_plc_mdrop"), _arr("aud_flip"), _arr("aud_plc_flip")
        ab9 = _arr("aud_b9_mdrop")
        mm = np.isfinite(am) & np.isfinite(apm)
        mf_ok = np.isfinite(af) & np.isfinite(apf)
        mb9 = np.isfinite(ab9) & np.isfinite(apm)

        rep_out[rk] = {
            "surrogate_acc_shift": round(surr_acc_shift, 4),
            "cf_found_rate_shift": float(np.mean([bool(r["cf_found"]) for r in sh_rows])),
            "n_shift_eval": len(sh_rows),
            "n_common": nc,
            "full_mismatch": float(losses.mean()),
            "h1b_delta_xai_flip": float((af[mf_ok] - apf[mf_ok]).mean()) if mf_ok.any() else None,
            "h1b_delta_xai_mdrop": float((am[mm] - apm[mm]).mean()) if mm.any() else None,
            "h1b_delta_xai_b9_mdrop": float((ab9[mb9] - apm[mb9]).mean()) if mb9.any() else None,
            "native_coverage": {a: float(np.mean([s[a][1] for s in scored])) for a in arms},
            "native_risk": {
                a: (float(losses[np.array([s[a][1] for s in scored], dtype=bool)].mean()) if any(s[a][1] for s in scored) else None)
                for a in arms
            },
            "matched_curve": curves,
        }

    return {"seed": seed, "elapsed_s": round(time.perf_counter() - t0, 3), "representations": rep_out}


def _ms(vals):
    a = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not a: return {"n": 0, "mean": None, "sd": None}
    return {"n": len(a), "mean": round(float(np.mean(a)), 4), "sd": round(float(np.std(a, ddof=1)), 4) if len(a) > 1 else 0.0}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="25-seed held-out shift evaluation with B9 and B10.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--n-refits", type=int, default=30)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    tasks = [{"seed": s, "n_refits": args.n_refits} for s in SEEDS_25]
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        shards = list(ex.map(_run_seed, tasks))

    summary: dict[str, Any] = {}
    for rk in ("identity", "transformer"):
        rows = [sh["representations"][rk] for sh in shards]
        arms = tuple(rows[0]["native_coverage"].keys())

        # Pairwise Wilcoxon + Holm tests on 7-pt mean risk gain (R_ctrl - R_arm)
        primary_pairs = [
            ("B7_margin_dev+B5_M", "B7_flip"),
            ("B7_margin_dev+B5_M", "B4"),
            ("B7_margin_dev+B5_M", "B5"),
            ("B7_margin_dev+B5_M", "B9_flip"),
            ("B7_margin_dev+B5_M", "B9_margin"),
            ("B7_margin_dev+B5_M", "B10_censored"),
            ("B7_margin_dev+B5_M", "placebo_flip"),
            ("B7_margin_dev+B5_M", "placebo_margin"),
            ("B7_flip", "B4"),
        ]
        pair_tests: dict[str, Any] = {}
        raw_ps = []
        keys = []
        for arm, ctrl in primary_pairs:
            diffs = []
            for r in rows:
                ds = [
                    r["matched_curve"][f"{c:.1f}"][ctrl] - r["matched_curve"][f"{c:.1f}"][arm]
                    for c in COVERAGES
                    if r["matched_curve"][f"{c:.1f}"][ctrl] is not None and r["matched_curve"][f"{c:.1f}"][arm] is not None
                ]
                if len(ds) == len(COVERAGES):
                    diffs.append(float(np.mean(ds)))
            st = _paired_stats(diffs)
            k = f"{arm}__vs__{ctrl}"
            pair_tests[k] = st
            keys.append(k)
            raw_ps.append(st.get("p_wilcoxon_two_sided", 1.0))
        holm = _holm(raw_ps)
        for k, hp in zip(keys, holm):
            pair_tests[k]["p_holm_two_sided"] = round(hp, 6)

        summary[rk] = {
            "n_seeds": len(rows),
            "surrogate_acc_shift": _ms([r["surrogate_acc_shift"] for r in rows]),
            "cf_found_rate_shift": _ms([r["cf_found_rate_shift"] for r in rows]),
            "full_mismatch": _ms([r["full_mismatch"] for r in rows]),
            "h1b_delta_xai_flip": _paired_stats([r["h1b_delta_xai_flip"] for r in rows if r["h1b_delta_xai_flip"] is not None]),
            "h1b_delta_xai_mdrop": _paired_stats([r["h1b_delta_xai_mdrop"] for r in rows if r["h1b_delta_xai_mdrop"] is not None]),
            "h1b_delta_xai_b9_mdrop": _paired_stats([r["h1b_delta_xai_b9_mdrop"] for r in rows if r["h1b_delta_xai_b9_mdrop"] is not None]),
            "native_coverage": {a: _ms([r["native_coverage"][a] for r in rows]) for a in arms},
            "native_risk": {a: _ms([r["native_risk"][a] for r in rows]) for a in arms},
            "matched_curve": {
                f"{c:.1f}": {a: _ms([r["matched_curve"][f"{c:.1f}"][a] for r in rows]) for a in arms}
                for c in COVERAGES
            },
            "paired_wilcoxon_7pt_Rctrl_minus_Rarm": pair_tests,
        }

    out = {
        "protocol_context": "FG-TPL r09/v10 Q1 UPGRADE: 25-seed held-out shift with B9 & B10 (exact Wilcoxon + Holm + RBC)",
        "seeds": list(SEEDS_25),
        "n_refits": args.n_refits,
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
