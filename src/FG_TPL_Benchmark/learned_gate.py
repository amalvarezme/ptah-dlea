"""Learned reliability gate: does the FG-TPL margin-drop signal add value to a learned gate? (S3 of fgtpl-gate-v2).

Pre-declared design (written to `declaration.json` before any panel is simulated):

- Per-episode rows come from the `xai_baselines` assay (same panels, seeds, encoders, medoids, donors,
  edit scales, phase-disjoint draw streams and edit seeds), for the discrete *calibration* split and the
  held-out *shift* split, for both encoders.  `_collect_seed_rows` mirrors the setup of
  `xai_baselines._run_seed` by calling the same helpers; `xai_baselines.py` is not modified.
- Features: margin, stability, md (margin-drop contrast of the margin-drop nominee), sh (Shapley
  contrast), ig (IG contrast), resistance (1 - generic margin-drop sensitivity).
- Learned score: standardized-feature L2 logistic regression predicting y = 1 - mismatch.  Arms:
  L2 [margin, stability]; L2+MD [+ md, resistance]; L2+SH [+ sh, resistance]; L2+IG [+ ig, resistance].
  Fitted on the calibration rows of the training fold and applied to shift rows of the other fold
  (2-fold cross-fitting by seed).  Existing arms B4 and FGTPL_margin_drop (min-ratio) are scored on the
  same common rows.  Rows with any missing feature are dropped for all arms.
- Risk: matched-coverage mismatch risk (`policies.quota_weights`) at coverages 0.3..0.9, averaged per seed.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from FG_TPL import evaluation, interventions, prototypes, simulation
from FG_TPL import policies
from FG_TPL_Benchmark.e3_campaign import _fit_transformer_es, _full_refit_b, _set_single_thread
from FG_TPL_Benchmark.e3_concept import _donor_pool, _encode_batch, _make_edit_scales
from FG_TPL_Benchmark.e3_margin_drop import COVERAGES
from FG_TPL_Benchmark.e3_shift_25_b9_b10 import SEEDS_25, _holm, _mf, _ms, _paired_stats
from FG_TPL_Benchmark.xai_baselines import _extract_with_events, _joint, assay_episode

FOLD_A = tuple(range(1701, 1713))
FOLD_B = tuple(range(1713, 1726))
FOLDS = {"A": FOLD_A, "B": FOLD_B}
FEATURES = ("margin", "stability", "md", "sh", "ig", "resistance")
LEARNED_ARMS: dict[str, tuple[str, ...]] = {
    "L2": ("margin", "stability"),
    "L2+MD": ("margin", "stability", "md", "resistance"),
    "L2+SH": ("margin", "stability", "sh", "resistance"),
    "L2+IG": ("margin", "stability", "ig", "resistance"),
}
EXISTING_ARMS = ("B4", "FGTPL_margin_drop")
ALL_ARMS = (*LEARNED_ARMS, *EXISTING_ARMS)
MODEL = {"estimator": "sklearn LogisticRegression", "penalty": "l2 (sklearn default)", "C": "1.0 (sklearn default; left unset because 1.10 deprecates C)", "solver": "lbfgs",
         "max_iter": 1000, "random_state": 0, "standardization": "means/SDs of the fitting rows only (SD 0 -> 1)"}
PRIMARY = ("L2", "L2+MD")  # risk(L2) - risk(L2+MD), one-sided greater
SECONDARY = (("L2+SH", "L2+MD"), ("L2+IG", "L2+MD"), ("B4", "L2+MD"), ("FGTPL_margin_drop", "L2+MD"))  # risk(a) - risk(b), two-sided
HYPOTHESIS = (
    "The faithfulness signal 'adds value to a learned gate' for an encoder iff the per-seed mean over coverages "
    "0.3..0.9 of risk(L2) - risk(L2+MD) has mean > 0 and Holm p < 0.05 (one-sided Wilcoxon over 25 seeds, "
    "Holm over the two encoders)."
)


# ---------------------------------------------------------------------------------------------------
# per-episode rows
# ---------------------------------------------------------------------------------------------------
def _collect_seed_rows(task: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Per-episode rows (calibration and shift sets) of one seed, per encoder; mirrors `xai_baselines._run_seed`."""
    _set_single_thread()
    seed = int(task["seed"])
    n_refits, vd, ma, me = int(task["n_refits"]), int(task["valid_draws"]), int(task["max_attempts"]), task["max_episodes"]

    off = (seed - 1701) * 40
    tr_eps, ca_eps = [], []
    for rep in range(40):
        p = simulation.simulate_panel("discrete", seed=2711, countries=8, quarters=40, replicate=off + rep, role="development")
        eps = _extract_with_events(p, replicate=off + rep)
        if rep < 20:
            tr_eps.extend(eps)
        elif rep < 30:
            ca_eps.extend(eps)
    sh_off = (seed - 1701) * 20
    sh_eps = []
    for rep in range(20):
        p = simulation.simulate_panel("shift", seed=8711, countries=8, quarters=40, replicate=sh_off + rep, role="heldout")
        sh_eps.extend(_extract_with_events(p, replicate=sh_off + rep))
    if me is not None:
        ca_eps, sh_eps = ca_eps[:me], sh_eps[:me]

    donors = _donor_pool(tr_eps)
    scales = _make_edit_scales(tr_eps, caliper=0.50)
    budget = interventions.EditBudget(valid=vd, attempts=ma)
    tr_c = np.array([e["country"] for e in tr_eps])
    tr_s = np.stack([e["shape"] for e in tr_eps])
    ca_s, sh_s = (np.stack([e["shape"] for e in s]) for s in (ca_eps, sh_eps))
    ig_baseline = tr_s.mean(axis=0)

    out: dict[str, list[dict[str, Any]]] = {}
    for rk in task["representations"]:
        enc = None if rk == "identity" else _fit_transformer_es(tr_s, seed=seed, max_epochs=80, patience=8)[0]
        tr_f, ca_f, sh_f = (_encode_batch(enc, s, kind=rk) for s in (tr_s, ca_s, sh_s))
        med = prototypes.fit_observed(tr_f, tr_c, 4, seed=seed, starts=10)
        med_cls = np.array([tr_eps[int(i)]["label"] for i in med.indices])
        ca_b, _, _ = _full_refit_b(tr_s, tr_c, enc, med, ca_s, kind=rk, n_refits=n_refits, max_epochs=80, patience=8, seed=4711 + seed)
        sh_b, _, _ = _full_refit_b(tr_s, tr_c, enc, med, sh_s, kind=rk, n_refits=n_refits, max_epochs=80, patience=8, seed=4712 + seed)

        def _collect(eps, feats, stab, e_seed):
            labs, mars = prototypes.assign(feats, med)
            losses = evaluation.mismatch(np.array([e["label"] for e in eps]), np.asarray(labs), med_cls,
                                         data_kind="synthetic").astype(np.float64)
            rows = []
            for i, ep in enumerate(eps):
                res = assay_episode(
                    ep, encoder_model=enc, kind=rk, med_vectors=med.vectors, incumbent=int(labs[i]),
                    orig_margin=float(mars[i]), donors=donors, scales=scales, budget=budget, edit_seed=e_seed,
                    ig_baseline=ig_baseline, ig_steps=int(task["ig_steps"]),
                )
                st = None if stab is None or not np.isfinite(stab[i]) else float(stab[i])
                av = res["available"]
                gm = res.get("gen_mdrop") if av else None
                rows.append({
                    "seed": seed, "encoder": rk, "margin": float(mars[i]), "stability": st,
                    "md": res["score"]["margin_drop"] if av else None,
                    "sh": res["score"]["shapley"] if av else None,
                    "ig": res["score"]["integrated_gradients"] if av else None,
                    "resistance": None if gm is None else 1.0 - float(gm),
                    "loss": float(losses[i]),
                })
            return rows

        ca_rows = _collect(ca_eps, ca_f, ca_b, 3711 + seed)
        sh_rows = _collect(sh_eps, sh_f, sh_b, 6721 + seed)

        # thresholds exactly as xai_baselines (medians on the calibration split, existing floors)
        tau_m = _mf([r["margin"] for r in ca_rows], 0.05)
        tau_b = _mf([r["stability"] for r in ca_rows], 0.05)
        tau_rm = _mf([r["resistance"] for r in ca_rows], 1e-4)
        tau_md = _mf([r["md"] for r in ca_rows], 1e-4)
        for set_name, rows in (("calibration", ca_rows), ("shift", sh_rows)):
            for r in rows:
                base = [(r["margin"], tau_m), (r["stability"], tau_b)]
                r["set"] = set_name
                r["b4"] = _joint(base)[0]
                r["fgtpl"] = _joint([*base, (r["md"], tau_md), (r["resistance"], tau_rm)])[0]
        out[rk] = [*ca_rows, *sh_rows]
    return out


# ---------------------------------------------------------------------------------------------------
# common rows, learned scores, cross-fitting
# ---------------------------------------------------------------------------------------------------
def _finite(v) -> bool:
    return v is not None and bool(np.isfinite(v))


def common_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Drop rows with any missing feature, existing-arm score or loss (common to all arms)."""
    keep = [r for r in rows if all(_finite(r.get(k)) for k in (*FEATURES, "b4", "fgtpl", "loss"))]
    return keep, len(rows) - len(keep)


def fit_logistic(X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Standardize with the fitting rows' mean/SD only, then fit the L2 logistic model."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mean = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mean) / sd
    if len(np.unique(y)) < 2:  # degenerate fold: constant score
        return {"mean": mean, "sd": sd, "coef": np.zeros(X.shape[1]), "intercept": 0.0, "n_fit": int(len(y)), "constant": True}
    clf = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=0).fit(Z, y.astype(int))
    return {"mean": mean, "sd": sd, "coef": clf.coef_[0].copy(), "intercept": float(clf.intercept_[0]),
            "n_fit": int(len(y)), "constant": False}


def predict_logistic(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    Z = (np.asarray(X, dtype=np.float64) - model["mean"]) / model["sd"]
    return 1.0 / (1.0 + np.exp(-(Z @ model["coef"] + model["intercept"])))


def _matrix(rows, feats):
    return np.array([[r[f] for f in feats] for r in rows], dtype=np.float64)


def cross_fit(
    cal_rows: list[dict[str, Any]], shift_rows: list[dict[str, Any]], folds: dict[str, tuple[int, ...]] = FOLDS,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Scores of every shift row per learned arm; a seed's rows are scored only by a model fitted on the other folds.

    `cal_rows`/`shift_rows` must already be the common rows of one encoder.  Returns (scores, info) where info records
    per fold the fitting seeds, scored seeds, row counts and standardized coefficients.
    """
    scores = {a: np.full(len(shift_rows), np.nan) for a in LEARNED_ARMS}
    info: dict[str, Any] = {}
    for name, held in folds.items():
        held = set(held)
        fit_rows = [r for r in cal_rows if r["seed"] not in held]
        idx = [i for i, r in enumerate(shift_rows) if r["seed"] in held]
        info[name] = {"scored_seeds": sorted({shift_rows[i]["seed"] for i in idx}),
                      "fit_seeds": sorted({r["seed"] for r in fit_rows}), "n_fit_rows": len(fit_rows),
                      "n_scored_rows": len(idx), "models": {}}
        if not fit_rows or not idx:
            continue
        y = 1.0 - np.array([r["loss"] for r in fit_rows])
        for arm, feats in LEARNED_ARMS.items():
            m = fit_logistic(_matrix(fit_rows, feats), y)
            scores[arm][idx] = predict_logistic(m, _matrix([shift_rows[i] for i in idx], feats))
            info[name]["models"][arm] = {"features": list(feats), "standardized_coef": [round(float(c), 6) for c in m["coef"]],
                                         "intercept": round(m["intercept"], 6), "constant_score": m["constant"]}
    return scores, info


# ---------------------------------------------------------------------------------------------------
# risk and statistics
# ---------------------------------------------------------------------------------------------------
def seed_risks(scores: dict[str, np.ndarray], losses: np.ndarray) -> dict[str, dict[str, float | None]]:
    """Matched-coverage risk per arm and coverage over the (common) rows of one seed."""
    n = len(losses)
    out: dict[str, dict[str, float | None]] = {f"{c:.1f}": {} for c in COVERAGES}
    for cov in COVERAGES:
        quota = policies.quota_from_raw(cov, n) if n >= 5 else 0
        for arm, s in scores.items():
            w = policies.quota_weights(np.asarray(s, dtype=float), quota) if n >= 5 else None
            out[f"{cov:.1f}"][arm] = None if w is None else float(np.sum(w * losses) / np.sum(w))
    return out


def _seed_mean(curve: dict[str, dict[str, float | None]], arm: str) -> float | None:
    vals = [curve[f"{c:.1f}"][arm] for c in COVERAGES]
    return float(np.mean(vals)) if all(v is not None for v in vals) else None


def evaluate_encoder(rows: list[dict[str, Any]], folds: dict[str, tuple[int, ...]] = FOLDS) -> dict[str, Any]:
    """Cross-fitted learned-gate evaluation for one encoder from its pooled per-episode rows."""
    cal_all = [r for r in rows if r["set"] == "calibration"]
    sh_all = [r for r in rows if r["set"] == "shift"]
    cal, n_drop_cal = common_rows(cal_all)
    sh, n_drop_sh = common_rows(sh_all)
    scores, info = cross_fit(cal, sh, folds)
    all_scores = {**scores, "B4": np.array([r["b4"] for r in sh]), "FGTPL_margin_drop": np.array([r["fgtpl"] for r in sh])}
    seeds = sorted({r["seed"] for r in sh})
    per_seed: dict[int, dict[str, float | None]] = {}
    curves: dict[int, Any] = {}
    for s in seeds:
        ix = np.array([i for i, r in enumerate(sh) if r["seed"] == s])
        c = seed_risks({a: v[ix] for a, v in all_scores.items()}, np.array([sh[i]["loss"] for i in ix]))
        curves[s] = c
        per_seed[s] = {a: _seed_mean(c, a) for a in ALL_ARMS}
    return {
        "rows_dropped": {"calibration": n_drop_cal, "shift": n_drop_sh},
        "rows_kept": {"calibration": len(cal), "shift": len(sh)},
        "folds": info,
        "per_seed_risk": {str(s): v for s, v in per_seed.items()},
        "mean_risk": {a: _ms([per_seed[s][a] for s in seeds]) for a in ALL_ARMS},
        "mean_risk_by_coverage": {f"{c:.1f}": {a: _ms([curves[s][f"{c:.1f}"][a] for s in seeds]) for a in ALL_ARMS} for c in COVERAGES},
        "full_shift_mismatch": float(np.mean([r["loss"] for r in sh])) if sh else None,
    }


def _diffs(per_seed: dict[str, dict[str, float | None]], a: str, b: str) -> list[float]:
    return [v[a] - v[b] for v in per_seed.values() if v[a] is not None and v[b] is not None]


def statistics(per_encoder: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Primary (one-sided, Holm over encoders) and secondary (two-sided, Holm over the four contrasts per encoder)."""
    encs = list(per_encoder)
    prim = {e: _paired_stats(_diffs(per_encoder[e]["per_seed_risk"], *PRIMARY)) for e in encs}
    holm = _holm([prim[e].get("p_wilcoxon_greater", 1.0) for e in encs])
    primary = {}
    for e, hp in zip(encs, holm):
        st = dict(prim[e])
        st["p_holm_greater"] = round(hp, 6)
        st["adds_value"] = bool(st.get("mean") is not None and st["mean"] > 0 and hp < 0.05)
        primary[e] = st
    secondary = {}
    for e in encs:
        sts = {f"{a}_minus_{b}": _paired_stats(_diffs(per_encoder[e]["per_seed_risk"], a, b)) for a, b in SECONDARY}
        hp = _holm([s.get("p_wilcoxon_two_sided", 1.0) for s in sts.values()])
        for (k, s), h in zip(sts.items(), hp):
            s["p_holm_two_sided"] = round(h, 6)
        secondary[e] = sts
    return {"primary_risk_L2_minus_L2+MD": primary, "secondary_risk_a_minus_b_two_sided": secondary}


def aggregate(rows_by_encoder: dict[str, list[dict[str, Any]]], folds: dict[str, tuple[int, ...]] = FOLDS) -> dict[str, Any]:
    per_enc = {e: evaluate_encoder(r, folds) for e, r in rows_by_encoder.items()}
    return {"encoders": per_enc, "statistics": statistics(per_enc)}


# ---------------------------------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------------------------------
def run_benchmark(
    *,
    output_dir: Path,
    seeds: tuple[int, ...] = SEEDS_25,
    representations: tuple[str, ...] = ("identity", "transformer"),
    n_refits: int = 30,
    valid_draws: int = 64,
    max_attempts: int = 512,
    max_episodes: int | None = None,
    ig_steps: int = 64,
    workers: int = 10,
    folds: dict[str, tuple[int, ...]] | None = None,
    execute: bool = False,
) -> dict[str, Any]:
    folds = {k: tuple(v) for k, v in (folds or FOLDS).items()}
    output_dir = Path(output_dir)
    decl = {
        "protocol_context": "S3 learned reliability gate (fgtpl-gate-v2), pre-declared",
        "hypothesis_decision_rule": HYPOTHESIS,
        "arms": {**{k: list(v) for k, v in LEARNED_ARMS.items()},
                 "B4": "existing min-ratio gate on [margin, stability]",
                 "FGTPL_margin_drop": "existing min-ratio gate on [margin, stability, md, resistance]"},
        "features": {"margin": "incumbent margin", "stability": "full-refit stability (B)",
                     "md": "margin-drop contrast of the margin-drop nominee vs its control (gate phase)",
                     "sh": "Shapley contrast (nominee minus control, gate phase)",
                     "ig": "IG contrast (nominee minus control)",
                     "resistance": "1 - generic margin-drop sensitivity (comparators stream)"},
        "target": "y = 1 - mismatch (query true class != assigned medoid class)",
        "model": MODEL,
        "fit_set": "calibration (discrete) rows of the training fold, per encoder",
        "scored_set": "shift rows of the other fold",
        "folds": {k: list(v) for k, v in folds.items()},
        "missing_rows": "rows with any missing feature, existing-arm score or loss are dropped for all arms; counts reported",
        "seeds": list(seeds),
        "representations": list(representations),
        "n_refits": n_refits, "valid_draws": valid_draws, "max_attempts": max_attempts,
        "max_episodes_per_set": max_episodes, "ig_steps": ig_steps,
        "coverages": list(COVERAGES),
        "risk": "matched-coverage mismatch risk via policies.quota_weights on common shift rows; per-seed mean over coverages",
        "tests": {
            "primary": "per seed risk(L2) - risk(L2+MD); one-sided Wilcoxon (greater) over seeds; Holm over encoders; bootstrap CI n_boot=4999",
            "secondary_two_sided": [f"risk({a}) - risk({b})" for a, b in SECONDARY],
            "secondary_correction": "Holm over the four secondary contrasts within encoder",
            "reported": ["mean", "95% bootstrap CI", "p", "Holm p", "rank-biserial", "standardized coefficients per fold/encoder",
                         "mean risk by coverage per arm"],
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "declaration.json").write_text(json.dumps(decl, indent=2) + "\n", encoding="utf-8")
    if not execute:
        return decl
    tasks = [{"seed": s, "representations": list(representations), "n_refits": n_refits, "valid_draws": valid_draws,
              "max_attempts": max_attempts, "max_episodes": max_episodes, "ig_steps": ig_steps} for s in seeds]
    t0 = time.perf_counter()
    if workers <= 1 or len(tasks) <= 1:
        shards = [_collect_seed_rows(t) for t in tasks]
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            shards = list(ex.map(_collect_seed_rows, tasks))
    rows_by_enc = {rk: [r for sh in shards for r in sh[rk]] for rk in representations}
    (output_dir / "rows.json").write_text(json.dumps(rows_by_enc) + "\n", encoding="utf-8")
    out = {**decl, "elapsed_seconds": round(time.perf_counter() - t0, 3), "summary": aggregate(rows_by_enc, folds)}
    (output_dir / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Learned reliability gate with cross-fitted logistic scores.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS_25))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--n-refits", type=int, default=30)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args(argv)
    out = run_benchmark(output_dir=a.output_dir.resolve(), seeds=tuple(a.seeds), workers=a.workers, n_refits=a.n_refits,
                        max_episodes=a.max_episodes, execute=a.execute)
    print(json.dumps(out.get("summary", out)["statistics"] if "summary" in out else out, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
