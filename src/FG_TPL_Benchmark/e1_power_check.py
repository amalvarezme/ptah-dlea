"""E1 synthetic size & power verification under v09 (event_aligned discrete vs stride4_all nulls).

Strictly development-only synthetic calibration (no real data, no sealed `shift` family):
- Uses `countries = 28` (mirroring the 28-economy panel size, split strictly by economy:
  18 train / 10 held-out eval economies per independent panel).
- Uses an INDEPENDENT null reference library (`n_lib` panels per null `N0`, `N1`, `N2`) and
  independent test panels (`n_test` panels per scenario, default 200 matching v09 E1).
- Evaluates `v09` E1 exact one-sided Clopper-Pearson 95% binomial bounds:
  - Nulls `N0`, `N1`, `N2`: upper one-sided 95% bound <= 0.10 at nominal alpha = 0.05.
  - Separated `discrete` alternative (`event_aligned`): lower one-sided 95% bound >= 0.80.
- Evaluates three H1a statistics (`G_K` held-out raw shape gain, held-out `silhouette`,
  and economy-bootstrap `refit_ARI`) and optionally H1b (`delta_m_vs_placebo` and `delta_f_vs_placebo`).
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
from scipy.stats import beta
from sklearn.metrics import adjusted_rand_score, silhouette_score

from FG_TPL import interventions, prototypes, simulation
from FG_TPL_Benchmark.e3_campaign import (
    ALLOWED_FAMILIES,
    _fit_transformer_es,
    _set_single_thread,
)
from FG_TPL_Benchmark.e3_concept import _encode_batch, _extract_episodes, _make_edit_scales
from FG_TPL_Benchmark.e3_margin_drop import _extract_event_aligned, _paired_assay_episode

V09_SHA256 = "1629f26ea06fc3747ab13759f34e2becd6e5add738a413d2f77fc69f3f6f302a"
N_COUNTRIES = 28
N_TRAIN_C = 18
K_FIXED = 4


def cp_upper_one_sided(k: int, n: int, conf: float = 0.95) -> float:
    """Exact one-sided upper Clopper-Pearson binomial confidence bound."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k >= n:
        return 1.0
    return float(beta.ppf(conf, k + 1, n - k))


def cp_lower_one_sided(k: int, n: int, conf: float = 0.95) -> float:
    """Exact one-sided lower Clopper-Pearson binomial confidence bound."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k <= 0:
        return 0.0
    return float(beta.ppf(1.0 - conf, k, n - k + 1))


def mc_pvalue_upper(obs: float, null_ref: np.ndarray) -> float:
    """Monte Carlo upper-tail p-value `(1 + #{ref >= obs}) / (1 + B)`."""
    ref = null_ref[np.isfinite(null_ref)]
    if not np.isfinite(obs) or ref.size == 0:
        return float("nan")
    return float((1 + np.sum(ref >= obs)) / (1 + ref.size))


def _panel_split_episodes(
    fam: str,
    *,
    replicate: int,
    seed_sim: int,
    quarters: int = 48,
    discrete_panels: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    n_panels = discrete_panels if fam == "discrete" else 1
    tr: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []
    for k in range(n_panels):
        sub_rep = replicate * 10 + k
        p = simulation.simulate_panel(
            fam, seed=seed_sim, countries=N_COUNTRIES, quarters=quarters, replicate=sub_rep, role="development"
        )
        if fam == "discrete":
            eps = _extract_event_aligned(p, replicate=sub_rep)
        else:
            eps = _extract_episodes(p, replicate=sub_rep)
        # Deterministic economy split (zero country overlap between train and eval)
        train_ids = {f"{fam}_r{sub_rep}_c{c}" for c in range(N_TRAIN_C)}
        tr.extend(e for e in eps if e["country"] in train_ids)
        ev.extend(e for e in eps if e["country"] not in train_ids)
    return tr, ev


def _shape_gain_gk(tr_s: np.ndarray, ev_s: np.ndarray, ev_labels: np.ndarray, med_indices: np.ndarray) -> float | None:
    """Held-out shape gain `G_K = 1 - D_K / D_1` computed strictly in raw normalized shape space."""
    if len(ev_s) == 0:
        return None
    # Single best training medoid D_1
    d2_all = np.sum((tr_s[:, None, :] - tr_s[None, :, :]) ** 2, axis=2)
    m1_idx = int(np.argmin(d2_all.mean(axis=1)))
    d1 = float(np.mean(np.sum((ev_s - tr_s[m1_idx][None, :]) ** 2, axis=1)))
    if not np.isfinite(d1) or d1 <= 1e-12:
        return None
    centers = tr_s[med_indices]
    dk = float(np.mean(np.sum((ev_s - centers[ev_labels]) ** 2, axis=1)))
    return float(1.0 - dk / d1)


def _compute_panel_stats(task: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread()
    fam = str(task["family"])
    rep = int(task["replicate"])
    seed_sim = int(task["seed_sim"])
    reps = tuple(task["representations"])
    fit_seed = int(task["fit_seed"])
    max_epochs = int(task["max_epochs"])
    patience = int(task["patience"])
    n_ari_refits = int(task["n_ari_refits"])
    discrete_panels = int(task.get("discrete_panels", 8))
    with_h1b = bool(task["with_h1b"])
    h1b_valid = int(task["h1b_valid"])
    h1b_attempts = int(task["h1b_attempts"])

    tr, ev = _panel_split_episodes(fam, replicate=rep, seed_sim=seed_sim, discrete_panels=discrete_panels)
    if len(tr) < K_FIXED * 2 or len(ev) < K_FIXED:
        return {"family": fam, "replicate": rep, "supported": False, "metrics": {}}

    tr_c = np.array([e["country"] for e in tr])
    tr_s = np.stack([e["shape"] for e in tr])
    ev_s = np.stack([e["shape"] for e in ev])
    unique_c = np.unique(tr_c)

    metrics: dict[str, Any] = {}
    for rk in reps:
        if rk == "identity":
            enc = None
        else:
            enc, _, _ = _fit_transformer_es(tr_s, seed=fit_seed + rep, max_epochs=max_epochs, patience=patience)

        tr_f = _encode_batch(enc, tr_s, kind=rk)
        ev_f = _encode_batch(enc, ev_s, kind=rk)
        try:
            med = prototypes.fit_observed(tr_f, tr_c, K_FIXED, seed=fit_seed + rep, starts=6)
        except Exception:
            metrics[rk] = {"supported": False}
            continue

        ev_lab, ev_margin = prototypes.assign(ev_f, med)
        g_k = _shape_gain_gk(tr_s, ev_s, ev_lab, med.indices)
        sil = (
            float(silhouette_score(ev_s, ev_lab))
            if len(np.unique(ev_lab)) >= 2 and len(ev_s) > len(np.unique(ev_lab))
            else None
        )

        # Economy-bootstrap refit ARI on held-out eval economies (frozen encoder for speed in E1 library)
        rng = np.random.default_rng(fit_seed + 10000 + rep)
        aris = []
        for b in range(n_ari_refits):
            chosen = rng.choice(unique_c, size=len(unique_c), replace=True)
            idx = np.concatenate([np.where(tr_c == c)[0] for c in chosen])
            if len(idx) < K_FIXED * 2:
                continue
            try:
                med_b = prototypes.fit_observed(
                    tr_f[idx], tr_c[idx], K_FIXED, seed=fit_seed + rep + b * 7, starts=3
                )
            except Exception:
                continue
            lab_b, _ = prototypes.assign(ev_f, med_b)
            aris.append(float(adjusted_rand_score(ev_lab, lab_b)))
        refit_ari = float(np.mean(aris)) if aris else None

        entry: dict[str, Any] = {
            "supported": True,
            "n_train": len(tr),
            "n_eval": len(ev),
            "G_K": g_k,
            "silhouette": sil,
            "refit_ARI": refit_ari,
        }
        if fam == "discrete":
            med_cls = np.array([tr[int(i)]["label"] for i in med.indices])
            ev_cls = np.array([e["label"] for e in ev])
            entry["mismatch"] = float(np.mean(ev_cls != med_cls[ev_lab]))
            entry["classes_covered"] = int(len(np.unique(med_cls)))

        if with_h1b:
            donors = [
                interventions.HistoricalWindow(
                    values=tuple(float(v) for v in e["raw"]),
                    start_quarter=e["start"],
                    available_at=e["end"],
                    break_free=True,
                )
                for e in tr
            ]
            scales = _make_edit_scales(tr, caliper=0.50)
            budget = interventions.EditBudget(valid=h1b_valid, attempts=h1b_attempts)
            dm_diffs, df_diffs = [], []
            for j, e in enumerate(ev[: min(len(ev), 12)]):
                res = _paired_assay_episode(
                    e,
                    encoder_model=enc,
                    kind=rk,
                    med_vectors=med.vectors,
                    incumbent=int(ev_lab[j]),
                    orig_margin=float(ev_margin[j]),
                    donors=donors,
                    scales=scales,
                    budget=budget,
                    edit_seed=3711 + rep,
                )
                if res["aud_mdrop"] is not None and res["aud_plc_mdrop"] is not None:
                    dm_diffs.append(float(res["aud_mdrop"] - res["aud_plc_mdrop"]))
                if res["aud_flip"] is not None and res["aud_plc_flip"] is not None:
                    df_diffs.append(float(res["aud_flip"] - res["aud_plc_flip"]))
            entry["delta_m_vs_placebo"] = float(np.mean(dm_diffs)) if dm_diffs else None
            entry["delta_f_vs_placebo"] = float(np.mean(df_diffs)) if df_diffs else None

        metrics[rk] = entry

    return {"family": fam, "replicate": rep, "supported": True, "metrics": metrics}


def _evaluate_calibration(
    lib_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    representations: tuple[str, ...],
    stats: tuple[str, ...],
    alpha: float = 0.05,
) -> dict[str, Any]:
    null_fams = ("N0", "N1", "N2")
    out: dict[str, Any] = {}
    for rk in representations:
        out[rk] = {}
        for st in stats:
            # Build independent reference library arrays per null
            ref_by_null = {
                nf: np.array(
                    [
                        r["metrics"][rk][st]
                        for r in lib_rows
                        if r["family"] == nf and r["metrics"].get(rk, {}).get("supported") and r["metrics"][rk].get(st) is not None
                    ],
                    dtype=np.float64,
                )
                for nf in null_fams
            }
            if any(arr.size == 0 for arr in ref_by_null.values()):
                out[rk][st] = {"status": "unavailable"}
                continue

            fam_report: dict[str, Any] = {}
            for fam in (*null_fams, "discrete"):
                vals = np.array(
                    [
                        r["metrics"][rk][st]
                        for r in test_rows
                        if r["family"] == fam and r["metrics"].get(rk, {}).get("supported") and r["metrics"][rk].get(st) is not None
                    ],
                    dtype=np.float64,
                )
                n = int(vals.size)
                if n == 0:
                    fam_report[fam] = {"n": 0}
                    continue
                if fam in null_fams:
                    pvals = np.array([mc_pvalue_upper(float(v), ref_by_null[fam]) for v in vals])
                    k = int(np.sum(pvals <= alpha))
                    ub = cp_upper_one_sided(k, n, conf=0.95)
                    fam_report[fam] = {
                        "n": n,
                        "mean": round(float(np.mean(vals)), 4),
                        "sd": round(float(np.std(vals, ddof=1)), 4) if n > 1 else 0.0,
                        "rejections": k,
                        "rate": round(k / n, 4),
                        "upper_95": round(ub, 4),
                        "meets_e1_size_le_0_10": bool(ub <= 0.10),
                    }
                else:
                    # Power against each null AND against worst-case (intersection-union max p-value across N0, N1, N2)
                    by_null = {}
                    max_p = np.zeros(n, dtype=np.float64)
                    for nf in null_fams:
                        pv = np.array([mc_pvalue_upper(float(v), ref_by_null[nf]) for v in vals])
                        max_p = np.maximum(max_p, pv)
                        kn = int(np.sum(pv <= alpha))
                        lbn = cp_lower_one_sided(kn, n, conf=0.95)
                        by_null[nf] = {
                            "rejections": kn,
                            "power": round(kn / n, 4),
                            "lower_95": round(lbn, 4),
                            "meets_e1_power_ge_0_80": bool(lbn >= 0.80),
                        }
                    k_all = int(np.sum(max_p <= alpha))
                    lb_all = cp_lower_one_sided(k_all, n, conf=0.95)
                    fam_report[fam] = {
                        "n": n,
                        "mean": round(float(np.mean(vals)), 4),
                        "sd": round(float(np.std(vals, ddof=1)), 4) if n > 1 else 0.0,
                        "vs_each_null": by_null,
                        "vs_all_nulls_iut": {
                            "rejections": k_all,
                            "power": round(k_all / n, 4),
                            "lower_95": round(lb_all, 4),
                            "meets_e1_power_ge_0_80": bool(lb_all >= 0.80),
                        },
                    }
            out[rk][st] = fam_report
    return out


def run_e1_check(
    *,
    output_dir: Path,
    representations: tuple[str, ...] = ("identity", "transformer"),
    n_lib: int = 199,
    n_test: int = 200,
    discrete_panels: int = 8,
    max_epochs: int = 40,
    patience: int = 6,
    n_ari_refits: int = 5,
    with_h1b: bool = False,
    h1b_valid: int = 16,
    h1b_attempts: int = 128,
    workers: int = 10,
    execute: bool = False,
) -> dict[str, Any]:
    meta = {
        "mode": "execute" if execute else "plan",
        "protocol_context": "FG-TPL v09 E1 size & power verification (event_aligned discrete vs stride4_all N0/N1/N2; no shift)",
        "protocol_sha256": V09_SHA256,
        "countries": N_COUNTRIES,
        "split": f"{N_TRAIN_C} train / {N_COUNTRIES - N_TRAIN_C} eval economies per independent panel",
        "k_fixed": K_FIXED,
        "representations": list(representations),
        "n_lib_per_null": n_lib,
        "n_test_per_scenario": n_test,
        "discrete_panels": discrete_panels,
        "alpha": 0.05,
        "with_h1b": with_h1b,
        "workers": workers,
    }
    if not execute:
        return meta

    t0 = time.perf_counter()
    common = dict(
        representations=list(representations),
        fit_seed=1701,
        max_epochs=max_epochs,
        patience=patience,
        n_ari_refits=n_ari_refits,
        discrete_panels=discrete_panels,
        with_h1b=with_h1b,
        h1b_valid=h1b_valid,
        h1b_attempts=h1b_attempts,
    )
    # Disjoint replicate streams: lib uses [0 .. n_lib-1], test uses [10000 .. 10000+n_test-1]
    lib_tasks = [
        {"family": nf, "replicate": r, "seed_sim": 2711, **common}
        for nf in ("N0", "N1", "N2")
        for r in range(n_lib)
    ]
    test_tasks = [
        {"family": fam, "replicate": 10000 + r, "seed_sim": 5711, **common}
        for fam in ALLOWED_FAMILIES
        for r in range(n_test)
    ]

    if workers <= 1:
        lib_rows = [_compute_panel_stats(t) for t in lib_tasks]
        test_rows = [_compute_panel_stats(t) for t in test_tasks]
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            lib_rows = list(ex.map(_compute_panel_stats, lib_tasks))
            test_rows = list(ex.map(_compute_panel_stats, test_tasks))

    stats = ["G_K", "silhouette", "refit_ARI"]
    if with_h1b:
        stats.extend(["delta_m_vs_placebo", "delta_f_vs_placebo"])
    calibration = _evaluate_calibration(lib_rows, test_rows, representations=representations, stats=tuple(stats))

    # Summarize discrete diagnostics
    discrete_diag = {}
    for rk in representations:
        drows = [r["metrics"][rk] for r in test_rows if r["family"] == "discrete" and r["metrics"].get(rk, {}).get("supported")]
        if drows:
            discrete_diag[rk] = {
                "n": len(drows),
                "mean_mismatch": round(float(np.mean([d["mismatch"] for d in drows])), 4),
                "mean_classes_covered": round(float(np.mean([d["classes_covered"] for d in drows])), 4),
            }

    result = {
        **meta,
        "stamp": {"python": platform.python_version(), "numpy": np.__version__},
        "discrete_diagnostics": discrete_diag,
        "calibration": calibration,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E1 size & power verification under v09 (plan by default).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--n-lib", type=int, default=199)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--discrete-panels", type=int, default=8)
    parser.add_argument("--representations", nargs="+", default=["identity", "transformer"])
    parser.add_argument("--with-h1b", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=40)
    args = parser.parse_args(argv)
    out = run_e1_check(
        output_dir=args.output_dir.resolve(),
        representations=tuple(args.representations),
        n_lib=args.n_lib,
        n_test=args.n_test,
        discrete_panels=args.discrete_panels,
        max_epochs=args.max_epochs,
        with_h1b=args.with_h1b,
        workers=args.workers,
        execute=args.execute,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
