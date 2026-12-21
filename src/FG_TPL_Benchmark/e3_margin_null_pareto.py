"""Pareto ablation of B7_margin_null (r09 Eqs. 40-42 / v09 Option A).

Strictly synthetic development diagnostic (no real data, no sealed `shift` family):
- Collects episode-level `(margin, stability, fid_flip, fid_mdrop, plc_mdrop, gen_flip, gen_mdrop, error)`
  arrays on `calib` and `eval` splits across `discrete` (`event_aligned`) and `N0`, `N1`, `N2` (`stride4_all`),
  for `identity` and `MaskedTransformer` with full-refit `B_i`.
- Calibrates `tau_{Delta M}^null(alpha_gate)` STRICTLY on held-out `calib` splits of the null library
  (`N0`, `N1`, `N2`, `pooled_null`, and `placebo_margin`), never touching `eval` nulls!
- Evaluates the full Pareto frontier: discrete coverage & mismatch risk vs. `N0/N1/N2` false-acceptance rates
  across `alpha_gate in {0.05, 0.10, 0.20, 0.30}`, with and without continuous resistance `B5_M`.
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

from FG_TPL import evaluation, interventions, prototypes, simulation
from FG_TPL.margin_faithfulness import b7_margin_decision, null_quantile_threshold
from FG_TPL_Benchmark.e3_campaign import (
    ALLOWED_FAMILIES,
    _fit_transformer_es,
    _full_refit_b,
    _set_single_thread,
)
from FG_TPL_Benchmark.e3_concept import (
    _donor_pool,
    _encode_batch,
    _extract_episodes,
    _inner_select_k,
    _make_edit_scales,
)
from FG_TPL_Benchmark.e3_margin_drop import _extract_event_aligned, _paired_assay_episode

R09_SHA256 = "d7e7774ad273e3dfe143bdd7fa7ea49e6b6ca310c36bec872c7617d7e1796813"
DEFAULT_SEEDS = (1701, 1702, 1703, 1704, 1705)
ALPHAS = (0.05, 0.10, 0.20, 0.30)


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

    rep_payload: dict[str, Any] = {}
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

        chosen_k = 4 if fam == "discrete" else _inner_select_k(train_eps, tr_f, tr_s, tr_c, n_refits=3, seed=seed + 3000)[0]
        med = prototypes.fit_observed(tr_f, tr_c, chosen_k, seed=seed, starts=10)
        ca_b, _, _ = _full_refit_b(
            tr_s, tr_c, ref_enc, med, ca_s,
            kind=rep_kind, n_refits=n_refits, max_epochs=max_epochs, patience=patience, seed=4711 + seed,
        )
        ev_b, _, _ = _full_refit_b(
            tr_s, tr_c, ref_enc, med, ev_s,
            kind=rep_kind, n_refits=n_refits, max_epochs=max_epochs, patience=patience, seed=4712 + seed,
        )
        medoid_classes = np.array([train_eps[int(i)]["label"] for i in med.indices]) if fam == "discrete" else None

        def _collect(eps, feats, stab, e_seed):
            labels, margins = prototypes.assign(feats, med)
            losses = (
                evaluation.mismatch(
                    np.array([e["label"] for e in eps]),
                    labels,
                    medoid_classes,
                    data_kind="synthetic",
                ).astype(np.float64)
                if fam == "discrete"
                else None
            )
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
                        "margin": float(margins[idx]),
                        "stability": float(stab[idx]) if np.isfinite(stab[idx]) else None,
                        "fid_flip": res["fid_flip"],
                        "fid_mdrop": res["fid_mdrop"],
                        "plc_mdrop": res["plc_mdrop"],
                        "gen_flip": res["gen_flip"],
                        "gen_mdrop": res["gen_mdrop"],
                        "loss": None if losses is None else float(losses[idx]),
                    }
                )
            return rows

        rep_payload[rep_kind] = {
            "selected_k": int(chosen_k),
            "calib": _collect(calib_eps, ca_f, ca_b, 3711 + seed),
            "eval": _collect(eval_eps, ev_f, ev_b, 3721 + seed),
        }

    shard = {
        "family": fam,
        "seed": seed,
        "proposal_sha256": R09_SHA256,
        "stamp": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "representations": rep_payload,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(shard) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    return shard


def _median_floor(vals: list[float | None], floor: float) -> float:
    arr = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return max(floor, float(np.median(arr))) if arr else floor


def _eval_rule(
    rows: list[dict[str, Any]],
    *,
    tau_m: float,
    tau_b: float,
    tau_dm: float,
    tau_rm: float,
    require_resistance: bool,
) -> tuple[float, float | None]:
    acc = np.array(
        [
            b7_margin_decision(
                margin=r["margin"],
                stability=r["stability"],
                delta_m=r["fid_mdrop"],
                resistance_m=None if r["gen_mdrop"] is None else 1.0 - float(r["gen_mdrop"]),
                tau_margin=tau_m,
                tau_stability=tau_b,
                tau_delta_m=tau_dm,
                tau_resistance_m=tau_rm,
                require_resistance=require_resistance,
            ).accepted
            for r in rows
        ],
        dtype=bool,
    )
    cov = float(np.mean(acc)) if len(acc) else 0.0
    if not acc.any() or rows[0]["loss"] is None:
        return cov, None
    losses = np.array([r["loss"] for r in rows], dtype=np.float64)
    return cov, float(np.mean(losses[acc]))


def _ms(vals: list[float | None]) -> dict[str, float | int | None]:
    arr = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not arr:
        return {"n": 0, "mean": None, "sd": None}
    return {"n": len(arr), "mean": float(np.mean(arr)), "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0}


def analyze_pareto(
    shards: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...],
    representations: tuple[str, ...],
    alphas: tuple[float, ...] = ALPHAS,
) -> dict[str, Any]:
    by_fs: dict[tuple[str, int], dict[str, Any]] = {(sh["family"], sh["seed"]): sh for sh in shards}
    summary: dict[str, Any] = {}

    for rk in representations:
        # Build list of policies to evaluate per seed without any eval leakage
        policy_names = ["B7_flip_and_B5", "B7_margin_dev", "B7_margin_dev+B5_M"]
        for src in ("N0", "N1", "N2", "pooled_null", "placebo_disc"):
            for a in alphas:
                policy_names.append(f"null_{src}_a{a:.2f}")
                policy_names.append(f"null_{src}_a{a:.2f}+B5_M")

        per_policy: dict[str, dict[str, list[float | None]]] = {
            name: {"tau_dm": [], "disc_cov": [], "disc_risk": [], "N0_fa": [], "N1_fa": [], "N2_fa": []}
            for name in policy_names
        }
        null_fam_present = tuple(f for f in ("N0", "N1", "N2") if any((f, s) in by_fs for s in seeds))

        for seed in seeds:
            if ("discrete", seed) not in by_fs:
                continue
            d_rep = by_fs[("discrete", seed)]["representations"][rk]
            d_cal, d_ev = d_rep["calib"], d_rep["eval"]
            tau_m = _median_floor([r["margin"] for r in d_cal], 0.05)
            tau_b = _median_floor([r["stability"] for r in d_cal], 0.05)
            tau_f = _median_floor([r["fid_flip"] for r in d_cal], 0.05)
            tau_rf = _median_floor([None if r["gen_flip"] is None else 1.0 - r["gen_flip"] for r in d_cal], 0.05)
            tau_dm_dev = _median_floor([r["fid_mdrop"] for r in d_cal], 1e-4)
            tau_rm = _median_floor([None if r["gen_mdrop"] is None else 1.0 - r["gen_mdrop"] for r in d_cal], 1e-4)

            # Binary baseline B7_flip+B5
            def _eval_flip_b5(rows, tm, tb, tf, trf):
                acc = np.array(
                    [
                        (r["margin"] is not None and r["margin"] >= tm)
                        and (r["stability"] is not None and r["stability"] >= tb)
                        and (r["fid_flip"] is not None and r["fid_flip"] >= tf)
                        and (r["gen_flip"] is not None and (1.0 - r["gen_flip"]) >= trf)
                        for r in rows
                    ],
                    dtype=bool,
                )
                cov = float(np.mean(acc)) if len(acc) else 0.0
                if not acc.any() or rows[0]["loss"] is None:
                    return cov, None
                losses = np.array([r["loss"] for r in rows], dtype=np.float64)
                return cov, float(np.mean(losses[acc]))

            dc, dr = _eval_flip_b5(d_ev, tau_m, tau_b, tau_f, tau_rf)
            per_policy["B7_flip_and_B5"]["tau_dm"].append(tau_f)
            per_policy["B7_flip_and_B5"]["disc_cov"].append(dc)
            per_policy["B7_flip_and_B5"]["disc_risk"].append(dr)
            for nf in ("N0", "N1", "N2"):
                if (nf, seed) in by_fs:
                    nrep = by_fs[(nf, seed)]["representations"][rk]
                    nc, ne = nrep["calib"], nrep["eval"]
                    fa, _ = _eval_flip_b5(
                        ne,
                        _median_floor([r["margin"] for r in nc], 0.05),
                        _median_floor([r["stability"] for r in nc], 0.05),
                        _median_floor([r["fid_flip"] for r in nc], 0.05),
                        _median_floor([None if r["gen_flip"] is None else 1.0 - r["gen_flip"] for r in nc], 0.05),
                    )
                    per_policy["B7_flip_and_B5"][f"{nf}_fa"].append(fa)

            # Collect calib null delta arrays (never eval!)
            calib_nulls: dict[str, list[float]] = {}
            for nf in null_fam_present:
                nc = by_fs[(nf, seed)]["representations"][rk]["calib"]
                calib_nulls[nf] = [float(r["fid_mdrop"]) for r in nc if r["fid_mdrop"] is not None and np.isfinite(r["fid_mdrop"])]
            pooled = [v for nf in null_fam_present for v in calib_nulls[nf]]
            if pooled:
                calib_nulls["pooled_null"] = pooled
            calib_nulls["placebo_disc"] = [
                float(r["plc_mdrop"]) for r in d_cal if r["plc_mdrop"] is not None and np.isfinite(r["plc_mdrop"])
            ]

            def _record(name: str, tau_dm_use: float, req_res: bool):
                per_policy[name]["tau_dm"].append(tau_dm_use)
                dc_, dr_ = _eval_rule(
                    d_ev, tau_m=tau_m, tau_b=tau_b, tau_dm=tau_dm_use, tau_rm=tau_rm, require_resistance=req_res
                )
                per_policy[name]["disc_cov"].append(dc_)
                per_policy[name]["disc_risk"].append(dr_)
                for nf in null_fam_present:
                    nrep = by_fs[(nf, seed)]["representations"][rk]
                    nc, ne = nrep["calib"], nrep["eval"]
                    fa_, _ = _eval_rule(
                        ne,
                        tau_m=_median_floor([r["margin"] for r in nc], 0.05),
                        tau_b=_median_floor([r["stability"] for r in nc], 0.05),
                        tau_dm=tau_dm_use,
                        tau_rm=_median_floor([None if r["gen_mdrop"] is None else 1.0 - r["gen_mdrop"] for r in nc], 1e-4),
                        require_resistance=req_res,
                    )
                    per_policy[name][f"{nf}_fa"].append(fa_)

            _record("B7_margin_dev", tau_dm_dev, False)
            _record("B7_margin_dev+B5_M", tau_dm_dev, True)
            for src, vals in calib_nulls.items():
                if not vals:
                    continue
                for a in alphas:
                    t_null = null_quantile_threshold(np.array(vals), alpha_gate=a, min_floor=1e-4)
                    _record(f"null_{src}_a{a:.2f}", t_null, False)
                    _record(f"null_{src}_a{a:.2f}+B5_M", t_null, True)

        summary[rk] = {
            name: {k: _ms(v) for k, v in metrics.items()}
            for name, metrics in per_policy.items()
            if metrics["disc_cov"]
        }
    return summary


def run_pareto(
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
        "protocol_context": "FG-TPL r09 / v09 Option A: B7_margin_null Pareto ablation (calib-only thresholds, eval-only scoring)",
        "proposal_sha256": R09_SHA256,
        "families": list(families),
        "seeds": list(seeds),
        "representations": list(representations),
        "alphas": list(ALPHAS),
        "n_refits": n_refits,
        "edit_budget": {"valid": valid_draws, "attempts": max_attempts, "caliper_sd": caliper},
        "workers": workers,
        "total_units": len(tasks),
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
    result = {
        **meta,
        "n_shards": len(shards),
        "summary": analyze_pareto(shards, seeds=seeds, representations=representations),
    }
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="B7_margin_null Pareto ablation (plan by default).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--n-refits", type=int, default=30)
    parser.add_argument("--valid-draws", type=int, default=64)
    parser.add_argument("--max-attempts", type=int, default=512)
    parser.add_argument("--caliper", type=float, default=0.50)
    args = parser.parse_args(argv)
    out = run_pareto(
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
