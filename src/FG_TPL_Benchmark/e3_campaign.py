"""Resumable multi-process local CPU runner for synthetic E3 R=200 full-refit campaign (r08/v08).

Reproducibility contract (from docs/E3-FULL-REFIT-COMPUTE-PLAN.md):
- Distribution axis is strictly (family, seed), never by arm or comparison.
- Single-threaded math per worker (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch.set_num_threads(1)`).
- Independent keyed streams for simulation (2711), interventions (3711), resampling (4711), fit (1701..1710).
- One immutable JSON shard per completed unit for resumability (never overwrites completed shards).
- Strictly synthetic development families (`discrete`, `N0`, `N1`, `N2`); refuses `shift` and real data.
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
from scipy.stats import pearsonr, spearmanr

from FG_TPL import encoders, evaluation, interventions, policies, prototypes, simulation
from FG_TPL_Benchmark.e3_concept import (
    BLOCK_LENGTH,
    WINDOW,
    _conditional_stability,
    _donor_pool,
    _encode_batch,
    _extract_episodes,
    _inner_select_k,
    _make_edit_scales,
    _score_split,
)


ALLOWED_FAMILIES = ("discrete", "N0", "N1", "N2")
DEFAULT_SEEDS = tuple(range(1701, 1711))
R08_SHA256 = "d44d01a4d7711a09f53c4e3c8c2922066e7267f8ee3e7764c346ebd1554c22bd"


def _set_single_thread() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)


def _fit_transformer_es(
    shapes: np.ndarray,
    *,
    seed: int,
    max_epochs: int = 80,
    patience: int = 8,
    batch_size: int = 32,
):
    """Fit MaskedTransformer with internal validation split & early stopping (patience=8)."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(shapes)
    perm = rng.permutation(n)
    n_val = max(8, int(round(0.2 * n)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:] if len(perm) > n_val else perm

    model = encoders.build_encoder("transformer", WINDOW, seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x_tr = torch.tensor(np.asarray(shapes[tr_idx], dtype=np.float32), dtype=torch.float32)
    x_va = torch.tensor(np.asarray(shapes[val_idx], dtype=np.float32), dtype=torch.float32)
    vis_va = torch.ones_like(x_va, dtype=torch.bool)
    va_starts = rng.integers(0, WINDOW - BLOCK_LENGTH + 1, size=len(x_va))
    for r, s in enumerate(va_starts):
        vis_va[r, s : s + BLOCK_LENGTH] = False

    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    wait = 0
    epochs_run = 0
    for _ in range(max_epochs):
        model.train()
        order = rng.permutation(len(x_tr))
        for st in range(0, len(x_tr), batch_size):
            xb = x_tr[order[st : st + batch_size]]
            vis = torch.ones_like(xb, dtype=torch.bool)
            starts = rng.integers(0, WINDOW - BLOCK_LENGTH + 1, size=len(xb))
            for r, s in enumerate(starts):
                vis[r, s : s + BLOCK_LENGTH] = False
            pred = model(xb, vis)
            if isinstance(pred, tuple):
                pred = pred[0]
            loss = encoders.hidden_reconstruction_loss(pred, xb, vis)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(x_va, vis_va)
            if isinstance(pv, tuple):
                pv = pv[0]
            vl = float(encoders.hidden_reconstruction_loss(pv, x_va, vis_va).item())
        epochs_run += 1
        if np.isfinite(vl) and vl < best_val - 1e-6:
            best_val = vl
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state, strict=True)
    model.eval()
    return model, epochs_run, best_val


def _full_refit_b(
    tr_s: np.ndarray,
    tr_c: np.ndarray,
    ref_enc,
    ref_med: prototypes.MedoidModel,
    eval_s: np.ndarray,
    *,
    kind: str,
    n_refits: int,
    max_epochs: int,
    patience: int,
    seed: int,
) -> tuple[np.ndarray, int, float | None]:
    rng = np.random.default_rng(seed)
    tr_ref_f = _encode_batch(ref_enc, tr_s, kind=kind)
    ev_ref_f = _encode_batch(ref_enc, eval_s, kind=kind)
    ref_tr_labels, _ = prototypes.assign(tr_ref_f, ref_med)
    ref_ev_labels, _ = prototypes.assign(ev_ref_f, ref_med)
    k = len(ref_med.indices)
    unique_c = np.unique(tr_c)

    agreements = []
    epochs_list = []
    for b in range(n_refits):
        chosen = rng.choice(unique_c, size=len(unique_c), replace=True)
        idx = np.concatenate([np.where(tr_c == c)[0] for c in chosen])
        if len(idx) < k:
            continue
        if kind == "identity":
            enc_b = None
        else:
            enc_b, ep_run, _ = _fit_transformer_es(
                tr_s[idx], seed=seed + 1000 + b, max_epochs=max_epochs, patience=patience
            )
            epochs_list.append(ep_run)
        tr_b_f = _encode_batch(enc_b, tr_s[idx], kind=kind)
        tr_all_b_f = _encode_batch(enc_b, tr_s, kind=kind)
        ev_b_f = _encode_batch(enc_b, eval_s, kind=kind)
        try:
            med_b = prototypes.fit_observed(tr_b_f, tr_c[idx], k, seed=seed + b, starts=4)
        except Exception:
            continue
        cand_tr_labels, _ = prototypes.assign(tr_all_b_f, med_b)
        perm = prototypes.align_labels(cand_tr_labels, ref_tr_labels, k)
        cand_ev_labels, _ = prototypes.assign(ev_b_f, med_b)
        aligned_ev = np.asarray(perm)[cand_ev_labels]
        agreements.append((aligned_ev == ref_ev_labels).astype(np.float64))

    if not agreements:
        return np.full(len(eval_s), np.nan), 0, None
    mean_ep = float(np.mean(epochs_list)) if epochs_list else None
    return np.mean(agreements, axis=0), len(agreements), mean_ep


def _corr_pair(a: np.ndarray, b: np.ndarray) -> dict[str, float | int | None]:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return {"n": int(m.sum()), "pearson": None, "spearman": None, "mae": float(np.mean(np.abs(a[m] - b[m]))) if m.any() else None}
    return {
        "n": int(m.sum()),
        "pearson": float(pearsonr(a[m], b[m]).statistic),
        "spearman": float(spearmanr(a[m], b[m]).statistic),
        "mae": float(np.mean(np.abs(a[m] - b[m]))),
    }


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
    reps = tuple(task["representations"])

    t0 = time.perf_counter()
    train_eps, calib_eps, eval_eps = [], [], []
    # Offset replicate stream deterministically by fit seed offset so each seed tests fresh draws
    rep_offset = (seed - 1701) * 13
    for rep in range(0, 13):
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
    scales = _make_edit_scales(train_eps)
    budget = interventions.EditBudget(valid=valid_draws, attempts=max_attempts)
    tr_c = np.array([e["country"] for e in train_eps])
    tr_s = np.stack([e["shape"] for e in train_eps])
    ca_s = np.stack([e["shape"] for e in calib_eps])
    ev_s = np.stack([e["shape"] for e in eval_eps])

    rep_results: dict[str, Any] = {}
    for rep_kind in reps:
        if rep_kind == "identity":
            ref_enc, ref_epochs, ref_val = None, 0, None
        elif rep_kind == "transformer":
            ref_enc, ref_epochs, ref_val = _fit_transformer_es(
                tr_s, seed=seed, max_epochs=max_epochs, patience=patience
            )
        else:
            raise ValueError(f"Unsupported representation: {rep_kind}")

        tr_f = _encode_batch(ref_enc, tr_s, kind=rep_kind)
        ca_f = _encode_batch(ref_enc, ca_s, kind=rep_kind)
        ev_f = _encode_batch(ref_enc, ev_s, kind=rep_kind)

        chosen_k, _ = _inner_select_k(train_eps, tr_f, tr_s, tr_c, n_refits=3, seed=seed + 3000)
        med = prototypes.fit_observed(tr_f, tr_c, chosen_k, seed=seed, starts=10)

        ca_b_cond = _conditional_stability(tr_f, tr_c, med, ca_f, n_resamples=min(n_refits, 30), seed=4711 + seed)
        ev_b_cond = _conditional_stability(tr_f, tr_c, med, ev_f, n_resamples=min(n_refits, 30), seed=4712 + seed)
        ca_b_full, ca_ok, _ = _full_refit_b(
            tr_s, tr_c, ref_enc, med, ca_s,
            kind=rep_kind, n_refits=n_refits, max_epochs=max_epochs, patience=patience, seed=4711 + seed,
        )
        ev_b_full, ev_ok, ev_mean_ep = _full_refit_b(
            tr_s, tr_c, ref_enc, med, ev_s,
            kind=rep_kind, n_refits=n_refits, max_epochs=max_epochs, patience=patience, seed=4711 + seed,
        )

        ca_sigs_cond, _ = _score_split(
            calib_eps, ca_f, med, ca_b_cond, ref_enc,
            kind=rep_kind, donors=donors, scales=scales, budget=budget, edit_seed=3711 + seed,
        )
        ev_sigs_cond, ev_meta = _score_split(
            eval_eps, ev_f, med, ev_b_cond, ref_enc,
            kind=rep_kind, donors=donors, scales=scales, budget=budget, edit_seed=3721 + seed,
        )
        ca_sigs_full = [
            policies.EpisodeSignals(**{**s.__dict__, "stability": float(ca_b_full[i]) if np.isfinite(ca_b_full[i]) else None})
            for i, s in enumerate(ca_sigs_cond)
        ]
        ev_sigs_full = [
            policies.EpisodeSignals(**{**s.__dict__, "stability": float(ev_b_full[i]) if np.isfinite(ev_b_full[i]) else None})
            for i, s in enumerate(ev_sigs_cond)
        ]

        thr_full = policies.calibrate_thresholds(ca_sigs_full)
        decs_full = [policies.score_episode(s, thr_full) for s in ev_sigs_full]
        b7_acc = np.array([bool(d["B7"].accepted) for d in decs_full], dtype=bool)
        fid = np.array([np.nan if m["audit_fidelity"] is None else m["audit_fidelity"] for m in ev_meta])
        plc = np.array([np.nan if m["audit_placebo"] is None else m["audit_placebo"] for m in ev_meta])
        aud = evaluation.pre_gate_audit(fid, plc, b7_acc)

        entry: dict[str, Any] = {
            "selected_k": int(chosen_k),
            "ref_epochs": int(ref_epochs),
            "ref_val_loss": None if ref_val is None else float(ref_val),
            "refits_completed": {"calib": int(ca_ok), "eval": int(ev_ok)},
            "refit_mean_epochs": ev_mean_ep,
            "mean_b_cond": float(np.nanmean(ev_b_cond)),
            "mean_b_full": float(np.nanmean(ev_b_full)),
            "cond_vs_full": _corr_pair(ev_b_cond, ev_b_full),
            "thresholds": {f: float(getattr(thr_full, f)) for f in ("margin", "stability", "faithfulness", "resistance")},
            "h1b_pre_gate_audit": {
                "n_raw": int(aud.raw),
                "n_auditable": int(aud.support),
                "f_pop": None if aud.mean is None else float(aud.mean),
                "delta_f_xai": None if aud.vs_placebo is None else float(aud.vs_placebo),
            },
            "native_coverage": {
                "B4": float(np.mean([d["B4"].accepted for d in decs_full])),
                "B5": float(np.mean([d["B5"].accepted for d in decs_full])),
                "B7": float(np.mean([d["B7"].accepted for d in decs_full])),
                "B7_and_B5": float(np.mean([d["B7"].accepted and d["B5"].accepted for d in decs_full])),
                "placebo": float(np.mean([d["placebo"].accepted for d in decs_full])),
            },
            "mean_general_flip": float(np.nanmean([np.nan if m["general_flip"] is None else m["general_flip"] for m in ev_meta])),
        }
        if fam == "discrete":
            medoid_classes = np.array([train_eps[int(i)]["label"] for i in med.indices])
            true_cls = np.array([m["true_class"] for m in ev_meta])
            assigned = np.array([m["assigned_cluster"] for m in ev_meta])
            losses = evaluation.mismatch(true_cls, assigned, medoid_classes, data_kind="synthetic")
            entry["n_distinct_classes_covered"] = int(len(np.unique(medoid_classes)))
            entry["h1c_full_mismatch"] = float(losses.mean())
            entry["h1c_native_risk"] = {
                arm: (
                    float(losses[np.array([d[arm].accepted for d in decs_full], dtype=bool)].mean())
                    if any(d[arm].accepted for d in decs_full)
                    else None
                )
                for arm in ("B0", "B4", "B5", "B7", "placebo")
            }
            m_75 = np.array([d["B7"].accepted and d["B5"].accepted for d in decs_full], dtype=bool)
            entry["h1c_native_risk"]["B7_and_B5"] = float(losses[m_75].mean()) if m_75.any() else None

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


def aggregate_shards(shards: list[dict[str, Any]], *, meta: dict[str, Any]) -> dict[str, Any]:
    by_fam_rep: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for sh in shards:
        for rk, rv in sh["representations"].items():
            by_fam_rep.setdefault((sh["family"], rk), []).append(rv)

    def _ms(vals):
        arr = [float(v) for v in vals if v is not None and np.isfinite(v)]
        if not arr:
            return {"n": 0, "mean": None, "sd": None}
        return {"n": len(arr), "mean": float(np.mean(arr)), "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0}

    summary: dict[str, Any] = {}
    for (fam, rk), rows in sorted(by_fam_rep.items()):
        blk = {
            "n_seeds": len(rows),
            "selected_k_mean": _ms([r["selected_k"] for r in rows]),
            "mean_b_cond": _ms([r["mean_b_cond"] for r in rows]),
            "mean_b_full": _ms([r["mean_b_full"] for r in rows]),
            "spearman_cond_vs_full": _ms([r["cond_vs_full"]["spearman"] for r in rows]),
            "mae_cond_vs_full": _ms([r["cond_vs_full"]["mae"] for r in rows]),
            "f_pop": _ms([r["h1b_pre_gate_audit"]["f_pop"] for r in rows]),
            "delta_f_xai": _ms([r["h1b_pre_gate_audit"]["delta_f_xai"] for r in rows]),
            "general_flip": _ms([r["mean_general_flip"] for r in rows]),
            "coverage": {
                arm: _ms([r["native_coverage"][arm] for r in rows])
                for arm in ("B4", "B5", "B7", "B7_and_B5", "placebo")
            },
        }
        if fam == "discrete":
            blk["classes_covered"] = _ms([r["n_distinct_classes_covered"] for r in rows])
            blk["full_mismatch"] = _ms([r["h1c_full_mismatch"] for r in rows])
            blk["native_risk"] = {
                arm: _ms([r["h1c_native_risk"][arm] for r in rows])
                for arm in ("B0", "B4", "B5", "B7", "B7_and_B5", "placebo")
            }
        summary.setdefault(fam, {})[rk] = blk

    return {**meta, "n_shards": len(shards), "summary": summary}


def run_campaign(
    *,
    output_dir: Path,
    families: tuple[str, ...] = ALLOWED_FAMILIES,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    representations: tuple[str, ...] = ("identity", "transformer"),
    n_refits: int = 200,
    max_epochs: int = 80,
    patience: int = 8,
    valid_draws: int = 64,
    max_attempts: int = 512,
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
        }
        for fam in families
        for seed in seeds
    ]
    meta = {
        "mode": "execute" if execute else "plan",
        "protocol_context": "FG-TPL r08 / v08 local CPU synthetic E3 R=200 campaign",
        "proposal_sha256": R08_SHA256,
        "axis": "(family, seed)",
        "families": list(families),
        "seeds": list(seeds),
        "representations": list(representations),
        "n_refits": n_refits,
        "max_epochs": max_epochs,
        "patience": patience,
        "edit_budget": {"valid": valid_draws, "attempts": max_attempts, "caliper_sd": 0.25},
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
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    return agg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable local CPU E3 R=200 synthetic campaign (plan by default).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--n-refits", type=int, default=200)
    parser.add_argument("--valid-draws", type=int, default=64)
    parser.add_argument("--max-attempts", type=int, default=512)
    args = parser.parse_args(argv)
    out = run_campaign(
        output_dir=args.output_dir.resolve(),
        workers=args.workers,
        n_refits=args.n_refits,
        valid_draws=args.valid_draws,
        max_attempts=args.max_attempts,
        execute=args.execute,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
