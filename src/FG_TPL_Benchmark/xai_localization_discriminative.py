"""Localization against a discriminative ground truth, 1-quarter blocks (S6 of the gate-v2 plan; added post hoc).

Added after the S4 results were known (post hoc).  S4 (`xai_localization_q1`) found all three methods far
below chance against the planted-event mask: `simulation._shape_signal` marks ages 1-3 (4-7 for class 3) and
excludes the onset step (age 0), which dominates the normalized window.  The ground truth here is the pair of
quarters where the noiseless template window of the TRUE class differs most, after the episode shape transform
(center, L2-normalize), from the template window of the RIVAL medoid's class with the same onset.

Per episode: onset = first index with a positive `panel.shape_signal` (equals first segment index - 1 for
classes 0-2 and - 4 for class 3; checked in tests), in window coordinates.  Rival = second-nearest medoid to the
episode features; if its class equals the true class, the nearest medoid of a different class (recorded).
Discriminative quarters = top-2 of |shape_true - shape_rival| over the candidate quarters (blocks with a valid
caliper-matched control, recorded from the assay); hit = nominee among them; chance = min(2, n)/n.  The hit against
the event mask extended with the onset quarter is also reported.  Everything else (episodes, encoders, medoids,
seeds, edit seeds, the 1-quarter override and its window-anchored edit rule) is the S4 module's.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from FG_TPL import interventions, prototypes, simulation
from FG_TPL_Benchmark import xai_baselines as xb
from FG_TPL_Benchmark import xai_localization_q1 as q1
from FG_TPL_Benchmark.e3_campaign import _fit_transformer_es, _set_single_thread
from FG_TPL_Benchmark.e3_concept import WINDOW, _donor_pool, _encode_batch, _make_edit_scales
from FG_TPL_Benchmark.e3_shift_25_b9_b10 import SEEDS_25, _holm, _ms

METHODS = q1.METHODS
ALL_METHODS = q1.ALL_METHODS
SETS = q1.SETS
GT_KINDS = ("discriminative", "event_plus_onset")
S4_SUMMARY = Path("FG-TPL/Benchmarks/xai-localization-q1/summary.json")


def template_shape(label: int, onset: int, width: int = WINDOW) -> np.ndarray:
    """Noiseless template window of `label` with onset at window index `onset`, after the shape transform."""
    t = np.arange(width)
    age = t - onset
    since = np.maximum(age, 0)
    tpl = (
        np.exp(-0.85 * since),
        np.exp(-0.20 * since),
        np.ones(width),
        np.exp(-0.60 * since) + 0.95 * np.exp(-0.5 * ((since - 6) / 1.4) ** 2),
    )[int(label)]
    sig = np.where(age >= 0, tpl, 0.0)
    c = sig - sig.mean()
    return c / max(float(np.linalg.norm(c)), 1e-12)


def pick_rival(feats: np.ndarray, med_vectors: np.ndarray, med_cls: np.ndarray, true_class: int) -> tuple[int, str]:
    """Class of the rival medoid: second-nearest; else nearest medoid of a different class (rule recorded)."""
    order = np.argsort(np.linalg.norm(med_vectors - feats[None, :], axis=1), kind="stable")
    second = int(med_cls[order[1]])
    if second != int(true_class):
        return second, "second_nearest"
    for j in order:
        if int(med_cls[j]) != int(true_class):
            return int(med_cls[j]), "nearest_other_class"
    return int(true_class), "none"


def discriminative_quarters(true_class: int, rival_class: int, onset: int, cand, k: int = 2) -> tuple[int, ...]:
    """Top-k candidate quarters of |shape_true - shape_rival| (ties: earlier quarter first)."""
    diff = np.abs(template_shape(true_class, onset) - template_shape(rival_class, onset))
    cand = sorted(int(c) for c in cand)
    order = sorted(cand, key=lambda q: (-diff[q], q))
    return tuple(order[:k])


def _extract_with_onset(panel, *, replicate: int) -> list[dict[str, Any]]:
    eps = xb._extract_with_events(panel, replicate=replicate)
    for ep in eps:
        c, start = (int(g) for g in xb._KEY_RE.search(ep["key"]).groups())
        sig = panel.shape_signal[c]
        ep["onset"] = int(np.flatnonzero(sig > 0)[0]) - start  # window coordinates (may be < 0)
    return eps


def _episode_rows(res, cand, ep, true_class, rival_class, rule, edit_seed, kind) -> dict[str, Any]:
    if not res["available"] or not cand or true_class is None:
        return {"available": False}
    cand = sorted(int(c) for c in cand)
    n = len(cand)
    ep_key = f"{kind}:{ep['key']}"
    plc = int(interventions.phase_rng(edit_seed, ep_key, "placebo").choice(cand))
    nominees = {**res["nominee"], "placebo": plc}
    top = discriminative_quarters(true_class, rival_class, ep["onset"], cand)
    chance_d = len(top) / n
    ext = np.asarray(ep["event"], dtype=bool).copy()
    if 0 <= ep["onset"] < len(ext):
        ext[ep["onset"]] = True
    chance_e = float(np.mean([ext[c] for c in cand]))
    out: dict[str, Any] = {"available": True, "n_candidates": n, "rival_rule": rule, "top2": list(top),
                           "ext_nonempty": bool(ext.any()), "chance": {"discriminative": chance_d, "event_plus_onset": chance_e},
                           "hit": {g: {} for g in GT_KINDS}}
    for m, q in nominees.items():
        out["hit"]["discriminative"][m] = None if q is None else float(q in top)
        out["hit"]["event_plus_onset"][m] = None if q is None else float(ext[int(q)])
    return out


def _summarize_set(rows: list[dict[str, Any]]) -> dict[str, Any]:
    av = [r for r in rows if r["available"]]
    out: dict[str, Any] = {"n_episodes": len(rows), "n_scored": len(av),
                           "rival_rule_counts": {k: sum(r["rival_rule"] == k for r in av) for k in ("second_nearest", "nearest_other_class", "none")}}
    for g in GT_KINDS:
        sub = [r for r in av if g == "discriminative" or r["ext_nonempty"]]
        blk: dict[str, Any] = {"n": len(sub), "chance": float(np.mean([r["chance"][g] for r in sub])) if sub else None,
                               "hit_rate": {}, "hit_minus_chance": {}}
        for m in ALL_METHODS:
            h = [(r["hit"][g][m], r["chance"][g]) for r in sub if r["hit"][g][m] is not None]
            blk["hit_rate"][m] = float(np.mean([a for a, _ in h])) if h else None
            blk["hit_minus_chance"][m] = float(np.mean([a - c for a, c in h])) if h else None
        out[g] = blk
    return out


def _run_seed(task: dict[str, Any]) -> dict[str, Any]:
    with q1.block_length_override(q1.BLOCK_LEN):
        return _run_seed_disc(task)


def _run_seed_disc(task: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread()
    seed = int(task["seed"])
    vd, ma, me = int(task["valid_draws"]), int(task["max_attempts"]), task["max_episodes"]
    t0 = time.perf_counter()
    off = (seed - 1701) * 40
    tr_eps, ca_eps = [], []
    for rep in range(30):
        p = simulation.simulate_panel("discrete", seed=2711, countries=8, quarters=40, replicate=off + rep, role="development")
        (tr_eps if rep < 20 else ca_eps).extend(_extract_with_onset(p, replicate=off + rep))
    sh_off = (seed - 1701) * 20
    sh_eps = []
    for rep in range(20):
        p = simulation.simulate_panel("shift", seed=8711, countries=8, quarters=40, replicate=sh_off + rep, role="heldout")
        sh_eps.extend(_extract_with_onset(p, replicate=sh_off + rep))
    if me is not None:
        ca_eps, sh_eps = ca_eps[:me], sh_eps[:me]

    donors = _donor_pool(tr_eps)
    scales = _make_edit_scales(tr_eps, caliper=0.50)
    budget = interventions.EditBudget(valid=vd, attempts=ma)
    tr_c = np.array([e["country"] for e in tr_eps])
    tr_s = np.stack([e["shape"] for e in tr_eps])
    ca_s, sh_s = (np.stack([e["shape"] for e in s]) for s in (ca_eps, sh_eps))
    ig_baseline = tr_s.mean(axis=0)

    recorded: dict[str, Any] = {}
    orig_cc = xb._candidate_controls

    def recording_cc(*a, **k):
        recorded["cand"] = orig_cc(*a, **k)
        return recorded["cand"]

    out: dict[str, Any] = {}
    xb._candidate_controls = recording_cc
    try:
        for rk in task["representations"]:
            enc = None if rk == "identity" else _fit_transformer_es(tr_s, seed=seed, max_epochs=80, patience=8)[0]
            tr_f, ca_f, sh_f = (_encode_batch(enc, s, kind=rk) for s in (tr_s, ca_s, sh_s))
            med = prototypes.fit_observed(tr_f, tr_c, 4, seed=seed, starts=10)
            med_cls = np.array([tr_eps[int(i)]["label"] for i in med.indices])

            def _collect(eps, feats, e_seed):
                labs, mars = prototypes.assign(feats, med)
                rows = []
                for i, ep in enumerate(eps):
                    recorded.clear()
                    res = xb.assay_episode(
                        ep, encoder_model=enc, kind=rk, med_vectors=med.vectors, incumbent=int(labs[i]),
                        orig_margin=float(mars[i]), donors=donors, scales=scales, budget=budget, edit_seed=e_seed,
                        ig_baseline=ig_baseline, ig_steps=int(task["ig_steps"]),
                    )
                    cand = sorted(recorded.get("cand", {}))
                    rival, rule = pick_rival(feats[i], med.vectors, med_cls, ep["label"])
                    rows.append(_episode_rows(res, cand, ep, ep["label"], rival, rule, e_seed, rk))
                return rows

            out[rk] = {"calibration": _summarize_set(_collect(ca_eps, ca_f, 3711 + seed)),
                       "shift": _summarize_set(_collect(sh_eps, sh_f, 6721 + seed))}
    finally:
        xb._candidate_controls = orig_cc
    return {"seed": seed, "block_length": q1.BLOCK_LEN, "elapsed_s": round(time.perf_counter() - t0, 3), "representations": out}


def aggregate(shards: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for rk in shards[0]["representations"]:
        rows = [s["representations"][rk] for s in shards]
        blk: dict[str, Any] = {"n_seeds": len(rows)}
        for ev in SETS:
            sets = [r[ev] for r in rows]
            blk[ev] = {"rival_rule_counts": {k: int(sum(s["rival_rule_counts"][k] for s in sets)) for k in sets[0]["rival_rule_counts"]}}
            for g in GT_KINDS:
                hmc = {m: [s[g]["hit_minus_chance"][m] for s in sets] for m in ALL_METHODS}
                blk[ev][g] = {
                    "mean_hit_rate": {m: _ms([s[g]["hit_rate"][m] for s in sets]) for m in ALL_METHODS},
                    "mean_chance": _ms([s[g]["chance"] for s in sets]),
                    "mean_hit_minus_chance": {m: _ms(v) for m, v in hmc.items()},
                    "above_chance": q1._above_chance(hmc),
                    "margin_drop_minus": q1._contrast(hmc),
                }
        summary[rk] = blk
    for ev in SETS:
        for g in GT_KINDS:
            keys = [(rk, m) for rk in summary for m in METHODS]
            adj = _holm([float(summary[rk][ev][g]["above_chance"][m].get("p_wilcoxon_greater", 1.0)) for rk, m in keys])
            for (rk, m), p in zip(keys, adj):
                st = summary[rk][ev][g]["above_chance"][m]
                st["p_holm_greater"] = round(p, 6)
                st["above_chance_decision"] = bool((st.get("mean") or 0.0) > 0 and p < 0.05)
    summary["s4_event_mask_reference"] = _s4_reference()
    return summary


def _s4_reference() -> dict[str, Any] | None:
    path = S4_SUMMARY if S4_SUMMARY.exists() else Path(__file__).resolve().parents[2] / S4_SUMMARY
    if not path.exists():
        return None
    ref = json.loads(path.read_text(encoding="utf-8"))["summary"]
    return {"note": "S4 (xai-localization-q1) planted-event-mask results, read not recomputed",
            **{rk: {ev: {"mean_hit_minus_chance": ref[rk][ev]["mean_hit_minus_chance"], "mean_chance": ref[rk][ev]["mean_chance"],
                          "above_chance": ref[rk][ev]["above_chance"]} for ev in SETS} for rk in ref if rk != "reference_2_quarter"}}


def run_benchmark(
    *,
    output_dir: Path,
    seeds: tuple[int, ...] = SEEDS_25,
    representations: tuple[str, ...] = ("identity", "transformer"),
    valid_draws: int = 64,
    max_attempts: int = 512,
    max_episodes: int | None = None,
    ig_steps: int = 64,
    workers: int = 10,
    subset_note: str = "full 25-seed design",
    execute: bool = False,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    decl = {
        "protocol_context": "S6 of the FG-TPL gate-v2 plan: discriminative ground truth, 1-quarter blocks",
        "post_hoc": "added after the S4 results were known (post hoc)",
        "spec_S6": ("Discriminative ground truth. S4 showed all three methods far below chance against the planted-event mask "
                    "(hit ~0.30 vs chance ~0.55, every seed). Diagnosis: simulation._shape_signal marks ages 1-3 (4-7 for class 3) "
                    "but excludes the onset step at age 0, which dominates the normalized window. New ground truth per episode: the "
                    "quarters where the noiseless template window of the true class differs most, after the same shape transform, from "
                    "that of the rival medoid's class (same onset); hit = nominee among the top-2 discriminative quarters within the "
                    "candidate starts; chance = 2/|candidates|. Same tests as S4 (one-sided Wilcoxon over 25 seeds, Holm over 3 methods x 2 "
                    "encoders, shift primary; margin drop vs Shapley/IG secondary). Also report hit against the event mask extended to "
                    "include the onset quarter."),
        "spec_S2": "declaration.json is written before any computation; results are reported whatever their sign.",
        "ground_truth": {
            "onset": "first index with positive panel.shape_signal, in window coordinates (equals first segment index - 1 for classes 0-2, - 4 for class 3)",
            "templates": "same four templates as simulation._shape_signal, zero before onset, centered and L2-normalized (amplitude irrelevant)",
            "rival": "class of the second-nearest medoid to the episode features; if equal to the true class, the nearest medoid of a different class (counted in summary)",
            "discriminative_quarters": "top-2 of |shape_true - shape_rival| over the candidate quarters (blocks with a valid caliper-matched control)",
            "hit": "nominee quarter in the top-2",
            "chance": "min(2, n_candidates) / n_candidates, averaged over episodes",
            "episodes": "all assayed episodes with a candidate set and a label",
            "secondary_ground_truth": "event mask (generator segments) extended with the onset quarter; own chance = share of candidates in the mask; episodes with a nonempty mask",
        },
        "hypotheses": {
            "H_primary": "per method and encoder, the per-seed mean of (hit - chance) against the discriminative ground truth is greater than 0 on the shift set",
            "H_secondary_contrast": "margin_drop minus shapley and margin_drop minus integrated_gradients, paired per seed, two-sided",
            "H_secondary_set": "same tests on the calibration (discrete) set, and on the event-plus-onset ground truth",
        },
        "methods": list(q1.METHODS),
        "placebo": "uniform random candidate block (existing placebo phase stream); reported, not tested",
        "block_length": q1.BLOCK_LEN,
        "candidate_starts": list(range(1, 8 - q1.BLOCK_LEN)),
        "n_coalitions": 2 ** (8 - q1.BLOCK_LEN - 1),
        "edit_rule": "as in S4: xai_localization_q1._draw_phase_edits_window_anchored under block_length_override(1)",
        "seeds": list(seeds),
        "declared_subset": subset_note,
        "representations": list(representations),
        "sets": {"calibration": "discrete development replicates 20-29, edit seed 3711+seed", "shift": "held-out shift panels, edit seed 6721+seed"},
        "valid_draws": valid_draws,
        "max_attempts": max_attempts,
        "max_episodes_per_set": max_episodes,
        "ig_steps": ig_steps,
        "tests": {
            "primary": "one-sided exact Wilcoxon signed-rank over seeds, per-seed mean(hit - chance) > 0; Holm over 3 methods x 2 encoders (6 tests) on the shift set; decision: mean > 0 and Holm p < 0.05",
            "secondary_contrast": "two-sided exact Wilcoxon on per-seed (margin_drop - shapley) and (margin_drop - ig), Holm over the two within encoder",
            "secondary_set": "calibration set and the event-plus-onset ground truth, same tests",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "declaration.json").write_text(json.dumps(decl, indent=2) + "\n", encoding="utf-8")
    if not execute:
        return decl
    tasks = [{"seed": s, "representations": list(representations), "valid_draws": valid_draws,
              "max_attempts": max_attempts, "max_episodes": max_episodes, "ig_steps": ig_steps} for s in seeds]
    t0 = time.perf_counter()
    if workers <= 1 or len(tasks) <= 1:
        shards = [_run_seed(t) for t in tasks]
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            shards = list(ex.map(_run_seed, tasks))
    out = {**decl, "elapsed_seconds": round(time.perf_counter() - t0, 3), "summary": aggregate(shards),
           "per_seed_elapsed_s": {str(s["seed"]): s["elapsed_s"] for s in shards}}
    (output_dir / "shards.json").write_text(json.dumps(shards, indent=2) + "\n", encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Localization against a discriminative ground truth (1-quarter blocks).")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS_25))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--subset-note", default="full 25-seed design")
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args(argv)
    out = run_benchmark(output_dir=a.output_dir.resolve(), seeds=tuple(a.seeds), workers=a.workers,
                        max_episodes=a.max_episodes, subset_note=a.subset_note, execute=a.execute)
    print(json.dumps(out.get("summary", out), indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
