"""Post hoc sensitivity of S6 (discriminative ground truth), 1-quarter blocks (S8 of the gate-v2 plan).

S6 was itself declared post hoc.  This module probes how much its conclusions depend on two arbitrary choices of
that ground truth: the number of discriminative quarters kept (top-2) and the rival rule (second-nearest medoid,
with a fallback to the nearest medoid of another class).  It reports, per method, encoder and set:

* hit minus chance against the top-1, top-2 and top-3 discriminative quarters (chance = k / |candidates|);
* top-2 hit minus chance restricted to episodes whose rival came from the second-nearest rule;
* the share of nominations that fall on the onset quarter (and on the quarter before it), next to the share a
  uniform nominee would put there.

Nothing is modified in `xai_localization_discriminative` or `xai_localization_q1`: the per-seed runner of the
former is called unchanged, with its per-episode row builder and set summarizer swapped for richer ones inside
the worker, so panels, encoders, medoids, edit seeds, candidates and nominees are identical to the S6 run.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from FG_TPL import interventions
from FG_TPL_Benchmark import xai_localization_discriminative as disc
from FG_TPL_Benchmark import xai_localization_q1 as q1
from FG_TPL_Benchmark.e3_shift_25_b9_b10 import SEEDS_25, _holm, _ms

METHODS = q1.METHODS
ALL_METHODS = q1.ALL_METHODS
SETS = q1.SETS
GT_KINDS = ("top1", "top2", "top3", "top2_second_nearest")
TOP_K = {"top1": 1, "top2": 2, "top3": 3, "top2_second_nearest": 2}
S6_SUMMARY = Path("FG-TPL/Benchmarks/xai-localization-discriminative/summary.json")


def topk_chance_hits(true_class: int, rival_class: int, onset: int, cand, nominee: int | None) -> dict[str, Any]:
    """Hit and chance for top-1, top-2 and top-3 discriminative quarters of one episode and one nominee."""
    cand = sorted(int(c) for c in cand)
    n = len(cand)
    out = {}
    for name, k in (("top1", 1), ("top2", 2), ("top3", 3)):
        top = disc.discriminative_quarters(true_class, rival_class, onset, cand, k=k)
        out[name] = {"chance": len(top) / n, "hit": None if nominee is None else float(nominee in top)}
    return out


def onset_indicators(onset: int, cand, nominee: int | None) -> dict[str, Any]:
    """Nomination on the onset quarter / the quarter before it, and the uniform-nominee chance of each."""
    cand = [int(c) for c in cand]
    n = len(cand)
    return {"chance_onset": float(onset in cand) / n, "chance_pre": float((onset - 1) in cand) / n,
            "on_onset": None if nominee is None else float(int(nominee) == onset),
            "on_pre": None if nominee is None else float(int(nominee) == onset - 1)}


def _episode_rows(res, cand, ep, true_class, rival_class, rule, edit_seed, kind) -> dict[str, Any]:
    if not res["available"] or not cand or true_class is None:
        return {"available": False}
    cand = sorted(int(c) for c in cand)
    plc = int(interventions.phase_rng(edit_seed, f"{kind}:{ep['key']}", "placebo").choice(cand))  # same stream as S6
    nominees = {**res["nominee"], "placebo": plc}
    row: dict[str, Any] = {"available": True, "n_candidates": len(cand), "rival_rule": rule, "onset": int(ep["onset"]),
                           "topk": {}, "onset_ind": {}}
    for m, q in nominees.items():
        row["topk"][m] = topk_chance_hits(true_class, rival_class, ep["onset"], cand, q)
        row["onset_ind"][m] = onset_indicators(ep["onset"], cand, q)
    return row


def _summarize_set(rows: list[dict[str, Any]]) -> dict[str, Any]:
    av = [r for r in rows if r["available"]]
    out: dict[str, Any] = {"n_episodes": len(rows), "n_scored": len(av),
                           "rival_rule_counts": {k: sum(r["rival_rule"] == k for r in av) for k in ("second_nearest", "nearest_other_class", "none")}}
    for g in GT_KINDS:
        base = "top2" if g == "top2_second_nearest" else g
        sub = [r for r in av if g != "top2_second_nearest" or r["rival_rule"] == "second_nearest"]
        blk: dict[str, Any] = {"n": len(sub), "chance": float(np.mean([r["topk"]["margin_drop"][base]["chance"] for r in sub])) if sub else None,
                               "hit_rate": {}, "hit_minus_chance": {}}
        for m in ALL_METHODS:
            h = [(r["topk"][m][base]["hit"], r["topk"][m][base]["chance"]) for r in sub if r["topk"][m][base]["hit"] is not None]
            blk["hit_rate"][m] = float(np.mean([a for a, _ in h])) if h else None
            blk["hit_minus_chance"][m] = float(np.mean([a - c for a, c in h])) if h else None
        out[g] = blk
    share: dict[str, Any] = {"n": len(av), "chance_onset": float(np.mean([r["onset_ind"]["margin_drop"]["chance_onset"] for r in av])) if av else None,
                             "chance_pre": float(np.mean([r["onset_ind"]["margin_drop"]["chance_pre"] for r in av])) if av else None,
                             "share_onset": {}, "share_pre": {}}
    for m in ALL_METHODS:
        for key, name in (("on_onset", "share_onset"), ("on_pre", "share_pre")):
            v = [r["onset_ind"][m][key] for r in av if r["onset_ind"][m][key] is not None]
            share[name][m] = float(np.mean(v)) if v else None
    out["onset_share"] = share
    return out


def _run_seed(task: dict[str, Any]) -> dict[str, Any]:
    """The S6 per-seed runner, unchanged, with this module's row builder and summarizer swapped in (per process)."""
    saved = (disc._episode_rows, disc._summarize_set)
    disc._episode_rows, disc._summarize_set = _episode_rows, _summarize_set
    try:
        return disc._run_seed(task)
    finally:
        disc._episode_rows, disc._summarize_set = saved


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
                    "mean_n_episodes": _ms([s[g]["n"] for s in sets]),
                    "mean_hit_rate": {m: _ms([s[g]["hit_rate"][m] for s in sets]) for m in ALL_METHODS},
                    "mean_chance": _ms([s[g]["chance"] for s in sets]),
                    "mean_hit_minus_chance": {m: _ms(v) for m, v in hmc.items()},
                    "above_chance": q1._above_chance(hmc),
                    "margin_drop_minus": q1._contrast(hmc),
                }
            blk[ev]["onset_share"] = {
                "mean_chance_onset": _ms([s["onset_share"]["chance_onset"] for s in sets]),
                "mean_chance_pre_onset": _ms([s["onset_share"]["chance_pre"] for s in sets]),
                "share_on_onset": {m: _ms([s["onset_share"]["share_onset"][m] for s in sets]) for m in ALL_METHODS},
                "share_on_pre_onset": {m: _ms([s["onset_share"]["share_pre"][m] for s in sets]) for m in ALL_METHODS},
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
    summary["s6_top2_reference"] = _s6_reference()
    return summary


def _s6_reference() -> dict[str, Any] | None:
    path = S6_SUMMARY if S6_SUMMARY.exists() else Path(__file__).resolve().parents[2] / S6_SUMMARY
    if not path.exists():
        return None
    ref = json.loads(path.read_text(encoding="utf-8"))["summary"]
    return {"note": "S6 (xai-localization-discriminative) top-2 results, read not recomputed",
            **{rk: {ev: {"mean_hit_minus_chance": ref[rk][ev]["discriminative"]["mean_hit_minus_chance"],
                          "mean_chance": ref[rk][ev]["discriminative"]["mean_chance"]} for ev in SETS} for rk in ref if rk in ("identity", "transformer")}}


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
        "protocol_context": "post hoc sensitivity of S6 (discriminative ground truth), S8 of the FG-TPL gate-v2 plan",
        "post_hoc": "post hoc sensitivity of S6, itself post hoc; declared after the S6 results and the round-3 review were known",
        "spec_S8": ("S6 sensitivity (post hoc): top-1 and top-3 discriminative truth, second-nearest-rival subset only, and the share of "
                    "nominations on the onset quarter per method/encoder."),
        "spec_S2": "declaration.json is written before any computation; results are reported whatever their sign, including a contradiction of S6.",
        "reuse": "xai_localization_discriminative._run_seed is called unchanged (its row builder and summarizer are swapped inside the worker); panels, encoders, medoids, edit seeds, candidates and nominees are those of S6",
        "ground_truths": {
            "top1": "the single candidate quarter with the largest |shape_true - shape_rival|; chance 1/|candidates|",
            "top2": "S6's ground truth, recomputed here for comparison; chance 2/|candidates|",
            "top3": "the three candidate quarters with the largest difference; chance min(3, n)/n",
            "top2_second_nearest": "top-2 restricted to episodes whose rival medoid is the second-nearest medoid (rule 'second_nearest'); episodes using the fallback 'nearest_other_class' are dropped",
        },
        "onset_share": {
            "definition": "share of nominations equal to the onset quarter (window coordinates), and to the quarter before it",
            "reference": "share a uniform nominee would put there: 1[onset in candidates] / |candidates|, averaged over episodes",
            "status": "descriptive, not tested",
        },
        "hypotheses": {
            "H_primary": "per method and encoder, per-seed mean (hit - chance) > 0 on the shift set, for each ground truth in top1, top2, top3, top2_second_nearest",
            "H_secondary_contrast": "margin_drop minus shapley and margin_drop minus integrated_gradients, paired per seed, two-sided",
            "H_secondary_set": "same tests on the calibration (discrete) set",
            "interpretation": "if the S6 conclusion (margin drop above chance on identity, behind Shapley/IG on the Transformer) does not hold under these variants, the paper says so",
        },
        "methods": list(q1.METHODS),
        "placebo": "uniform random candidate block (existing placebo phase stream); reported, not tested",
        "block_length": q1.BLOCK_LEN,
        "edit_rule": "as in S4/S6: xai_localization_q1._draw_phase_edits_window_anchored under block_length_override(1)",
        "seeds": list(seeds),
        "declared_subset": subset_note,
        "representations": list(representations),
        "sets": {"calibration": "discrete development replicates 20-29, edit seed 3711+seed", "shift": "held-out shift panels, edit seed 6721+seed"},
        "valid_draws": valid_draws,
        "max_attempts": max_attempts,
        "max_episodes_per_set": max_episodes,
        "ig_steps": ig_steps,
        "tests": {
            "primary": "one-sided exact Wilcoxon signed-rank over seeds, per-seed mean(hit - chance) > 0; Holm over 3 methods x 2 encoders (6 tests) per ground truth on the shift set; decision: mean > 0 and Holm p < 0.05 (shift is primary)",
            "secondary_contrast": "two-sided exact Wilcoxon on per-seed (margin_drop - shapley) and (margin_drop - ig), Holm over the two within encoder",
            "secondary_set": "calibration set, same tests",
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

    ap = argparse.ArgumentParser(description="Post hoc sensitivity of the S6 discriminative localization (1-quarter blocks).")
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
