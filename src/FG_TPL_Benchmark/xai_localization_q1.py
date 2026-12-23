"""Localization of margin drop, exact block Shapley and integrated gradients with 1-quarter blocks (S4 of the gate-v2 plan).

With the 2-quarter blocks of `xai_baselines` the chance hit rate is about 0.83 (planted events of three or
four quarters sit near the window centre), so localization there is almost uninformative.  This module
re-runs the same assay with blocks of ONE quarter: candidate starts `interior_starts(8, 1)` = 1..6, exact
Shapley over 2**6 coalitions, IG summed per single quarter, margin-drop nominee = argmax of the mean margin
drop over single-quarter edits, placebo = uniform random candidate.

IMPORTANT deviation: the existing edit rule re-levels the donor block to the mean of the edited block, which
is an identity edit for a one-quarter block (margin drop identically 0).  For length 1 the drawing is therefore
replaced by `_draw_phase_edits_window_anchored` (donor deviation from its window mean, re-levelled to the mean
of the episode window).  No existing module is modified.  The block length is overridden inside each worker process by
`block_length_override`, which sets `BLOCK_LENGTH` in every loaded `FG_TPL*` module that carries it and
rebinds the length-defaulted helpers of `attribution_baselines` (`block_sums`, `localization_hit`,
`chance_hit_rate`) whose default arguments were frozen at import time.  The override is restored on exit.

Same panels, encoders, medoids, donors, edit scales and edit-seed conventions as `xai_baselines`
(calibration split edit seed 3711+seed, shift 6721+seed), so the episodes are identical.  The gate,
stability refits and Delta_XAI of `xai_baselines` are not recomputed: only localization is the object here.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from FG_TPL import attribution_baselines as ab
from FG_TPL import interventions, prototypes, simulation
from FG_TPL_Benchmark import e3_margin_drop as emd
from FG_TPL_Benchmark import xai_baselines as xb
from FG_TPL_Benchmark.e3_campaign import _fit_transformer_es, _set_single_thread
from FG_TPL_Benchmark.e3_concept import _donor_pool, _encode_batch, _make_edit_scales
from FG_TPL_Benchmark.e3_shift_25_b9_b10 import SEEDS_25, _holm, _ms, _paired_stats

METHODS = ("margin_drop", "shapley", "integrated_gradients")
ALL_METHODS = (*METHODS, "placebo")
SETS = ("calibration", "shift")
BLOCK_LEN = 1
REFERENCE_SUMMARY = Path("FG-TPL/Benchmarks/xai-baselines/summary.json")


def _draw_phase_edits_window_anchored(x, shape, starts, donors, scales, budget, rng):
    """`e3_margin_drop._draw_phase_edits` with a window-level anchor, valid for any block length.

    The existing rule re-levels the donor block to the mean of the edited block, which for a ONE-quarter
    block returns exactly `x[start]` (an identity edit: margin drop is identically zero).  Here the donor
    quarter keeps its deviation from the donor window mean and is re-levelled to the mean of `x`:
    `repl = donor_block - mean(donor_window) + mean(x)`.  Everything else (validity floor, displacement
    metrics, draw order and rng use) is identical to the existing function.
    """
    length = emd.BLOCK_LENGTH
    rows: dict[int, list] = {}
    n_donors = len(donors)
    x_level = float(x.mean())
    for start in starts:
        stop = start + length
        col: list = []
        for _ in range(budget.attempts):
            pick = int(rng.integers(0, n_donors))
            vals = np.asarray(donors[pick].values, dtype=np.float64)
            repl = vals[start:stop] - float(vals.mean()) + x_level
            edited = x.copy()
            edited[start:stop] = repl
            centered = edited - edited.mean()
            intensity = float(np.linalg.norm(centered))
            if not np.isfinite(intensity) or intensity <= scales.min_intensity:
                col.append(None)
                continue
            metrics = np.array(
                [
                    (repl[0] - x[start]) / scales.boundary,
                    (repl[-1] - x[stop - 1]) / scales.boundary,
                    float(np.linalg.norm(edited - x)) / scales.raw,
                    float(np.linalg.norm(centered / intensity - shape)) / scales.shape,
                ],
                dtype=np.float64,
            )
            col.append((edited, metrics))
        rows[start] = col
    return rows


@contextlib.contextmanager
def block_length_override(length: int = BLOCK_LEN) -> Iterator[None]:
    """Set every module-level `BLOCK_LENGTH` alias of the FG-TPL packages to `length`, then restore."""
    saved_attrs: list[tuple[Any, str, Any]] = []
    for name, mod in list(sys.modules.items()):
        if mod is not None and name.split(".")[0] in ("FG_TPL", "FG_TPL_Benchmark") and "BLOCK_LENGTH" in vars(mod):
            saved_attrs.append((mod, "BLOCK_LENGTH", mod.BLOCK_LENGTH))
    orig = {k: getattr(ab, k) for k in ("block_sums", "localization_hit", "chance_hit_rate")}
    orig_draw = (emd._draw_phase_edits, xb._draw_phase_edits)

    def block_sums(attr, starts, length=length):
        return orig["block_sums"](attr, starts, length)

    def localization_hit(top_start, event_mask, length=length):
        return orig["localization_hit"](top_start, event_mask, length)

    def chance_hit_rate(starts, event_mask, length=length):
        return orig["chance_hit_rate"](starts, event_mask, length)

    for mod, attr, _ in saved_attrs:
        setattr(mod, attr, length)
    ab.block_sums, ab.localization_hit, ab.chance_hit_rate = block_sums, localization_hit, chance_hit_rate
    emd._draw_phase_edits = xb._draw_phase_edits = _draw_phase_edits_window_anchored
    try:
        yield
    finally:
        for mod, attr, val in saved_attrs:
            setattr(mod, attr, val)
        for k, v in orig.items():
            setattr(ab, k, v)
        emd._draw_phase_edits, xb._draw_phase_edits = orig_draw


def _episode_row(res: dict[str, Any]) -> dict[str, Any]:
    """Per-episode hit, chance and (hit - chance) for each method, from one `assay_episode` result."""
    if not res["available"]:
        return {"available": False, "event_in_window": False}
    chance = float(res["chance"])
    hit = {**res["hit"], "placebo": res["hit_placebo"]}
    return {
        "available": True,
        "event_in_window": bool(res["event_in_window"]),
        "chance": chance,
        "hit": {m: None if h is None else bool(h) for m, h in hit.items()},
        "hit_minus_chance": {m: None if h is None else float(h) - chance for m, h in hit.items()},
        "nominee": res["nominee"],
    }


def _summarize_set(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-seed means over episodes with a nonempty event in the window."""
    av = [r for r in rows if r["available"] and r["event_in_window"]]
    out: dict[str, Any] = {"n_episodes": len(rows), "n_localizable": len(av)}
    out["hit_rate"], out["hit_minus_chance"] = {}, {}
    for m in ALL_METHODS:
        h = [r["hit"][m] for r in av if r["hit"][m] is not None]
        d = [r["hit_minus_chance"][m] for r in av if r["hit_minus_chance"][m] is not None]
        out["hit_rate"][m] = float(np.mean(h)) if h else None
        out["hit_minus_chance"][m] = float(np.mean(d)) if d else None
    out["chance"] = float(np.mean([r["chance"] for r in av])) if av else None
    return out


def _run_seed(task: dict[str, Any]) -> dict[str, Any]:
    with block_length_override(BLOCK_LEN):
        return _run_seed_q1(task)


def _run_seed_q1(task: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread()
    seed = int(task["seed"])
    vd, ma, me = int(task["valid_draws"]), int(task["max_attempts"]), task["max_episodes"]
    t0 = time.perf_counter()

    off = (seed - 1701) * 40
    tr_eps, ca_eps = [], []
    for rep in range(30):  # replicates 0-19 train, 20-29 calibration (30-39 held-out discrete is not used here)
        p = simulation.simulate_panel("discrete", seed=2711, countries=8, quarters=40, replicate=off + rep, role="development")
        eps = xb._extract_with_events(p, replicate=off + rep)
        (tr_eps if rep < 20 else ca_eps).extend(eps)
    sh_off = (seed - 1701) * 20
    sh_eps = []
    for rep in range(20):
        p = simulation.simulate_panel("shift", seed=8711, countries=8, quarters=40, replicate=sh_off + rep, role="heldout")
        sh_eps.extend(xb._extract_with_events(p, replicate=sh_off + rep))
    if me is not None:
        ca_eps, sh_eps = ca_eps[:me], sh_eps[:me]

    donors = _donor_pool(tr_eps)
    scales = _make_edit_scales(tr_eps, caliper=0.50)
    budget = interventions.EditBudget(valid=vd, attempts=ma)
    tr_c = np.array([e["country"] for e in tr_eps])
    tr_s = np.stack([e["shape"] for e in tr_eps])
    ca_s, sh_s = (np.stack([e["shape"] for e in s]) for s in (ca_eps, sh_eps))
    ig_baseline = tr_s.mean(axis=0)

    out: dict[str, Any] = {}
    for rk in task["representations"]:
        enc = None if rk == "identity" else _fit_transformer_es(tr_s, seed=seed, max_epochs=80, patience=8)[0]
        tr_f, ca_f, sh_f = (_encode_batch(enc, s, kind=rk) for s in (tr_s, ca_s, sh_s))
        med = prototypes.fit_observed(tr_f, tr_c, 4, seed=seed, starts=10)

        def _collect(eps, feats, e_seed):
            labs, mars = prototypes.assign(feats, med)
            rows = []
            for i, ep in enumerate(eps):
                res = xb.assay_episode(
                    ep, encoder_model=enc, kind=rk, med_vectors=med.vectors, incumbent=int(labs[i]),
                    orig_margin=float(mars[i]), donors=donors, scales=scales, budget=budget, edit_seed=e_seed,
                    ig_baseline=ig_baseline, ig_steps=int(task["ig_steps"]),
                )
                rows.append(_episode_row(res))
            return rows

        out[rk] = {
            "calibration": _summarize_set(_collect(ca_eps, ca_f, 3711 + seed)),
            "shift": _summarize_set(_collect(sh_eps, sh_f, 6721 + seed)),
        }
    return {"seed": seed, "block_length": BLOCK_LEN, "elapsed_s": round(time.perf_counter() - t0, 3), "representations": out}


def _above_chance(per_seed: dict[str, list[float | None]]) -> dict[str, Any]:
    """One-sided Wilcoxon of per-seed mean(hit - chance) > 0 per method; Holm is applied by the caller."""
    return {m: _paired_stats([v for v in per_seed[m] if v is not None]) for m in per_seed}


def _contrast(per_seed: dict[str, list[float | None]]) -> dict[str, Any]:
    res, ps = {}, []
    for m in ("shapley", "integrated_gradients"):
        d = [a - b for a, b in zip(per_seed["margin_drop"], per_seed[m]) if a is not None and b is not None]
        res[m] = _paired_stats(d)  # margin_drop - method, two-sided p in p_wilcoxon_two_sided
        ps.append(res[m].get("p_wilcoxon_two_sided", 1.0))
    for k, hp in zip(res, _holm(ps)):
        res[k]["p_holm_two_sided"] = round(hp, 6)
    return res


def _reference() -> dict[str, Any] | None:
    """2-quarter localization means of the existing xai-baselines run (read, never recomputed)."""
    path = REFERENCE_SUMMARY if REFERENCE_SUMMARY.exists() else Path(__file__).resolve().parents[2] / REFERENCE_SUMMARY
    if not path.exists():
        return None
    ref = json.loads(path.read_text(encoding="utf-8"))["summary"]
    note = "xai-baselines (2-quarter blocks); 'calibration' here maps to its held-out discrete evaluation set"
    return {"note": note, **{rk: {"discrete_eval": ref[rk]["localization"]["discrete_eval"]["mean"],
                                    "shift": ref[rk]["localization"]["shift"]["mean"]} for rk in ref}}


def aggregate(shards: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for rk in shards[0]["representations"]:
        rows = [s["representations"][rk] for s in shards]
        blk: dict[str, Any] = {"n_seeds": len(rows)}
        for ev in SETS:
            sets = [r[ev] for r in rows]
            hmc = {m: [s["hit_minus_chance"][m] for s in sets] for m in ALL_METHODS}
            blk[ev] = {
                "mean_hit_rate": {m: _ms([s["hit_rate"][m] for s in sets]) for m in ALL_METHODS},
                "mean_chance": _ms([s["chance"] for s in sets]),
                "mean_hit_minus_chance": {m: _ms(v) for m, v in hmc.items()},
                "above_chance": _above_chance(hmc),
                "margin_drop_minus": _contrast(hmc),
            }
        summary[rk] = blk
    # Holm over 3 methods x 2 encoders of the one-sided p-values, shift (primary) and calibration (secondary)
    for ev in SETS:
        keys = [(rk, m) for rk in summary for m in METHODS]
        adj = _holm([float(summary[rk][ev]["above_chance"][m].get("p_wilcoxon_greater", 1.0)) for rk, m in keys])
        for (rk, m), p in zip(keys, adj):
            st = summary[rk][ev]["above_chance"][m]
            st["p_holm_greater"] = round(p, 6)
            st["above_chance_decision"] = bool((st.get("mean") or 0.0) > 0 and p < 0.05)
    summary["reference_2_quarter"] = _reference()
    return summary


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
    starts = list(range(1, 8 - BLOCK_LEN))
    decl = {
        "protocol_context": "S4 of the FG-TPL gate-v2 plan: localization with 1-quarter blocks (pre-declared)",
        "spec_S4": ("Localization with 1-quarter blocks (module src/FG_TPL_Benchmark/xai_localization_q1.py, results "
                    "FG-TPL/Benchmarks/xai-localization-q1/). Same panels and seeds; candidate blocks of length 1 "
                    "(starts 1..6, exact Shapley over 64 coalitions), methods margin drop, Shapley, IG, plus placebo. "
                    "Primary per method: per-seed mean of (hit - chance) over episodes with an event; one-sided "
                    "Wilcoxon over 25 seeds that it exceeds 0, Holm over 3 methods x 2 encoders; secondary paired "
                    "contrasts margin drop vs Shapley and vs IG. Sets: calibration (discrete) and shift."),
        "spec_S2": "declaration.json is written before any computation; results are reported whatever their sign.",
        "hypotheses": {
            "H_primary": "for each method in {margin_drop, shapley, integrated_gradients} and each encoder, the per-seed mean of "
                         "(hit - chance) over episodes with a nonempty event in the window is greater than 0 on the shift set",
            "H_secondary_contrast": "margin_drop vs shapley and margin_drop vs integrated_gradients, paired per seed, two-sided",
            "H_secondary_set": "the same per-method tests on the calibration (discrete) set are reported as secondary",
        },
        "methods": list(METHODS),
        "placebo": "uniform random candidate block (existing 'placebo' phase stream); reported, not tested",
        "block_length": BLOCK_LEN,
        "candidate_starts": starts,
        "n_coalitions": 2 ** len(starts),
        "length_override": "block_length_override sets BLOCK_LENGTH in every loaded FG_TPL/FG_TPL_Benchmark module and the "
                           "attribution_baselines length defaults, inside each worker; existing modules are not modified",
        "edit_rule": "the existing donor-block edit re-levels to the mean of the edited block, an identity edit for 1-quarter blocks; "
                     "here repl = donor quarter - mean(donor window) + mean(episode window) (_draw_phase_edits_window_anchored); "
                     "validity floor, displacement metrics, caliper pairing, draw order and rng streams are unchanged",
        "hit_definition": "nominee quarter is a planted event quarter (generator segments within the extracted window)",
        "chance_definition": "share of candidate blocks (with a valid caliper-matched control) whose quarter is an event quarter",
        "seeds": list(seeds),
        "declared_subset": subset_note,
        "representations": list(representations),
        "sets": {"calibration": "discrete development replicates 20-29 of the seed block, edit seed 3711+seed",
                 "shift": "held-out shift panels of the 25-seed experiment, edit seed 6721+seed"},
        "valid_draws": valid_draws,
        "max_attempts": max_attempts,
        "max_episodes_per_set": max_episodes,
        "ig_steps": ig_steps,
        "tests": {
            "primary": "one-sided exact Wilcoxon signed-rank over seeds, per-seed mean(hit - chance) > 0; Holm over 3 methods x 2 "
                       "encoders (6 tests) on the shift set; decision: mean > 0 and Holm p < 0.05",
            "secondary_contrast": "two-sided exact Wilcoxon on per-seed (margin_drop - shapley) and (margin_drop - ig), Holm over the two within encoder",
            "secondary_set": "calibration set, same tests, Holm over the same 6",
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
    ap = argparse.ArgumentParser(description="Localization with 1-quarter blocks: margin drop vs Shapley vs IG.")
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
