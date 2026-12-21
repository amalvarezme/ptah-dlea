"""FG-TPL margin drop vs exact block Shapley vs integrated gradients (S9 of the centered-paper plan).

Pre-declared design (written to `declaration.json` before any panel is simulated):

- Same panels, seeds, encoders, medoids (K=4), donor pool, edit scales, phase-disjoint draw
  streams (`interventions.phase_rng`) and thresholds recipe for all three methods.  Models are
  fitted and calibrated on `discrete` (role development) exactly as in
  `e3_shift_25_b9_b10`; evaluation sets are (a) held-out `discrete` replicates 30-39 of the same
  seed block and (b) the held-out `shift` panels of the 25-seed shift experiment.
- Candidate blocks and their controls come from the existing discovery-phase caliper pairing
  (re-implemented verbatim as `_candidate_controls`, which the existing assays inline).
- Nominee (top block): margin drop = argmax of discovery mean margin drop (existing rule);
  Shapley = argmax block Shapley on the discovery draws; IG = argmax block IG.  All restricted to
  the candidate blocks.  Localization hit = nominee quarters intersect the planted event quarters
  (generator `segments`, restricted to the extracted window); chance = share of candidate blocks
  that intersect the event.
- Delta_XAI of a method = mean over episodes of [audit-phase margin-drop contrast of the
  nominee vs its control] - [same contrast for the shared placebo nominee] (the h1b contrast of
  the shift experiment, with the method's nominee substituted).
- Gate risk-coverage: four-condition gate (margin, stability, explanation score, resistance
  `1 - gen_mdrop`); the explanation score is the method's own score of its nominee minus its
  control on the gate-phase draws (margin drop: the existing contrast; Shapley: phi_a - phi_b;
  IG: IG_a - IG_b, deterministic).  Thresholds are medians on the discrete calibration split with
  the existing floors.  Matched-coverage mismatch risk at the seven declared coverages via
  `e3_margin_drop._matched_coverage_curves`.
- Statistics: per-seed paired differences (method - FG-TPL), exact two-sided Wilcoxon
  signed-rank, Holm across the two baselines within each encoder and each metric family.
- Compute: seconds per episode of the attribution step only (discovery scoring + gate scoring;
  shared draw generation and shared audit/placebo contrasts excluded).

Shapley uses draws whose five block replacements are all valid (no caliper pairing is possible
for coalitions); IG is attributed in shape space with the mean training shape as baseline.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from FG_TPL import attribution_baselines as ab
from FG_TPL import evaluation, interventions, prototypes, simulation
from FG_TPL.geometry import interior_starts
from FG_TPL_Benchmark.e3_campaign import _fit_transformer_es, _full_refit_b, _set_single_thread
from FG_TPL_Benchmark.e3_concept import BLOCK_LENGTH, _donor_pool, _encode_batch, _make_edit_scales
from FG_TPL_Benchmark.e3_margin_drop import (
    COVERAGES,
    _caliper_pairs,
    _draw_phase_edits,
    _eval_block_outcomes,
    _extract_event_aligned,
    _matched_coverage_curves,
)
from FG_TPL_Benchmark.e3_shift_25_b9_b10 import SEEDS_25, _holm, _mf, _ms, _paired_stats

METHODS = ("margin_drop", "shapley", "integrated_gradients")
GATE_ARMS = ("B4", "FGTPL_margin_drop", "Shapley", "IG")
_ARM_OF = {"margin_drop": "FGTPL_margin_drop", "shapley": "Shapley", "integrated_gradients": "IG"}
_KEY_RE = re.compile(r":c(\d+):t(\d+)$")


def _extract_with_events(panel, *, replicate: int) -> list[dict[str, Any]]:
    """Event-aligned episodes plus the planted event mask (generator `segments`) in window coordinates."""
    eps = _extract_event_aligned(panel, replicate=replicate)
    for ep in eps:
        c, start = (int(g) for g in _KEY_RE.search(ep["key"]).groups())
        ep["event"] = np.asarray(panel.segments[c, start : start + len(ep["raw"])], dtype=bool)
    return eps


def _candidate_controls(disc_rows, starts, budget, caliper) -> dict[int, tuple[int, list[int]]]:
    """Existing discovery-phase rule: first control block with a full set of caliper-matched pairs."""
    pair_cache = {}
    for a in starts:
        for b in starts:
            if a < b:
                pair_cache[(a, b)] = _caliper_pairs(disc_rows, a, b, budget=budget, caliper=caliper)
    out = {}
    for a in starts:
        for b in starts:
            if a != b:
                idxs = pair_cache[(min(a, b), max(a, b))]
                if len(idxs) == budget.valid:
                    out[a] = (b, idxs)
                    break
    return out


def _shapley_phase(rows, x, starts, margin_fn, n_valid: int) -> dict[int, float] | None:
    idx = [i for i in range(len(rows[starts[0]])) if all(rows[s][i] is not None for s in starts)][:n_valid]
    if len(idx) < n_valid:
        return None
    repl = np.stack([np.stack([rows[s][i][0][s : s + BLOCK_LENGTH] for i in idx]) for s in starts])
    phi, _ = ab.block_shapley(x, starts, repl, margin_fn)
    return {int(s): float(p) for s, p in zip(starts, phi)}


def assay_episode(
    ep, *, encoder_model, kind, med_vectors, incumbent, orig_margin, donors, scales, budget, edit_seed,
    ig_baseline, ig_steps,
) -> dict[str, Any]:
    x, shape = ep["raw"], ep["shape"]
    starts = tuple(interior_starts(len(x), BLOCK_LENGTH))
    ep_key = f"{kind}:{ep['key']}"
    n_methods = {m: None for m in METHODS}
    empty = {"available": False, "score": dict(n_methods), "nominee": dict(n_methods), "aud": dict(n_methods),
             "hit": dict(n_methods), "secs": {m: 0.0 for m in METHODS}}

    def _run_phase(name):
        return _draw_phase_edits(x, shape, starts, donors, scales, budget, interventions.phase_rng(edit_seed, ep_key, name))

    def margin_fn(raw_batch):
        return ab.margins_of_raw(raw_batch, encoder_model=encoder_model, kind=kind, med_vectors=med_vectors, incumbent=incumbent)

    disc_rows = _run_phase("discovery")
    cand = _candidate_controls(disc_rows, starts, budget, scales.caliper)
    if not cand:
        return empty
    secs = {m: 0.0 for m in METHODS}

    # IG (deterministic; computed once, counted once)
    t = time.perf_counter()
    attr, _ = ab.integrated_gradients_margin(
        shape, ig_baseline, encoder_model=encoder_model, kind=kind, med_vectors=med_vectors,
        incumbent=incumbent, steps=ig_steps,
    )
    ig_block = dict(zip((int(s) for s in starts), ab.block_sums(attr, starts)))
    secs["integrated_gradients"] += time.perf_counter() - t

    # discovery nominations
    t = time.perf_counter()
    cache: dict = {}
    md_scores = {}
    for a, (_, idxs) in cand.items():
        _, md = _eval_block_outcomes(
            disc_rows, a, idxs, encoder_model=encoder_model, kind=kind, med_vectors=med_vectors,
            incumbent=incumbent, orig_margin=orig_margin, cache=cache,
        )
        md_scores[a] = float(md.mean())
    secs["margin_drop"] += time.perf_counter() - t
    t = time.perf_counter()
    shap_disc = _shapley_phase(disc_rows, x, starts, margin_fn, budget.valid)
    secs["shapley"] += time.perf_counter() - t

    nominee: dict[str, int | None] = {
        "margin_drop": int(max(md_scores, key=md_scores.get)),
        "shapley": None if shap_disc is None else int(max(cand, key=lambda a: shap_disc[a])),
        "integrated_gradients": int(max(cand, key=lambda a: ig_block[a])),
    }
    a_plc = int(interventions.phase_rng(edit_seed, ep_key, "placebo").choice(sorted(cand)))

    def _contrast(prows, a, pcache):
        b = cand[a][0]
        idxs = _caliper_pairs(prows, a, b, budget=budget, caliper=scales.caliper)
        if len(idxs) < budget.valid:
            return None
        kw = dict(encoder_model=encoder_model, kind=kind, med_vectors=med_vectors, incumbent=incumbent,
                  orig_margin=orig_margin, cache=pcache)
        _, ma = _eval_block_outcomes(prows, a, idxs, **kw)
        _, mb = _eval_block_outcomes(prows, b, idxs, **kw)
        return float((ma - mb).mean())

    # gate phase: each method's own score of nominee minus control
    grows = _run_phase("gate")
    gcache: dict = {}
    score: dict[str, float | None] = dict(n_methods)
    t = time.perf_counter()
    score["margin_drop"] = _contrast(grows, nominee["margin_drop"], gcache)
    secs["margin_drop"] += time.perf_counter() - t
    t = time.perf_counter()
    shap_gate = _shapley_phase(grows, x, starts, margin_fn, budget.valid)
    if shap_gate is not None and nominee["shapley"] is not None:
        a = nominee["shapley"]
        score["shapley"] = float(shap_gate[a] - shap_gate[cand[a][0]])
    secs["shapley"] += time.perf_counter() - t
    a = nominee["integrated_gradients"]
    score["integrated_gradients"] = float(ig_block[a] - ig_block[cand[a][0]])

    # audit phase: margin-drop contrast of each nominee and of the shared placebo (Delta_XAI inputs)
    arows = _run_phase("audit")
    acache: dict = {}
    aud = {m: (None if nominee[m] is None else _contrast(arows, nominee[m], acache)) for m in METHODS}
    aud["placebo"] = _contrast(arows, a_plc, acache)

    # comparators stream: general margin-drop sensitivity (resistance), shared by all arms
    crows = _run_phase("comparators")
    ccache: dict = {}
    blk = []
    for s in starts:
        idxs = [i for i, e in enumerate(crows[s]) if e is not None][: budget.valid]
        if len(idxs) == budget.valid:
            _, md = _eval_block_outcomes(
                crows, s, idxs, encoder_model=encoder_model, kind=kind, med_vectors=med_vectors,
                incumbent=incumbent, orig_margin=orig_margin, cache=ccache,
            )
            blk.append(float(md.mean()))

    event = ep["event"]
    hit = {m: (None if nominee[m] is None else ab.localization_hit(nominee[m], event)) for m in METHODS}
    return {
        "available": True,
        "score": score,
        "nominee": nominee,
        "aud": aud,
        "hit": hit,
        "hit_placebo": ab.localization_hit(a_plc, event),
        "chance": ab.chance_hit_rate(sorted(cand), event),
        "event_in_window": bool(event.any()),
        "gen_mdrop": float(np.mean(blk)) if blk else None,
        "secs": secs,
    }


def _ok(v):
    return v is not None and np.isfinite(v)


def _joint(pairs):
    if not all(_ok(v) for v, _ in pairs):
        return (None, False)
    return (float(min(float(v) / c for v, c in pairs)), bool(all(float(v) >= c for v, c in pairs)))


def _summarize_set(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-seed localization, Delta_XAI and cost of one evaluation set."""
    av = [r for r in rows if r["res"]["available"] and r["res"]["event_in_window"]]
    loc = {}
    dxai = {}
    for m in METHODS:
        hits = [r["res"]["hit"][m] for r in av if r["res"]["hit"][m] is not None]
        loc[m] = float(np.mean(hits)) if hits else None
        d = [r["res"]["aud"][m] - r["res"]["aud"]["placebo"] for r in rows
             if r["res"]["available"] and _ok(r["res"]["aud"][m]) and _ok(r["res"]["aud"]["placebo"])]
        dxai[m] = float(np.mean(d)) if d else None
    loc["placebo_block"] = float(np.mean([r["res"]["hit_placebo"] for r in av])) if av else None
    loc["chance"] = float(np.mean([r["res"]["chance"] for r in av])) if av else None
    secs = {m: float(np.mean([r["res"]["secs"][m] for r in rows])) if rows else None for m in METHODS}
    return {"n_episodes": len(rows), "n_localizable": len(av), "localization": loc, "delta_xai": dxai, "seconds_per_episode": secs}


def _run_seed(task: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread()
    seed = int(task["seed"])
    n_refits, vd, ma = int(task["n_refits"]), int(task["valid_draws"]), int(task["max_attempts"])
    me = task["max_episodes"]
    t0 = time.perf_counter()

    off = (seed - 1701) * 40
    tr_eps, ca_eps, de_eps = [], [], []
    for rep in range(40):
        p = simulation.simulate_panel("discrete", seed=2711, countries=8, quarters=40, replicate=off + rep, role="development")
        eps = _extract_with_events(p, replicate=off + rep)
        (tr_eps if rep < 20 else ca_eps if rep < 30 else de_eps).extend(eps)
    sh_off = (seed - 1701) * 20
    sh_eps = []
    for rep in range(20):
        p = simulation.simulate_panel("shift", seed=8711, countries=8, quarters=40, replicate=sh_off + rep, role="heldout")
        sh_eps.extend(_extract_with_events(p, replicate=sh_off + rep))
    if me is not None:
        ca_eps, de_eps, sh_eps = ca_eps[:me], de_eps[:me], sh_eps[:me]

    donors = _donor_pool(tr_eps)
    scales = _make_edit_scales(tr_eps, caliper=0.50)
    budget = interventions.EditBudget(valid=vd, attempts=ma)
    tr_c = np.array([e["country"] for e in tr_eps])
    tr_s = np.stack([e["shape"] for e in tr_eps])
    ca_s, de_s, sh_s = (np.stack([e["shape"] for e in s]) for s in (ca_eps, de_eps, sh_eps))
    ig_baseline = tr_s.mean(axis=0)

    out: dict[str, Any] = {}
    for rk in task["representations"]:
        enc = None if rk == "identity" else _fit_transformer_es(tr_s, seed=seed, max_epochs=80, patience=8)[0]
        tr_f, ca_f, de_f, sh_f = (_encode_batch(enc, s, kind=rk) for s in (tr_s, ca_s, de_s, sh_s))
        med = prototypes.fit_observed(tr_f, tr_c, 4, seed=seed, starts=10)
        med_cls = np.array([tr_eps[int(i)]["label"] for i in med.indices])
        ca_b, _, _ = _full_refit_b(tr_s, tr_c, enc, med, ca_s, kind=rk, n_refits=n_refits, max_epochs=80, patience=8, seed=4711 + seed)
        sh_b, _, _ = _full_refit_b(tr_s, tr_c, enc, med, sh_s, kind=rk, n_refits=n_refits, max_epochs=80, patience=8, seed=4712 + seed)

        def _collect(eps, feats, stab, e_seed):
            labs, mars = prototypes.assign(feats, med)
            rows = []
            for i, ep in enumerate(eps):
                res = assay_episode(
                    ep, encoder_model=enc, kind=rk, med_vectors=med.vectors, incumbent=int(labs[i]),
                    orig_margin=float(mars[i]), donors=donors, scales=scales, budget=budget, edit_seed=e_seed,
                    ig_baseline=ig_baseline, ig_steps=int(task["ig_steps"]),
                )
                st = None if stab is None or not np.isfinite(stab[i]) else float(stab[i])
                rows.append({"true_class": ep["label"], "assigned": int(labs[i]), "margin": float(mars[i]),
                             "stability": st, "res": res})
            return rows

        ca_rows = _collect(ca_eps, ca_f, ca_b, 3711 + seed)
        de_rows = _collect(de_eps, de_f, None, 3721 + seed)
        sh_rows = _collect(sh_eps, sh_f, sh_b, 6721 + seed)

        # thresholds: medians on the discrete calibration split, existing floors
        def _cal(m):
            return _mf([r["res"]["score"][m] for r in ca_rows if r["res"]["available"]], 1e-4)

        tau_m = _mf([r["margin"] for r in ca_rows], 0.05)
        tau_b = _mf([r["stability"] for r in ca_rows], 0.05)
        tau_rm = _mf([None if r["res"].get("gen_mdrop") is None else 1.0 - r["res"]["gen_mdrop"]
                      for r in ca_rows if r["res"]["available"]], 1e-4)
        tau = {m: _cal(m) for m in METHODS}

        losses = evaluation.mismatch(
            np.array([r["true_class"] for r in sh_rows]), np.array([r["assigned"] for r in sh_rows]),
            med_cls, data_kind="synthetic",
        ).astype(np.float64)
        scored = []
        for r in sh_rows:
            res = r["res"]
            base = [(r["margin"], tau_m), (r["stability"], tau_b)]
            rm = None if not res["available"] or res["gen_mdrop"] is None else 1.0 - res["gen_mdrop"]
            row = {"B4": _joint(base)}
            for m in METHODS:
                sc = res["score"][m] if res["available"] else None
                row[_ARM_OF[m]] = _joint([*base, (sc, tau[m]), (rm, tau_rm)])
            scored.append(row)
        n_common, curves = _matched_coverage_curves(scored, losses, GATE_ARMS)
        sh_sum = _summarize_set(sh_rows)
        sh_sum.update({
            "n_common": int(n_common),
            "full_mismatch": float(losses.mean()),
            "matched_curve": curves,
            "native_coverage": {a: float(np.mean([s[a][1] for s in scored])) for a in GATE_ARMS},
        })
        out[rk] = {"thresholds": {**{m: tau[m] for m in METHODS}, "margin": tau_m, "stability": tau_b, "res_mdrop": tau_rm},
                   "discrete_eval": _summarize_set(de_rows), "shift": sh_sum}
    return {"seed": seed, "elapsed_s": round(time.perf_counter() - t0, 3), "representations": out}


def _diff_stats(per_seed: dict[str, list[float | None]]) -> dict[str, Any]:
    """Method - FG-TPL paired statistics with Holm across the two baselines."""
    res, keys, ps = {}, [], []
    for m in ("shapley", "integrated_gradients"):
        d = [a - b for a, b in zip(per_seed[m], per_seed["margin_drop"]) if a is not None and b is not None]
        st = _paired_stats(d)
        res[m] = st
        keys.append(m)
        ps.append(st.get("p_wilcoxon_two_sided", 1.0))
    for k, hp in zip(keys, _holm(ps)):
        res[k]["p_holm_two_sided"] = round(hp, 6)
    return res


def aggregate(shards: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for rk in shards[0]["representations"]:
        rows = [s["representations"][rk] for s in shards]
        blk: dict[str, Any] = {"n_seeds": len(rows)}
        loc, dx = {}, {}
        for ev in ("discrete_eval", "shift"):
            sets = [r[ev] for r in rows]
            ps_loc = {m: [s["localization"][m] for s in sets] for m in (*METHODS, "placebo_block", "chance")}
            ps_dx = {m: [s["delta_xai"][m] for s in sets] for m in METHODS}
            loc[ev] = {"mean": {m: _ms(v) for m, v in ps_loc.items()}, "vs_fgtpl": _diff_stats(ps_loc)}
            dx[ev] = {"mean": {m: _ms(v) for m, v in ps_dx.items()}, "vs_fgtpl": _diff_stats(ps_dx)}
        blk["localization"], blk["delta_xai"] = loc, dx
        # gate: seed-level 7-point mean matched-coverage risk per arm
        risk: dict[str, list[float | None]] = {}
        for arm in GATE_ARMS:
            vals = []
            for r in rows:
                cs = [r["shift"]["matched_curve"][f"{c:.1f}"][arm] for c in COVERAGES]
                vals.append(float(np.mean(cs)) if all(c is not None for c in cs) else None)
            risk[arm] = vals
        gate = {"mean_7pt_risk": {a: _ms(v) for a, v in risk.items()},
                "full_mismatch": _ms([r["shift"]["full_mismatch"] for r in rows]),
                "native_coverage": {a: _ms([r["shift"]["native_coverage"][a] for r in rows]) for a in GATE_ARMS},
                "matched_curve": {f"{c:.1f}": {a: _ms([r["shift"]["matched_curve"][f"{c:.1f}"][a] for r in rows])
                                                for a in GATE_ARMS} for c in COVERAGES}}
        per = {m: risk[_ARM_OF[m]] for m in METHODS}
        gate["risk_diff_vs_fgtpl"] = _diff_stats(per)  # method - FG-TPL; positive = FG-TPL has lower risk
        blk["gate_risk"] = gate
        blk["seconds_per_episode"] = {
            m: _ms([np.mean([r["discrete_eval"]["seconds_per_episode"][m], r["shift"]["seconds_per_episode"][m]]) for r in rows])
            for m in METHODS
        }
        summary[rk] = blk
    return summary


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
    subset_note: str = "full 25-seed design",
    execute: bool = False,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    decl = {
        "protocol_context": "S9 attribution baselines vs FG-TPL margin drop (pre-declared)",
        "methods": list(METHODS),
        "seeds": list(seeds),
        "declared_subset": subset_note,
        "representations": list(representations),
        "n_refits": n_refits,
        "valid_draws": valid_draws,
        "max_attempts": max_attempts,
        "max_episodes_per_set": max_episodes,
        "ig_steps": ig_steps,
        "coverages": list(COVERAGES),
        "tests": "exact two-sided Wilcoxon signed-rank across seeds on method - FG-TPL; Holm over the two baselines within encoder and metric family",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "declaration.json").write_text(json.dumps(decl, indent=2) + "\n", encoding="utf-8")
    if not execute:
        return decl
    tasks = [{"seed": s, "representations": list(representations), "n_refits": n_refits, "valid_draws": valid_draws,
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
    ap = argparse.ArgumentParser(description="Margin drop vs exact block Shapley vs integrated gradients.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS_25))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--n-refits", type=int, default=30)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--subset-note", default="full 25-seed design")
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args(argv)
    out = run_benchmark(output_dir=a.output_dir.resolve(), seeds=tuple(a.seeds), workers=a.workers, n_refits=a.n_refits,
                        max_episodes=a.max_episodes, subset_note=a.subset_note, execute=a.execute)
    print(json.dumps(out.get("summary", out), indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
