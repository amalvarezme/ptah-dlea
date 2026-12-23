"""Pre-declared discriminative localization on a second, semi-synthetic generator (1-quarter blocks).

The discriminative ground truth of `xai_localization_discriminative` was defined after a declared test had failed and used one
generator.  This module repeats the test with the ground truth, hypotheses and seeds declared in advance, on episodes that share
neither the templates nor the noise of `FG_TPL.simulation`:

- Background: real ILOSTAT windows of eight quarters after the two-year difference, drawn with replacement.  Training
  backgrounds end by 2016Q4 and test backgrounds end in 2023Q1-2025Q4, so the noise carries real autocorrelation, shocks and
  measurement error, and the test period differs from the training period.
- Signal: one of four new templates (pulse, ramp, rebound, hump) added at a random onset (window quarter 2 or 3), with an
  amplitude of one to three times the norm of the centered background.

Primary ground truth: the two candidate quarters where the shape-transformed template of the true class differs most from that of
the rival prototype's class (same rule as before).  Secondary, free of the rival rule: the two quarters with the largest mean
difference from the templates of all other classes.  The seed is the replication unit; seeds share one pool of real windows.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from FG_TPL import interventions, prototypes
from FG_TPL_Benchmark import xai_baselines as xb
from FG_TPL_Benchmark import xai_localization_q1 as q1
from FG_TPL_Benchmark.e3_campaign import _fit_transformer_es, _set_single_thread
from FG_TPL_Benchmark.e3_concept import WINDOW, _donor_pool, _encode_batch, _make_edit_scales
from FG_TPL_Benchmark.e3_shift_25_b9_b10 import _holm, _ms
from FG_TPL_Benchmark.real_ilostat_poc import EXPECTED_SHA256, Q_REPLAY_END, Q_REPLAY_START, _extract_w8_episodes
from FG_TPL_Benchmark.real_ilostat_prepand_b9_b10 import Q_TR_END_PP
from FG_TPL_Benchmark.xai_localization_discriminative import pick_rival

SEEDS = tuple(range(2701, 2726))
N_CLASSES = 4
CLASS_NAMES = ("pulse", "ramp", "rebound", "hump")
ONSETS = (2, 3)
AMPLITUDE = (1.0, 3.0)
N_TRAIN, N_TEST = 160, 160
GT_KINDS = ("discriminative", "rival_free")
PANEL = Path("../../.papersmith/cache/oe1-r05/ilostat/panel.csv")


def template(label: int, onset: int, width: int = WINDOW) -> np.ndarray:
    """Noiseless signal of one class, zero before the onset."""
    age = np.arange(width) - onset
    s = np.maximum(age, 0)
    tpl = (
        np.where(s <= 1, 1.0, 0.0),
        np.minimum(s + 1, 4) / 4.0,
        np.where(s <= 1, 1.0, -0.6 * np.exp(-0.4 * np.maximum(s - 2, 0))),
        np.where(s <= 3, np.sin(np.pi * (s + 1) / 5.0), 0.0),
    )[int(label)]
    return np.where(age >= 0, tpl, 0.0)


def unit_shape(x: np.ndarray) -> np.ndarray:
    c = np.asarray(x, float) - np.mean(x)
    return c / max(float(np.linalg.norm(c)), 1e-12)


def _top2(diff: np.ndarray, cand) -> tuple[int, ...]:
    return tuple(sorted(sorted(int(c) for c in cand), key=lambda q: (-round(float(diff[q]), 12), q))[:2])


def truth(true_class: int, rival_class: int, onset: int, cand) -> dict[str, tuple[int, ...]]:
    t = [unit_shape(template(k, onset)) for k in range(N_CLASSES)]
    others = np.mean([np.abs(t[true_class] - t[k]) for k in range(N_CLASSES) if k != true_class], axis=0)
    return {"discriminative": _top2(np.abs(t[true_class] - t[rival_class]), cand), "rival_free": _top2(others, cand)}


def make_episodes(backgrounds: list[dict[str, Any]], n: int, rng: np.random.Generator, tag: str) -> list[dict[str, Any]]:
    out = []
    for i in range(n):
        b = backgrounds[int(rng.integers(len(backgrounds)))]
        label, onset = int(rng.integers(N_CLASSES)), int(rng.choice(ONSETS))
        t = template(label, onset)
        amp = float(rng.uniform(*AMPLITUDE)) * float(np.linalg.norm(b["raw"] - b["raw"].mean())) / float(np.linalg.norm(t - t.mean()))
        raw = b["raw"] + amp * t
        out.append({"country": b["country"], "start": b["start"], "end": b["end"], "replicate": 0, "raw": raw, "shape": unit_shape(raw),
                    "label": label, "onset": onset, "event": np.arange(WINDOW) >= onset, "key": f"{tag}:{i}:{b['key']}"})
    return out


def _run_seed(task: dict[str, Any]) -> dict[str, Any]:
    with q1.block_length_override(q1.BLOCK_LEN):
        return _run(task)


def _run(task: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread()
    seed = int(task["seed"])
    df = pd.read_csv(task["panel"])
    bg_tr = [e for e in _extract_w8_episodes(df, stride=2) if e["end"] <= Q_TR_END_PP]
    bg_te = [e for e in _extract_w8_episodes(df, stride=1) if Q_REPLAY_START <= e["end"] <= Q_REPLAY_END]
    rng_tr, rng_te = (np.random.default_rng(s) for s in np.random.SeedSequence((seed, 5501)).spawn(2))
    tr = make_episodes(bg_tr, N_TRAIN, rng_tr, "tr")
    te = make_episodes(bg_te, int(task["n_test"]), rng_te, "te")
    tr_s, te_s = (np.stack([e["shape"] for e in s]) for s in (tr, te))
    tr_c = np.array([e["country"] for e in tr])
    donors, scales = _donor_pool(tr), _make_edit_scales(tr, caliper=0.50)
    budget = interventions.EditBudget(valid=64, attempts=512)
    recorded: dict[str, Any] = {}
    orig = xb._candidate_controls

    def recording(*a, **k):
        recorded["cand"] = orig(*a, **k)
        return recorded["cand"]

    out: dict[str, Any] = {"seed": seed}
    xb._candidate_controls = recording
    try:
        for rk in ("identity", "transformer"):
            enc = None if rk == "identity" else _fit_transformer_es(tr_s, seed=seed, max_epochs=80, patience=8)[0]
            tr_f, te_f = _encode_batch(enc, tr_s, kind=rk), _encode_batch(enc, te_s, kind=rk)
            med = prototypes.fit_observed(tr_f, tr_c, N_CLASSES, seed=seed, starts=10)
            med_cls = np.array([tr[int(i)]["label"] for i in med.indices])
            labs, mars = prototypes.assign(te_f, med)
            acc = float(np.mean(med_cls[np.asarray(labs)] == np.array([e["label"] for e in te])))
            if task.get("accuracy_only"):
                out[rk] = {"assignment_accuracy": acc, "n_classes_in_medoids": int(len(set(med_cls.tolist())))}
                continue
            rows = []
            for i, ep in enumerate(te):
                recorded.clear()
                res = xb.assay_episode(ep, encoder_model=enc, kind=rk, med_vectors=med.vectors, incumbent=int(labs[i]),
                                       orig_margin=float(mars[i]), donors=donors, scales=scales, budget=budget,
                                       edit_seed=6721 + seed, ig_baseline=tr_s.mean(axis=0), ig_steps=64)
                cand = sorted(int(c) for c in recorded.get("cand", {}))
                if not res["available"] or not cand:
                    continue
                rival, rule = pick_rival(te_f[i], med.vectors, med_cls, ep["label"])
                plc = int(interventions.phase_rng(6721 + seed, f"{rk}:{ep['key']}", "placebo").choice(cand))
                gt = truth(ep["label"], rival, ep["onset"], cand)
                rows.append({"rule": rule, **{g: {m: None if q is None else float(int(q) in gt[g]) - len(gt[g]) / len(cand)
                                                 for m, q in {**res["nominee"], "placebo": plc}.items()} for g in GT_KINDS},
                             "chance": {g: len(gt[g]) / len(cand) for g in GT_KINDS}})
            out[rk] = {"assignment_accuracy": acc, "n_episodes": len(te), "n_scored": len(rows),
                       "chance": {g: float(np.mean([r["chance"][g] for r in rows])) for g in GT_KINDS},
                       "hit_minus_chance": {g: {m: float(np.mean([r[g][m] for r in rows if r[g][m] is not None]))
                                                for m in q1.ALL_METHODS} for g in GT_KINDS}}
    finally:
        xb._candidate_controls = orig
    return out


def aggregate(shards: list[dict[str, Any]]) -> dict[str, Any]:
    reps = [k for k in ("identity", "transformer") if k in shards[0]]
    out: dict[str, Any] = {}
    for rk in reps:
        out[rk] = {"assignment_accuracy": _ms([s[rk]["assignment_accuracy"] for s in shards]), "n_scored": int(sum(s[rk]["n_scored"] for s in shards))}
        for g in GT_KINDS:
            hmc = {m: [s[rk]["hit_minus_chance"][g][m] for s in shards] for m in q1.ALL_METHODS}
            out[rk][g] = {"chance": _ms([s[rk]["chance"][g] for s in shards]), "above_chance": q1._above_chance(hmc),
                          "margin_drop_minus": q1._contrast(hmc)}
    for g in GT_KINDS:
        keys = [(rk, m) for rk in reps for m in q1.METHODS]
        for (rk, m), p in zip(keys, _holm([float(out[rk][g]["above_chance"][m].get("p_wilcoxon_greater", 1.0)) for rk, m in keys])):
            st = out[rk][g]["above_chance"][m]
            st["p_holm_greater"] = round(p, 6)
            st["above_chance_decision"] = bool((st.get("mean") or 0.0) > 0 and p < 0.05)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, default=PANEL)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--accuracy-only", action="store_true", help="assignment accuracy only; computes no localization")
    a = ap.parse_args(argv)
    panel = a.panel.resolve()
    if hashlib.sha256(panel.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError("SHA mismatch")
    t0 = time.perf_counter()
    tasks = [{"seed": s, "panel": str(panel), "n_test": N_TEST, "accuracy_only": a.accuracy_only} for s in a.seeds]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        shards = list(ex.map(_run_seed, tasks))
    if a.accuracy_only:
        print(json.dumps(shards, indent=1))
        return 0
    out = {"context": __doc__.split("\n\n")[0], "seeds": list(a.seeds), "elapsed_seconds": round(time.perf_counter() - t0, 1),
           "summary": aggregate(shards), "shards": shards}
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "summary.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
