"""Which added condition makes the conjunctive gate lose to margin + stability, on the 25 generator-shift seeds.

Reads the per-episode rows of `learned-gate/rows.json` and reruns nothing.  Four min-ratio scores share the calibration medians:
margin + stability (base), base + margin drop, base + resistance, and both (the conjunctive gate).  Risk is the mismatch risk at
matched coverage of `learned_gate`, averaged over seven coverages within each seed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from FG_TPL_Benchmark import learned_gate as lg
from FG_TPL_Benchmark.e3_shift_25_b9_b10 import _holm, _mf, _ms, _paired_stats
from FG_TPL_Benchmark.xai_baselines import _joint

ARMS = {"base": (), "base+margin_drop": ("md",), "base+resistance": ("resistance",), "conjunctive": ("md", "resistance")}
FLOORS = {"margin": 0.05, "stability": 0.05, "md": 1e-4, "resistance": 1e-4}
CONTRASTS = (("base+margin_drop", "base"), ("base+resistance", "base"))


def arm_scores(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Common shift rows and the min-ratio score of each arm; thresholds are per-seed calibration medians."""
    tau = {}
    for s in {r["seed"] for r in rows}:
        cal = [r for r in rows if r["seed"] == s and r["set"] == "calibration"]
        tau[s] = {k: _mf([r[k] for r in cal], f) for k, f in FLOORS.items()}
    sh, _ = lg.common_rows([r for r in rows if r["set"] == "shift"])
    return sh, {a: np.array([_joint([(r[k], tau[r["seed"]][k]) for k in ("margin", "stability", *extra)])[0] for r in sh], float)
                for a, extra in ARMS.items()}


def evaluate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sh, scores = arm_scores(rows)
    seeds = sorted({r["seed"] for r in sh})
    risk: dict[str, list[float]] = {a: [] for a in ARMS}
    for s in seeds:
        ix = np.array([i for i, r in enumerate(sh) if r["seed"] == s])
        c = lg.seed_risks({a: v[ix] for a, v in scores.items()}, np.array([sh[i]["loss"] for i in ix]))
        for a in ARMS:
            risk[a].append(lg._seed_mean(c, a))
    diff = lambda a, b: [x - y for x, y in zip(risk[a], risk[b])]  # noqa: E731
    return {"n_seeds": len(seeds), "mean_risk": {a: _ms(v) for a, v in risk.items()},
            "contrasts": {f"{a}_minus_{b}": _paired_stats(diff(a, b)) for a, b in CONTRASTS},
            "conjunctive_minus": {b: _paired_stats(diff("conjunctive", b)) for b in ("base", "base+margin_drop", "base+resistance")}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=Path, default=Path("FG-TPL/Benchmarks/learned-gate/rows.json"))
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    data = json.loads(a.rows.read_text())
    out = {e: evaluate(r) for e, r in data.items()}
    keys = [(e, c) for e in out for c in out[e]["contrasts"]]
    for (e, c), p in zip(keys, _holm([out[e]["contrasts"][c]["p_wilcoxon_two_sided"] for e, c in keys])):
        out[e]["contrasts"][c]["p_holm"] = float(p)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "summary.json").write_text(json.dumps({"context": __doc__.split("\n\n")[0], "encoders": out}, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
