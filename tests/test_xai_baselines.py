"""Tests for the attribution baselines (block Shapley, integrated gradients) and the comparison benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from FG_TPL import attribution_baselines as ab
from FG_TPL.margin_faithfulness import incumbent_margin

PROTOS = np.array(
    [
        [1, 1, 0, 0, -1, -1, 0, 0],
        [0, 0, 1, 1, 0, 0, -1, -1],
        [-1, 0, 0, 1, 1, 0, 0, -1],
    ],
    dtype=np.float64,
)
PROTOS = PROTOS - PROTOS.mean(axis=1, keepdims=True)
PROTOS = PROTOS / np.linalg.norm(PROTOS, axis=1, keepdims=True)


def _toy_margin_fn(incumbent: int):
    def fn(raw_batch: np.ndarray) -> np.ndarray:
        return ab.margins_of_raw(raw_batch, encoder_model=None, kind="identity", med_vectors=PROTOS, incumbent=incumbent)

    return fn


def test_exact_shapley_efficiency_additivity_and_symmetry():
    rng = np.random.default_rng(7)
    n = 5
    v = rng.normal(size=2**n)
    v[0] = 0.0
    phi = ab.exact_shapley(v)
    assert phi.shape == (n,)
    assert np.isclose(phi.sum(), v[-1] - v[0], atol=1e-12)
    # additive game recovers the weights exactly
    w = np.array([0.5, -1.0, 2.0, 0.0, 3.0])
    add = np.array([sum(w[j] for j in range(n) if m >> j & 1) for m in range(2**n)])
    assert np.allclose(ab.exact_shapley(add), w, atol=1e-12)
    # fully symmetric game: value depends on coalition size only
    sym = np.array([float(bin(m).count("1")) ** 2 for m in range(2**n)])
    ps = ab.exact_shapley(sym)
    assert np.allclose(ps, ps[0], atol=1e-12)
    assert np.isclose(ps.sum(), n**2, atol=1e-12)


def test_block_shapley_on_toy_prototypes_is_efficient_and_matches_single_block_drop():
    rng = np.random.default_rng(11)
    x = np.array([0.0, 0.2, 1.0, 1.1, 0.1, -0.1, 0.0, 0.1]) * 3 + 5.0
    starts = (1, 2, 3, 4, 5)  # overlapping two-quarter blocks
    draws = 6
    repl = np.stack([rng.normal(5.0, 1.5, size=(draws, 2)) for _ in starts])
    labels = np.argmin(np.linalg.norm(ab.shapes_of_raw(x[None]) [:, None, :] - PROTOS[None], axis=2), axis=1)
    fn = _toy_margin_fn(int(labels[0]))
    phi, v = ab.block_shapley(x, starts, repl, fn)
    assert v.shape == (32,)
    assert v[0] == 0.0
    assert np.isclose(phi.sum(), v[-1], atol=1e-12)
    m0 = fn(x[None])[0]
    for j, s in enumerate(starts):
        edited = np.tile(x, (draws, 1))
        edited[:, s : s + 2] = repl[j]
        assert np.isclose(v[1 << j], m0 - fn(edited).mean(), atol=1e-12)


def test_coalition_overlap_rule_later_block_wins():
    x = np.arange(8, dtype=float)
    repl = np.stack([np.full((1, 2), 100.0), np.full((1, 2), 200.0)])
    win = ab.coalition_windows(x, (1, 2), repl)
    both = win[3, 0]
    assert both[1] == 100.0 and both[2] == 200.0 and both[3] == 200.0 and both[0] == 0.0


def test_integrated_gradients_completeness_identity():
    rng = np.random.default_rng(3)
    shape = ab.shapes_of_raw(rng.normal(size=(1, 8)))[0]
    base = np.zeros(8) + 0.01 * rng.normal(size=8)
    base = base - base.mean()
    attr, delta = ab.integrated_gradients_margin(
        shape, base, encoder_model=None, kind="identity", med_vectors=PROTOS, incumbent=0, steps=512
    )
    assert attr.shape == (8,)
    assert abs(attr.sum() - delta) < 5e-3


def test_torch_margin_matches_numpy_margin():
    rng = np.random.default_rng(5)
    feats = rng.normal(size=(6, 8))
    got = ab.margin_torch_numpy(feats, PROTOS, 1)
    assert np.allclose(got, incumbent_margin(feats, PROTOS, 1), atol=1e-5)


def test_localization_hit_and_chance_on_known_case():
    event = np.array([0, 0, 1, 1, 1, 0, 0, 0], dtype=bool)
    starts = (1, 2, 3, 4, 5)
    assert ab.localization_hit(1, event) is True  # quarters 1-2 touch quarter 2
    assert ab.localization_hit(5, event) is False  # quarters 5-6 are outside
    assert ab.localization_hit(4, event) is True  # quarters 4-5 touch quarter 4
    assert np.isclose(ab.chance_hit_rate(starts, event), 4 / 5)  # only start 5 misses
    assert ab.block_sums(np.arange(8, dtype=float), (1, 5)).tolist() == [3.0, 11.0]


def test_benchmark_entry_point_runs_on_tiny_config(tmp_path: Path):
    from FG_TPL_Benchmark import xai_baselines

    out = xai_baselines.run_benchmark(
        output_dir=tmp_path,
        seeds=(1701,),
        representations=("identity",),
        n_refits=2,
        valid_draws=8,
        max_attempts=96,
        max_episodes=4,
        ig_steps=16,
        workers=1,
        execute=True,
    )
    summ = json.loads((tmp_path / "summary.json").read_text())
    assert (tmp_path / "declaration.json").exists()
    assert summ["seeds"] == [1701]
    ident = summ["summary"]["identity"]
    for k in ("localization", "delta_xai", "gate_risk", "seconds_per_episode"):
        assert k in ident
    assert set(ident["seconds_per_episode"]) == {"margin_drop", "shapley", "integrated_gradients"}
    assert out["summary"]["identity"]["n_seeds"] == 1
