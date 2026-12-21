"""Tests for the 1-quarter-block localization benchmark (S4 of the gate-v2 plan)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from FG_TPL import attribution_baselines as ab
from FG_TPL import interventions
from FG_TPL_Benchmark import e3_concept, e3_margin_drop, xai_baselines, xai_localization_q1 as q1


def test_override_sets_length_one_and_restores():
    mods = (e3_concept, e3_margin_drop, ab, xai_baselines)
    before = [m.BLOCK_LENGTH for m in mods]
    fns = (ab.block_sums, ab.localization_hit, ab.chance_hit_rate)
    with q1.block_length_override(1):
        assert [m.BLOCK_LENGTH for m in mods] == [1] * len(mods)
        event = np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=bool)
        assert ab.localization_hit(3, event) is True and ab.localization_hit(2, event) is False
        assert ab.block_sums(np.arange(8, dtype=float), (1, 5)).tolist() == [1.0, 5.0]
    assert [m.BLOCK_LENGTH for m in mods] == before == [2] * len(mods)
    assert (ab.block_sums, ab.localization_hit, ab.chance_hit_rate) == fns


def test_override_reaches_edit_drawing():
    rng_x = np.random.default_rng(0)
    x = rng_x.normal(size=8)
    shape = (x - x.mean()) / np.linalg.norm(x - x.mean())
    donors = [interventions.HistoricalWindow(tuple(rng_x.normal(size=8)), 0, 0) for _ in range(5)]
    scales = interventions.EditScales(boundary=10.0, raw=10.0, shape=10.0, caliper=10.0, min_intensity=1e-8)
    budget = interventions.EditBudget(valid=4, attempts=8)

    def edited_counts():
        rows = e3_margin_drop._draw_phase_edits(x, shape, (1, 2, 3), donors, scales, budget, np.random.default_rng(1))
        return {len(np.flatnonzero(~np.isclose(r[0], x))) for col in rows.values() for r in col if r is not None}

    with q1.block_length_override(1):
        assert edited_counts() == {1}  # one edited quarter per draw, and the edit is not an identity
        assert e3_margin_drop._caliper_pairs({1: [], 2: []}, 1, 1, budget=budget, caliper=1.0) == []
    assert edited_counts() == {2}
    assert e3_margin_drop._draw_phase_edits is not q1._draw_phase_edits_window_anchored


def test_chance_hit_rate_length_one_on_known_masks():
    event = np.array([0, 0, 1, 1, 1, 0, 0, 0], dtype=bool)
    starts = (1, 2, 3, 4, 5, 6)
    assert np.isclose(ab.chance_hit_rate(starts, event, 1), 3 / 6)
    assert ab.localization_hit(3, event, 1) is True and ab.localization_hit(5, event, 1) is False
    assert np.isclose(ab.chance_hit_rate((1, 6), event, 1), 0.0)
    assert np.isclose(ab.chance_hit_rate((3,), event, 1), 1.0)


def test_single_quarter_shapley_over_six_blocks_is_efficient():
    rng = np.random.default_rng(3)
    x = rng.normal(size=8)
    starts = (1, 2, 3, 4, 5, 6)
    repl = rng.normal(size=(6, 16, 1))
    w = rng.normal(size=8)

    def margin_fn(raw):  # nonlinear toy margin
        return np.tanh(raw @ w)

    phi, v = ab.block_shapley(x, starts, repl, margin_fn)
    assert v.shape == (64,) and phi.shape == (6,)
    assert np.isclose(phi.sum(), v[-1] - v[0])


def test_episode_row_hit_minus_chance():
    res = {"available": True, "event_in_window": True, "chance": 0.5, "hit": {"margin_drop": True, "shapley": False,
           "integrated_gradients": None}, "hit_placebo": False, "nominee": {}}
    row = q1._episode_row(res)
    assert row["hit_minus_chance"] == {"margin_drop": 0.5, "shapley": -0.5, "integrated_gradients": None, "placebo": -0.5}
    assert q1._episode_row({"available": False}) == {"available": False, "event_in_window": False}


def test_declaration_only_run_writes_only_declaration(tmp_path: Path):
    decl = q1.run_benchmark(output_dir=tmp_path, execute=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["declaration.json"]
    assert decl["block_length"] == 1 and decl["candidate_starts"] == [1, 2, 3, 4, 5, 6] and decl["n_coalitions"] == 64
    assert json.loads((tmp_path / "declaration.json").read_text())["seeds"][0] == 1701


def test_benchmark_entry_point_runs_on_tiny_config(tmp_path: Path):
    out = q1.run_benchmark(
        output_dir=tmp_path, seeds=(1701,), representations=("identity",), valid_draws=8, max_attempts=96,
        max_episodes=4, ig_steps=16, workers=1, execute=True,
    )
    summ = json.loads((tmp_path / "summary.json").read_text())
    assert (tmp_path / "declaration.json").exists() and summ["seeds"] == [1701]
    ident = summ["summary"]["identity"]
    for ev in ("calibration", "shift"):
        assert set(ident[ev]["mean_hit_minus_chance"]) == {*q1.METHODS, "placebo"}
        assert "margin_drop_minus" in ident[ev] and "above_chance" in ident[ev]
    assert out["summary"]["identity"]["n_seeds"] == 1
    assert e3_margin_drop.BLOCK_LENGTH == 2 and ab.BLOCK_LENGTH == 2  # in-process run restored the globals
