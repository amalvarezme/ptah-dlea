"""Tests for the post hoc sensitivity of the S6 discriminative localization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from FG_TPL_Benchmark import xai_localization_discriminative as disc
from FG_TPL_Benchmark import xai_localization_sensitivity as s


def test_topk_ground_truth_on_hand_built_episode():
    cand = (1, 2, 3, 4, 5, 6)
    # flat (class 2) vs fast decay (class 0), onset at 2: ordering of quarters by difference is (2, 6, ...) per S6 test
    order = disc.discriminative_quarters(2, 0, 2, cand, k=6)
    assert order[:2] == (2, 6)
    r1 = s.topk_chance_hits(2, 0, 2, cand, 2)
    assert r1["top1"] == {"chance": 1 / 6, "hit": 1.0}
    r = s.topk_chance_hits(2, 0, 2, cand, order[2])
    assert (r["top1"]["hit"], r["top2"]["hit"], r["top3"]["hit"]) == (0.0, 0.0, 1.0)
    assert r["top3"]["chance"] == 3 / 6 and r["top2"]["chance"] == 2 / 6
    # a nominee absent from the top-3 misses every k; a missing nominee is None
    miss = s.topk_chance_hits(2, 0, 2, cand, order[5])
    assert (miss["top1"]["hit"], miss["top3"]["hit"]) == (0.0, 0.0)
    assert s.topk_chance_hits(2, 0, 2, cand, None)["top3"]["hit"] is None
    # fewer candidates than k: chance is min(k, n)/n = 1
    assert s.topk_chance_hits(2, 0, 2, (2, 3), 3)["top3"] == {"chance": 1.0, "hit": 1.0}


def test_onset_indicators():
    cand = (1, 2, 3, 4)
    assert s.onset_indicators(3, cand, 3) == {"chance_onset": 0.25, "chance_pre": 0.25, "on_onset": 1.0, "on_pre": 0.0}
    assert s.onset_indicators(3, cand, 2)["on_pre"] == 1.0
    out = s.onset_indicators(0, cand, None)  # onset outside the candidates
    assert out["chance_onset"] == 0.0 and out["on_onset"] is None
    assert s.onset_indicators(1, cand, 1)["chance_pre"] == 0.0  # quarter 0 is not a candidate


def test_second_nearest_subset_and_onset_share_in_summary():
    ep = {"key": "k", "onset": 2}
    res_a = {"available": True, "nominee": {"margin_drop": 2, "shapley": 6, "integrated_gradients": None}}
    cand = [1, 2, 3, 4, 5, 6]
    rows = [s._episode_rows(res_a, cand, ep, 2, 0, "second_nearest", 1, "identity"),
            s._episode_rows(res_a, cand, ep, 2, 0, "nearest_other_class", 1, "identity"),
            {"available": False}]
    summ = s._summarize_set(rows)
    assert summ["n_scored"] == 2 and summ["top2"]["n"] == 2 and summ["top2_second_nearest"]["n"] == 1
    assert summ["rival_rule_counts"]["nearest_other_class"] == 1
    assert summ["top1"]["hit_rate"]["margin_drop"] == 1.0 and summ["top1"]["hit_rate"]["integrated_gradients"] is None
    assert np.isclose(summ["top2"]["hit_minus_chance"]["shapley"], 1.0 - 2 / 6)
    assert summ["onset_share"]["share_onset"]["margin_drop"] == 1.0 and summ["onset_share"]["share_onset"]["shapley"] == 0.0
    assert np.isclose(summ["onset_share"]["chance_onset"], 1 / 6)


def test_declaration_only_run(tmp_path: Path):
    decl = s.run_benchmark(output_dir=tmp_path, execute=False)
    assert [p.name for p in tmp_path.iterdir()] == ["declaration.json"]
    assert "post hoc sensitivity of S6" in decl["post_hoc"]
    assert json.loads((tmp_path / "declaration.json").read_text())["spec_S8"].startswith("S6 sensitivity (post hoc)")


def test_benchmark_entry_point_runs_on_tiny_config(tmp_path: Path):
    s.run_benchmark(output_dir=tmp_path, seeds=(1701,), representations=("identity",), valid_draws=8, max_attempts=96,
                    max_episodes=4, ig_steps=16, workers=1, execute=True)
    summ = json.loads((tmp_path / "summary.json").read_text())["summary"]["identity"]
    for ev in ("calibration", "shift"):
        for g in s.GT_KINDS:
            assert set(summ[ev][g]["mean_hit_minus_chance"]) == {*s.METHODS, "placebo"}
        assert set(summ[ev]["onset_share"]["share_on_onset"]) == {*s.METHODS, "placebo"}
    assert disc._episode_rows.__module__ == disc.__name__  # swap is undone after the run
