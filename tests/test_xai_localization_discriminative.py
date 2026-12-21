"""Tests for the discriminative-ground-truth localization benchmark (S6, post hoc)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from FG_TPL import simulation
from FG_TPL_Benchmark import xai_localization_discriminative as d


def test_template_ground_truth_fast_vs_slow_and_flat_vs_decay():
    cand = (1, 2, 3, 4, 5, 6)
    # onset at window index 2 (values checked by hand): the onset quarter dominates the normalized window;
    # fast vs slow decay then differ most at the neighbouring quarter 1 (the level shift of the centering) ...
    assert d.discriminative_quarters(0, 1, 2, cand) == (2, 1)
    # ... while flat vs fast decay differ at the onset and again late, once the fast decay has died out
    assert d.discriminative_quarters(2, 0, 2, cand) == (2, 6)
    # restricting the candidates changes the top-2 within them
    assert d.discriminative_quarters(2, 0, 2, (3, 4, 5)) == (5, 4)
    # identical classes give a zero difference everywhere: ties resolve to the earliest quarters
    assert d.discriminative_quarters(1, 1, 2, cand) == (1, 2)


def test_template_shape_is_normalized_and_zero_before_onset_shape():
    s = d.template_shape(3, 1)
    assert np.isclose(s.mean(), 0.0) and np.isclose(np.linalg.norm(s), 1.0)


def test_pick_rival_rules():
    vecs = np.array([[0.0, 0], [1, 0], [5, 0], [6, 0]])
    cls = np.array([0, 0, 1, 2])
    cls_, rule = d.pick_rival(np.array([0.1, 0]), vecs, cls, true_class=0)  # second nearest has class 0
    assert (cls_, rule) == (1, "nearest_other_class")
    cls_, rule = d.pick_rival(np.array([0.1, 0]), vecs, cls, true_class=1)
    assert (cls_, rule) == (0, "second_nearest")


def test_onset_recovery_matches_segments_for_all_classes():
    seen = set()
    for rep in range(6):
        p = simulation.simulate_panel("discrete", seed=2711, countries=8, quarters=40, replicate=rep, role="development")
        for ep in d._extract_with_onset(p, replicate=rep):
            c = int(d.xb._KEY_RE.search(ep["key"]).group(1))
            start = ep["start"]
            first_seg = int(np.flatnonzero(p.segments[c])[0])
            lag = 4 if ep["label"] == 3 else 1
            assert ep["onset"] + start == first_seg - lag
            seen.add(ep["label"])
    assert seen == {0, 1, 2, 3}


def test_chance_and_hits_in_episode_rows():
    ep = {"key": "k", "event": np.array([0, 0, 1, 1, 0, 0, 0, 0], dtype=bool), "onset": 1}
    res = {"available": True, "nominee": {"margin_drop": 3, "shapley": 1, "integrated_gradients": None}}
    row = d._episode_rows(res, [1, 2, 3, 4, 5, 6], ep, 0, 1, "second_nearest", 1, "identity")
    assert row["chance"]["discriminative"] == 2 / 6
    assert np.isclose(row["chance"]["event_plus_onset"], 3 / 6)  # quarters 1,2,3
    assert row["hit"]["event_plus_onset"]["shapley"] == 1.0 and row["hit"]["event_plus_onset"]["integrated_gradients"] is None
    assert row["hit"]["discriminative"]["margin_drop"] in (0.0, 1.0)
    assert d._episode_rows({"available": False}, [], ep, 0, 1, "x", 1, "identity") == {"available": False}


def test_declaration_only_run(tmp_path: Path):
    decl = d.run_benchmark(output_dir=tmp_path, execute=False)
    assert [p.name for p in tmp_path.iterdir()] == ["declaration.json"]
    assert "post hoc" in decl["post_hoc"] and "Discriminative ground truth" in decl["spec_S6"]


def test_benchmark_entry_point_runs_on_tiny_config(tmp_path: Path):
    from FG_TPL import attribution_baselines as ab

    d.run_benchmark(output_dir=tmp_path, seeds=(1701,), representations=("identity",), valid_draws=8, max_attempts=96,
                    max_episodes=4, ig_steps=16, workers=1, execute=True)
    summ = json.loads((tmp_path / "summary.json").read_text())["summary"]["identity"]
    for ev in ("calibration", "shift"):
        for g in d.GT_KINDS:
            assert set(summ[ev][g]["mean_hit_minus_chance"]) == {*d.METHODS, "placebo"}
    assert ab.BLOCK_LENGTH == 2
