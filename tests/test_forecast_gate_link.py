"""Checks for the link between the FG-TPL gate and the forecasters, and for the SARIMA correction."""

import numpy as np
import pandas as pd

from FG_TPL_Benchmark import forecast_gate_link as fgl
from FG_TPL_Benchmark import real_ilostat_prepand_b9_b10 as prepand


def test_split_averages_within_economy_first():
    # A: accepted errors 1, 3 (mean 2) and refused 4; B: accepted 10, refused 0 and 2 (mean 1); C only accepted.
    err = np.array([1.0, 3.0, 4.0, 10.0, 0.0, 2.0, 7.0])
    acc = np.array([1, 1, 0, 1, 0, 0, 1], dtype=bool)
    c = np.array(["A", "A", "A", "B", "B", "B", "C"])
    s = fgl.accepted_minus_refused(err, acc, c, n_boot=50, seed=1701)
    assert s["n_accepted"] == 4 and s["n_refused"] == 3
    assert s["n_economies_both"] == 2  # C has no refused episode
    assert s["per_economy"] == {"A": -2.0, "B": 9.0}
    assert s["diff"] == 3.5


def test_bootstrap_interval_is_reproducible_and_uses_economies():
    rng = np.random.default_rng(0)
    c = np.repeat([f"E{i}" for i in range(12)], 6)
    err = rng.normal(size=72)
    acc = np.tile([True, False], 36)
    a = fgl.accepted_minus_refused(err, acc, c, n_boot=300, seed=1701)
    b = fgl.accepted_minus_refused(err, acc, c, n_boot=300, seed=1701)
    d = fgl.accepted_minus_refused(err, acc, c, n_boot=300, seed=7)
    assert a == b and a["ci95"] != d["ci95"]
    assert a["ci95"][0] <= a["diff"] <= a["ci95"][1]


def test_risk_coverage_keeps_the_highest_scores_first():
    score = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.05, 0.6, 0.3, 0.4, 0.5])
    err = np.array([1.0, 1.0, 1.0, 9.0, 9.0, 9.0, 1.0, 9.0, 9.0, 1.0])
    c = np.array(["A"] * 5 + ["B"] * 5)
    rc = fgl.risk_coverage(score, err, c, grid=(0.3, 0.5))
    assert rc[0]["coverage"] == 0.3 and rc[0]["n_kept"] == 3 and rc[0]["path_mae"] == 1.0
    assert rc[1]["n_kept"] == 5
    assert rc[1]["path_mae"] == 1.0


def _toy_correction(accepted):
    base = np.ones((1, 4))
    rep_sh, rep_c = np.array([[1.0, 0.0]]), np.array(["R"])
    dev_sh = np.array([[0.5, 0.0], [0.0, 0.0], [3.0, 0.0], [1.0, 0.0]])
    dev_c = np.array(["X", "Y", "Z", "R"])
    dev_err = np.array([[3.0] * 4, [0.0] * 4, [100.0] * 4, [50.0] * 4])
    return fgl.sarima_correction(base, np.array([accepted]), rep_sh, rep_c, dev_sh, dev_c, dev_err, k=2)


def test_correction_equals_plain_when_nothing_is_accepted():
    np.testing.assert_array_equal(_toy_correction(False), np.ones((1, 4)))


def test_correction_matches_hand_value():
    # nearest other-economy windows: X (distance 0.5) and Y (1.0) -> weights 2/3, 1/3; error 2.0; factor 1/4 -> +0.5
    np.testing.assert_allclose(_toy_correction(True), np.full((1, 4), 1.5))


def test_illustrations_pick_the_largest_margin_drop_per_prototype():
    g = pd.DataFrame({
        "country": ["A", "B", "C", "D"], "end": [1, 2, 3, 4], "prototype": [0, 0, 1, 1],
        "accepted": [True, True, True, False], "margin_drop": [0.2, 0.5, 0.1, 0.9],
    })
    assert fgl.pick_illustrations(g) == [("B", 2), ("C", 3)]


def test_analyse_runs_on_a_tiny_table():
    rng = np.random.default_rng(3)
    n = 24
    countries = np.repeat(["A", "B", "C", "D"], 6)
    rows = pd.DataFrame({"country": countries, "origin_q": np.tile(np.arange(6), 4), "accepted": np.tile([True, False, True], 8),
                         "margin": rng.uniform(size=n), "margin_drop": rng.uniform(size=n)})
    y = rng.normal(size=(n, 4))
    preds = {"m1": y + rng.normal(size=(n, 4)), "m2": y + 0.1 * rng.normal(size=(n, 4))}
    out = fgl.analyse(rows, y, preds, n_boot=50, seed=1701)
    assert set(out["accepted_minus_refused"]) == {"m1", "m2"}
    assert set(out["risk_coverage"]) == {"margin", "margin_drop"}
    assert out["counts"]["accepted"] + out["counts"]["refused"] == n


def test_analyse_adds_the_gate_score_and_holm_only_when_present():
    rng = np.random.default_rng(4)
    n = 24
    rows = pd.DataFrame({"country": np.repeat(["A", "B", "C", "D"], 6), "accepted": np.tile([True, False, True], 8),
                         "margin": rng.uniform(size=n), "margin_drop": rng.uniform(size=n), "gate_score": rng.uniform(size=n)})
    y = rng.normal(size=(n, 4))
    preds = {"m1": y + rng.normal(size=(n, 4)), "m2": y + 0.1 * rng.normal(size=(n, 4))}
    out = fgl.analyse(rows, y, preds, n_boot=50, seed=1701)
    assert set(out["risk_coverage"]) == {"margin", "margin_drop", "gate_score"}
    assert all(s["p_holm"] >= s["p"] for s in out["accepted_minus_refused"].values())


def test_margin_stability_decision_ignores_the_added_conditions():
    # an episode that fails only faithfulness is refused by the conjunctive rule and reported by margin + stability
    accepted, score = prepand.margin_stability_decision(margin=0.4, stability=0.9, tau_m=0.2, tau_b=0.6)
    assert accepted is True and score == 1.5
    assert prepand.margin_stability_decision(margin=0.1, stability=0.9, tau_m=0.2, tau_b=0.6) == (False, 0.5)
    assert prepand.margin_stability_decision(margin=0.4, stability=None, tau_m=0.2, tau_b=0.6) == (False, None)


def test_rules_map_to_the_stored_decisions():
    res = {"key_acc_margin": {"A:1": False}, "key_acc_b4": {"A:1": True}}
    assert fgl.decisions(res, "conjunctive") == {"A:1": False}
    assert fgl.decisions(res, "margin_stability") == {"A:1": True}
