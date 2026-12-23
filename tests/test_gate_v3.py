"""Checks for the four pre-declared follow-up experiments."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from FG_TPL_Benchmark import confidence_controls as cc
from FG_TPL_Benchmark import gate_ablation as ga
from FG_TPL_Benchmark import real_ilostat_fitted_null as fn
from FG_TPL_Benchmark import xai_localization_semisynthetic as ss

ROWS = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/learned-gate/rows.json"


# semi-synthetic generator
def test_templates_are_zero_before_onset_and_distinct():
    for o in ss.ONSETS:
        t = [ss.template(k, o) for k in range(ss.N_CLASSES)]
        assert all((x[:o] == 0).all() and x[o] != 0 for x in t)
        assert min(np.linalg.norm(ss.unit_shape(a) - ss.unit_shape(b)) for i, a in enumerate(t) for b in t[:i]) > 0.3


def test_truth_takes_the_two_largest_template_differences_among_candidates():
    d = np.abs(ss.unit_shape(ss.template(0, 2)) - ss.unit_shape(ss.template(1, 2)))
    got = ss.truth(0, 1, 2, [1, 2, 3, 4, 5, 6])["discriminative"]
    assert min(d[list(got)]) >= max(d[q] for q in range(1, 7) if q not in got) - 1e-9
    assert set(ss.truth(0, 1, 2, [4, 5])["rival_free"]) == {4, 5}


def test_episodes_keep_the_real_background_and_scale_the_signal():
    bg = [{"country": "A", "start": 1, "end": 8, "raw": np.array([0.0, 1, 0, -1, 0, 1, 0, -1]), "key": "A:8"}]
    a, b = (ss.make_episodes(bg, 30, np.random.default_rng(3), "x") for _ in range(2))
    assert all(np.array_equal(p["raw"], q["raw"]) for p, q in zip(a, b))
    for e in a:
        t = ss.template(e["label"], e["onset"])
        amp = (e["raw"] - bg[0]["raw"])[e["onset"]] / t[e["onset"]]
        np.testing.assert_allclose(e["raw"], bg[0]["raw"] + amp * t)
        ratio = amp * np.linalg.norm(t - t.mean()) / np.linalg.norm(bg[0]["raw"])
        assert ss.AMPLITUDE[0] <= ratio <= ss.AMPLITUDE[1]


# fitted null
def _panel():
    rng = np.random.default_rng(0)
    shock = rng.normal(size=60)
    parts = []
    for c in ("A", "B", "C"):
        y = 8 + np.cumsum(0.3 * shock + 0.1 * rng.normal(size=60))
        keep = np.array([not (c == "B" and i in (20, 21)) for i in range(60)])
        parts.append(pd.DataFrame({"country": c, "group": "G", "quarter": np.arange(8000, 8060), "brk": 0, "u": y})[keep])
    return pd.concat(parts, ignore_index=True)


def test_null_panel_keeps_calendar_gaps_level_and_shared_shocks():
    df = _panel()
    fit = fn.fit_null(df, "u")
    sim = fn.simulate(df, "u", fit, np.random.default_rng(1))
    assert sim[["country", "quarter", "brk"]].equals(df[["country", "quarter", "brk"]])
    assert not np.allclose(sim["u"], df["u"])
    w = sim.pivot(index="quarter", columns="country", values="u").diff()
    assert w["A"].corr(w["C"]) > 0.7
    np.testing.assert_allclose(sim.groupby("country")["u"].mean(), df.groupby("country")["u"].mean())


def test_stable_shrinks_explosive_roots_only():
    np.testing.assert_array_equal(fn.stable(np.array([0.3, 0, 0, 0.1])), [0.3, 0, 0, 0.1])
    phi = fn.stable(np.array([1.2, 0, 0, 0.0]))
    assert abs(phi[0]) == pytest.approx(0.98)


def test_p_upper_counts_ties_and_the_observed_value():
    assert fn.p_upper(1.0, np.array([0.0, 1.0, 2.0])) == 0.75


# gate ablation
def test_ablation_reproduces_the_stored_scores_of_the_two_known_arms():
    rows = [r for r in json.loads(ROWS.read_text())["identity"] if r["seed"] in (1701, 1702)]
    sh, s = ga.arm_scores(rows)
    np.testing.assert_allclose(s["base"], [r["b4"] for r in sh])
    np.testing.assert_allclose(s["conjunctive"], [r["fgtpl"] for r in sh])
    assert (s["conjunctive"] <= np.minimum(s["base+margin_drop"], s["base+resistance"]) + 1e-12).all()


# confidence controls
def test_flag_effect_removes_economy_and_quarter_effects():
    rng = np.random.default_rng(2)
    c, q = np.repeat(np.arange(10), 8), np.tile(np.arange(8), 10)
    flag = rng.random(80) < 0.5
    err = 0.5 * c + 2.0 * q - 0.3 * flag
    assert cc.flag_effect(err, flag, c, q) == pytest.approx(-0.3)
    assert cc.flag_effect(err, c < 5, c, q) is None  # collinear with the economy effects


def test_lowest_selects_exactly_n_and_volatility_orders_histories():
    assert cc.lowest(np.array([3.0, 1.0, 2.0]), 2).tolist() == [False, True, True]
    assert cc.volatility(np.arange(8) * 1.0) < cc.volatility(np.array([0, 1, 0, 2, 0, 3, 0, 4.0]))
