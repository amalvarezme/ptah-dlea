"""Exact algebraic contract tests for FG-TPL r09 Equations (40)-(42)."""

from __future__ import annotations

import numpy as np
import pytest

from FG_TPL import prototypes
from FG_TPL.margin_faithfulness import (
    b7_margin_decision,
    continuous_resistance,
    incumbent_margin,
    margin_drop_contrast,
    null_quantile_threshold,
)


def test_eq40_incumbent_margin_properties():
    medoids = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
    feats = np.array([[0.2, 0.1], [1.0, 0.0], [1.8, 0.0], [2.0, 0.0], [100.0, 0.0]])
    labels, rel = prototypes.assign(feats, medoids)
    m0 = incumbent_margin(feats, medoids, 0)

    # Exact match with prototypes.assign when remaining inside incumbent cluster 0
    assert labels[0] == 0
    np.testing.assert_allclose(m0[0], rel[0], atol=1e-12)
    # Zero exactly on the Voronoi boundary
    np.testing.assert_allclose(m0[1], 0.0, atol=1e-12)
    # Strictly negative everywhere across the boundary, -1 at the rival medoid, bounded in [-1, 1]
    assert m0[2] < 0.0 and m0[3] < 0.0 and m0[4] < 0.0
    np.testing.assert_allclose(m0[3], -1.0, atol=1e-11)
    assert np.all((m0 >= -1.0) & (m0 <= 1.0))
    # Monotone decrease moving from incumbent medoid through boundary to rival medoid
    assert m0[0] > m0[1] > m0[2] > m0[3]
    # Scale invariance under uniform scaling (up to tiny eps)
    np.testing.assert_allclose(
        incumbent_margin(feats[:3] * 7.5, medoids * 7.5, 0), m0[:3], atol=1e-10
    )

    with pytest.raises(ValueError, match="K=2"):
        incumbent_margin(feats, medoids[:1], 0)
    with pytest.raises(ValueError, match="out of range"):
        incumbent_margin(feats, medoids, 3)


def test_eq41_margin_drop_baseline_cancels_and_resistance():
    sel = np.array([-0.15, 0.05, -0.02, 0.10])
    ctrl = np.array([0.40, 0.35, 0.30, 0.45])
    dm1, d_sel1, d_ctrl1 = margin_drop_contrast(0.60, sel, ctrl)
    dm2, _, _ = margin_drop_contrast(0.25, sel, ctrl)

    direct = float(np.mean(ctrl - sel))
    np.testing.assert_allclose(dm1, direct, atol=1e-12)
    np.testing.assert_allclose(dm2, direct, atol=1e-12)
    np.testing.assert_allclose(d_sel1 - d_ctrl1, dm1, atol=1e-12)
    np.testing.assert_allclose(continuous_resistance(0.125), 0.875, atol=1e-12)


def test_eq42_null_quantile_threshold_and_floor():
    null_vals = np.array([0.01, 0.02, 0.05, 0.08, 0.12, 0.20, np.nan])
    t05 = null_quantile_threshold(null_vals, alpha_gate=0.05, min_floor=1e-4)
    t10 = null_quantile_threshold(null_vals, alpha_gate=0.10, min_floor=1e-4)
    assert t05 >= t10 > 0.12
    np.testing.assert_allclose(
        t05, float(np.quantile(null_vals[:-1], 0.95)), atol=1e-12
    )
    # Positive floor dominates when null quantiles are negative/near-zero
    assert null_quantile_threshold(np.array([-0.1, -0.02]), alpha_gate=0.05, min_floor=0.05) == 0.05

    with pytest.raises(ValueError, match="alpha_gate"):
        null_quantile_threshold(null_vals, alpha_gate=1.0)
    with pytest.raises(ValueError, match="no finite"):
        null_quantile_threshold(np.array([np.nan]), alpha_gate=0.05)


def test_eq42_b7_margin_decision_refuses_missing_and_checks_all_gates():
    ok = b7_margin_decision(
        margin=0.4, stability=0.9, delta_m=0.15, resistance_m=0.96,
        tau_margin=0.2, tau_stability=0.8, tau_delta_m=0.10, tau_resistance_m=0.92,
    )
    assert ok.accepted and ok.reasons == ()
    np.testing.assert_allclose(ok.score, min(2.0, 1.125, 1.5, 0.96 / 0.92), atol=1e-12)

    low_res = b7_margin_decision(
        margin=0.4, stability=0.9, delta_m=0.15, resistance_m=0.80,
        tau_margin=0.2, tau_stability=0.8, tau_delta_m=0.10, tau_resistance_m=0.92,
    )
    assert not low_res.accepted and low_res.reasons == ("EDIT_SENSITIVE",)
    assert low_res.score is not None and low_res.score < 1.0

    # Without B5_M the same episode passes
    no_b5 = b7_margin_decision(
        margin=0.4, stability=0.9, delta_m=0.15, resistance_m=0.80,
        tau_margin=0.2, tau_stability=0.8, tau_delta_m=0.10, tau_resistance_m=0.92,
        require_resistance=False,
    )
    assert no_b5.accepted and no_b5.reasons == ()

    # Missing delta_m forces refusal with explicit code and None score
    miss = b7_margin_decision(
        margin=0.4, stability=0.9, delta_m=None, resistance_m=0.96,
        tau_margin=0.2, tau_stability=0.8, tau_delta_m=0.10, tau_resistance_m=0.92,
    )
    assert not miss.accepted and miss.score is None
    assert "EXPLANATION_UNAVAILABLE" in miss.reasons
