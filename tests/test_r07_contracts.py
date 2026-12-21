"""Exact algebraic contract tests for FG-TPL r07 equations (18, 19, 29-32, 36, 38, 39, B7+B5)."""

import numpy as np
import pytest

from FG_TPL.forecasting import (
    accounting_residual,
    alignment_statistic,
    b7_plus_b5_decision,
    donor_correction,
    fit_coupled_horizon_ridge,
    fit_f0_direct_ridge,
    path_metrics,
    predict_ridge,
    signed_gain_identity,
    source_contributions_and_deletion,
)


def test_eq38_zero_coupling_matches_four_scalar_ridge_fits():
    rng = np.random.default_rng(1701)
    x = rng.normal(size=(60, 10))
    y = rng.normal(size=(60, 4))
    w = rng.uniform(0.5, 2.0, size=60)
    w = w / w.sum()
    alpha = 0.05

    coupled0 = fit_coupled_horizon_ridge(x, y, w, alpha_rid=alpha, gamma_lead=0.0)
    f0 = fit_f0_direct_ridge(x, y, w, alpha_rid=alpha)
    assert coupled0.is_spd
    assert coupled0.coef.shape == (10, 4)
    np.testing.assert_allclose(coupled0.coef, f0.coef, atol=1e-12)
    np.testing.assert_allclose(coupled0.intercept, f0.intercept, atol=1e-12)

    # Check exact scalar closed-form per lead
    xc = x - w @ x
    yc = y - w @ y
    for h in range(4):
        b_h = np.linalg.solve((xc.T * w) @ xc + alpha * np.eye(10), (xc.T * w) @ yc[:, h])
        np.testing.assert_allclose(coupled0.coef[:, h], b_h, atol=1e-11)


def test_eq38_positive_coupling_smooths_adjacent_slope_vectors():
    rng = np.random.default_rng(2711)
    x = rng.normal(size=(80, 10))
    y = rng.normal(size=(80, 4))
    fit_0 = fit_coupled_horizon_ridge(x, y, alpha_rid=0.01, gamma_lead=0.0)
    fit_hi = fit_coupled_horizon_ridge(x, y, alpha_rid=0.01, gamma_lead=10.0)
    assert fit_hi.is_spd and fit_hi.min_eigval > 0
    diff_0 = np.linalg.norm(np.diff(fit_0.coef, axis=1))
    diff_hi = np.linalg.norm(np.diff(fit_hi.coef, axis=1))
    assert diff_hi < diff_0
    assert predict_ridge(fit_hi, x).shape == (80, 4)


def test_eq18_eq19_and_eq39_source_contributions_sum_and_floor():
    base = np.array([[5.0, 5.2, 5.4, 5.6], [6.0, 6.0, 6.0, 6.0]])
    y_true = np.array([[5.5, 5.7, 5.9, 6.1], [6.0, 6.0, 6.0, 6.0]])
    lam = np.array([1.0, 0.5, 0.5, 0.25])
    donor_err = [np.array([[0.4, 0.4, 0.4, 0.4], [0.6, 0.6, 0.6, 0.6]]), np.empty((0, 4))]
    donor_w = [np.array([0.4, 0.6]), np.empty(0)]
    donor_src = [["DEU", "COL"], []]

    corr0 = donor_correction(base[0], donor_err[0], donor_w[0], lam, accepted=True)
    ref0 = donor_correction(base[0], donor_err[0], donor_w[0], lam, accepted=False)
    np.testing.assert_allclose(ref0, base[0])

    out = source_contributions_and_deletion(
        y_true, base, donor_err, donor_w, donor_src, ["PER", "PER"], [True, False], lam, min_exposure=2
    )
    np.testing.assert_allclose(out["corrected"][0], corr0, atol=1e-12)
    summed = out["contributions"][0]["DEU"] + out["contributions"][0]["COL"]
    np.testing.assert_allclose(summed, corr0 - base[0], atol=1e-12)
    # Exposure is 1 < min_exposure=2 -> marked sparse_unresolved
    assert out["edges"]["DEU->PER"]["status"] == "sparse_unresolved"
    assert out["edges"]["DEU->PER"]["value"] is None

    out1 = source_contributions_and_deletion(
        y_true, base, donor_err, donor_w, donor_src, ["PER", "PER"], [True, False], lam, min_exposure=1
    )
    assert out1["edges"]["DEU->PER"]["status"] == "estimated"
    assert all(v > 0 for v in out1["edges"]["DEU->PER"]["value"])

    pm = path_metrics(y_true, out["corrected"])
    assert pm["l_path"] >= 0 and pm["l_delta"] >= 0


def test_eq29_eq30_permutation_moments_and_eq31_eq32_signed_identity():
    d = np.array([0.5, -1.0, 0.25, 0.75])
    g = np.array([0.4, -0.2, 0.8, 0.1])
    res = alignment_statistic(d, g)
    assert res is not None
    assert abs(res["perm_mean"]) < 1e-12
    np.testing.assert_allclose(res["perm_var_exact"], res["perm_var_formula"], atol=1e-12)
    assert abs(res["t_i"]) <= 3.0
    assert alignment_statistic(np.zeros(4), g) is None

    y_true = np.array([6.0, 4.0, 5.2, 5.0])
    base = np.array([5.0, 5.0, 5.0, 5.0])
    adj = np.array([0.5, -2.0, 0.1, 0.0])
    sg = signed_gain_identity(y_true, base, adj)
    assert sg["bound_ok"]
    np.testing.assert_allclose(sg["lhs"], sg["rhs"], atol=1e-12)


def test_eq36_accounting_boundary_and_b7_plus_b5():
    u, e, p = 10.0, 54.0, 60.0
    assert abs(accounting_residual(u, e, p)) < 1e-12
    d = 0.75
    np.testing.assert_allclose(accounting_residual(u + d, e, p) - accounting_residual(u, e, p), d, atol=1e-12)
    with pytest.raises(ValueError):
        accounting_residual(u, e, 0.0)

    ok, reasons = b7_plus_b5_decision(
        margin=0.4, stability=0.8, faithfulness=0.2, general_flip=0.1,
        tau_m=0.3, tau_b=0.7, tau_f=0.1, tau_r=0.8,
    )
    assert ok and reasons == ()

    bad, reasons = b7_plus_b5_decision(
        margin=0.4, stability=0.8, faithfulness=0.2, general_flip=0.35,
        tau_m=0.3, tau_b=0.7, tau_f=0.1, tau_r=0.8,
    )
    assert not bad and reasons == ("EDIT_SENSITIVE",)

    miss, reasons = b7_plus_b5_decision(
        margin=0.4, stability=0.8, faithfulness=None, general_flip=None,
        tau_m=0.3, tau_b=0.7, tau_f=0.1, tau_r=0.8,
    )
    assert not miss and "EXPLANATION_UNAVAILABLE" in reasons and "RANDOM_EDIT_UNAVAILABLE" in reasons
