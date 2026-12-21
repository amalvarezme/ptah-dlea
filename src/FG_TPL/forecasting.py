"""Independent forecasting, alignment, country-link and B7+B5 contracts for FG-TPL r07.

Pure NumPy implementations of the closed-form equations in r07 §4, §5.5, §7.2-§7.3,
and §7.6-§7.7. Zero external forecasting dependencies (no PSANH/OE2 inputs).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class CoupledRidgeFit:
    intercept: np.ndarray  # (H,)
    coef: np.ndarray       # (p, H)
    alpha_rid: float
    gamma_lead: float
    min_eigval: float
    is_spd: bool


def _first_difference_matrix(horizon: int) -> np.ndarray:
    """Return D_H of shape (H-1, H) acting along leads."""
    if horizon < 2:
        raise ValueError("horizon must be at least 2 for lead coupling")
    d = np.zeros((horizon - 1, horizon), dtype=np.float64)
    idx = np.arange(horizon - 1)
    d[idx, idx] = -1.0
    d[idx, idx + 1] = 1.0
    return d


def fit_coupled_horizon_ridge(
    x: np.ndarray,
    y: np.ndarray,
    row_weights: np.ndarray | None = None,
    *,
    alpha_rid: float = 0.01,
    gamma_lead: float = 0.0,
) -> CoupledRidgeFit:
    """Solve FG-TPL r07 Eq. (38) via its exact vectorized SPD normal equation.

    Objective (with weighted-centered intercepts):
        ||W^(1/2)(Y - XB)||_F^2 + alpha_rid ||B||_F^2 + gamma_lead ||B D_H^T||_F^2
    Normal equation (column-stacked vec(B) in Fortran order):
        (I_H (x) X^T W X + alpha_rid I_{pH} + gamma_lead (D_H^T D_H (x) I_p)) vec(B) = vec(X^T W Y)
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("x and y must be 2D arrays with matching row count")
    if alpha_rid <= 0 or gamma_lead < 0:
        raise ValueError("require alpha_rid > 0 and gamma_lead >= 0")

    n, p = x.shape
    h = y.shape[1]
    if row_weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(row_weights, dtype=np.float64)
        if w.shape != (n,) or np.any(w < 0) or w.sum() <= 0 or not np.isfinite(w).all():
            raise ValueError("row_weights must be finite, nonnegative, and sum to > 0")
        w = w / w.sum()

    x_bar = w @ x
    y_bar = w @ y
    xc = x - x_bar
    yc = y - y_bar

    xtwx = (xc.T * w) @ xc
    xtwy = (xc.T * w) @ yc

    if h >= 2:
        dh = _first_difference_matrix(h)
        lap = dh.T @ dh
    else:
        lap = np.zeros((1, 1), dtype=np.float64)

    system = (
        np.kron(np.eye(h), xtwx)
        + alpha_rid * np.eye(p * h)
        + gamma_lead * np.kron(lap, np.eye(p))
    )
    # Enforce exact symmetry before eigenvalue check
    system = 0.5 * (system + system.T)
    min_eig = float(np.linalg.eigvalsh(system).min())
    if min_eig <= 0:
        raise ValueError(f"normal matrix is not SPD (min_eig={min_eig})")

    rhs = xtwy.reshape(p * h, order="F")
    b_vec = np.linalg.solve(system, rhs)
    coef = b_vec.reshape((p, h), order="F")
    intercept = y_bar - x_bar @ coef
    return CoupledRidgeFit(
        intercept=intercept,
        coef=coef,
        alpha_rid=float(alpha_rid),
        gamma_lead=float(gamma_lead),
        min_eigval=min_eig,
        is_spd=True,
    )


def predict_ridge(fit: CoupledRidgeFit, x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64) @ fit.coef + fit.intercept[None, :]


def fit_f0_direct_ridge(
    x: np.ndarray,
    y: np.ndarray,
    row_weights: np.ndarray | None = None,
    *,
    alpha_rid: float = 0.01,
) -> CoupledRidgeFit:
    """Uncoupled internal F0 pooled direct ridge (gamma_lead = 0)."""
    return fit_coupled_horizon_ridge(x, y, row_weights, alpha_rid=alpha_rid, gamma_lead=0.0)


def path_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute r07 Eq. (19) path summaries (r = pred - true)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 2 or yp.shape != yt.shape or yt.shape[1] < 2:
        raise ValueError("y_true and y_pred must be matching 2D arrays with H >= 2")
    r = yp - yt
    lead_mae = np.mean(np.abs(r), axis=0)
    return {
        "l_path": float(np.mean(np.abs(r))),
        "l_delta": float(np.mean(np.abs(np.diff(r, axis=1)))),
        "path_rmse": float(np.sqrt(np.mean(r**2))),
        "terminal_mae": float(lead_mae[-1]),
        "lead_1_mae": float(lead_mae[0]),
    }


def donor_correction(
    baseline: np.ndarray,
    donor_errors: np.ndarray,
    donor_weights: np.ndarray,
    shrinkage: np.ndarray,
    accepted: bool,
) -> np.ndarray:
    """Compute r07 Eq. (18) path correction (returns unchanged baseline on refusal)."""
    base = np.asarray(baseline, dtype=np.float64)
    if not accepted or donor_errors.size == 0:
        return base.copy()
    err = np.asarray(donor_errors, dtype=np.float64)
    w = np.asarray(donor_weights, dtype=np.float64)
    lam = np.asarray(shrinkage, dtype=np.float64)
    if w.sum() <= 0 or not np.isclose(w.sum(), 1.0):
        raise ValueError("donor_weights must sum to 1")
    return base + lam * (w @ err)


def source_contributions_and_deletion(
    y_true: np.ndarray,
    baseline: np.ndarray,
    donor_errors: Sequence[np.ndarray],
    donor_weights: Sequence[np.ndarray],
    donor_sources: Sequence[Sequence[str]],
    recipients: Sequence[str],
    accepted: Sequence[bool],
    shrinkage: np.ndarray,
    *,
    min_exposure: int = 1,
) -> dict[str, object]:
    """Compute r07 Eq. (39) signed contributions C^src_{ibh} and frozen-deletion V_{b->a,h}."""
    yt = np.asarray(y_true, dtype=np.float64)
    base = np.asarray(baseline, dtype=np.float64)
    lam = np.asarray(shrinkage, dtype=np.float64)
    n, h = yt.shape
    contrib_per_issue: list[dict[str, np.ndarray]] = []
    corrected = base.copy()
    exposures: dict[tuple[str, str], list[int]] = {}

    for i in range(n):
        c_map: dict[str, np.ndarray] = {}
        if accepted[i] and len(donor_sources[i]) > 0:
            err_i = np.asarray(donor_errors[i], dtype=np.float64)
            w_i = np.asarray(donor_weights[i], dtype=np.float64)
            for j, src in enumerate(donor_sources[i]):
                val = lam * (w_i[j] * err_i[j])
                c_map[src] = c_map.get(src, np.zeros(h, dtype=np.float64)) + val
            total = sum(c_map.values(), np.zeros(h, dtype=np.float64))
            corrected[i] = base[i] + total
            for src in c_map:
                exposures.setdefault((src, recipients[i]), []).append(i)
        contrib_per_issue.append(c_map)

    edges: dict[str, dict[str, object]] = {}
    for (src, rec), idxs in sorted(exposures.items()):
        key = f"{src}->{rec}"
        if len(idxs) < min_exposure:
            edges[key] = {"exposure": len(idxs), "status": "sparse_unresolved", "value": None}
            continue
        diffs = []
        for i in idxs:
            c_src = contrib_per_issue[i][src]
            err_without = np.abs(yt[i] - (corrected[i] - c_src))
            err_with = np.abs(yt[i] - corrected[i])
            diffs.append(err_without - err_with)
        edges[key] = {
            "exposure": len(idxs),
            "status": "estimated",
            "value": np.mean(diffs, axis=0).tolist(),
        }

    return {"corrected": corrected, "contributions": contrib_per_issue, "edges": edges}


def alignment_statistic(adjustment: np.ndarray, excess_agreement: np.ndarray) -> dict[str, float] | None:
    """Compute r07 Eq. (29) T_i and Eq. (30) exact permutation moments over H=4 leads."""
    d = np.asarray(adjustment, dtype=np.float64)
    g = np.asarray(excess_agreement, dtype=np.float64)
    if d.shape != (4,) or g.shape != (4,):
        raise ValueError("Eq. (29)-(30) apply to H=4 leads")
    s_i = float(np.mean(np.abs(d)))
    if s_i <= 0:
        return None
    omega = np.abs(d) / (4.0 * s_i)
    t_i = float(np.sum((omega - 0.25) * g))
    perm_vals = [float(np.sum((omega - 0.25) * g[list(p)])) for p in permutations(range(4))]
    var_formula = float(np.sum((omega - 0.25) ** 2) * np.sum((g - g.mean()) ** 2) / 3.0)
    return {
        "s_i": s_i,
        "t_i": t_i,
        "perm_mean": float(np.mean(perm_vals)),
        "perm_var_exact": float(np.var(perm_vals)),
        "perm_var_formula": var_formula,
    }


def signed_gain_identity(y_true: np.ndarray, baseline: np.ndarray, adjustment: np.ndarray) -> dict[str, object]:
    """Verify r07 Eq. (31)-(32) piecewise signed gain identity."""
    v = np.asarray(y_true, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    d = np.asarray(adjustment, dtype=np.float64)
    g = np.abs(v) - np.abs(v - d)
    g_mean = float(np.mean(g))
    s_i = float(np.mean(np.abs(d)))
    r_star = np.zeros_like(d)
    nz = d != 0
    r_star[nz] = 2.0 * np.minimum(1.0, np.maximum(0.0, v[nz] / d[nz])) - 1.0
    omega = np.abs(d) / (len(d) * s_i) if s_i > 0 else np.zeros_like(d)
    lhs = g_mean / s_i if s_i > 0 else 0.0
    rhs = float(np.sum(omega * r_star)) if s_i > 0 else 0.0
    return {"g_mean": g_mean, "s_i": s_i, "lhs": lhs, "rhs": rhs, "bound_ok": abs(g_mean) <= s_i + 1e-12}


def accounting_residual(u: float, e: float, p: float) -> float:
    """FG-TPL r07 Eq. (36) labour-rate accounting boundary check."""
    if p <= 0:
        raise ValueError("participation rate p must be strictly positive")
    return float(u - 100.0 * (1.0 - e / p))


def b7_plus_b5_decision(
    *,
    margin: float | None,
    stability: float | None,
    faithfulness: float | None,
    general_flip: float | None,
    tau_m: float,
    tau_b: float,
    tau_f: float,
    tau_r: float,
) -> tuple[bool, tuple[str, ...]]:
    """Apply r07 §4 B7+B5 conjunction (A_i^{7+5} = A_i * 1{1 - general_flip >= tau_R})."""
    reasons: list[str] = []
    if margin is None or not np.isfinite(margin):
        reasons.append("MARGIN_UNAVAILABLE")
    elif margin < tau_m:
        reasons.append("LOW_MARGIN")
    if stability is None or not np.isfinite(stability):
        reasons.append("STABILITY_UNAVAILABLE")
    elif stability < tau_b:
        reasons.append("UNSTABLE_BOOTSTRAP")
    if faithfulness is None or not np.isfinite(faithfulness):
        reasons.append("EXPLANATION_UNAVAILABLE")
    elif faithfulness < tau_f:
        reasons.append("UNFAITHFUL_EXPLANATION")
    if general_flip is None or not np.isfinite(general_flip):
        reasons.append("RANDOM_EDIT_UNAVAILABLE")
    elif (1.0 - general_flip) < tau_r:
        reasons.append("EDIT_SENSITIVE")
    return (len(reasons) == 0), tuple(reasons)
