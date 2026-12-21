"""Pure-NumPy contracts for FG-TPL r09 Section 8 (Equations 40-42).

Implements:
- Eq. (40): Incumbent-anchored signed relative margin `M^(m)(z; c_i)` bounded in [-1, 1].
- Eq. (41): Continuous margin-drop faithfulness contrast `Delta M_{i,r}` and continuous
  edit resistance `R_i^M = 1 - mean(D_i^rand)`.
- Eq. (42): Continuous selective-reporting gate `A_i^M` (`B7_margin+B5_M`) and optional
  null-calibrated threshold `tau_{Delta M}^null(alpha_gate)`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__provenance__ = {
    "revision": "research-concept-faithfulness-gated-temporal-prototype-learning-r09.md",
    "sections": ["4", "8"],
    "equations": ["40", "41", "42"],
    "invariants": [
        "incumbent_margin_matches_assign_and_turns_negative_on_flip",
        "margin_drop_baseline_cancels_on_matched_draws",
        "null_quantile_threshold_enforces_positive_floor_and_excludes_nonfinite",
    ],
}

DEFAULT_EPS = 1e-12


def incumbent_margin(
    features: np.ndarray,
    prototypes: np.ndarray,
    incumbent: int,
    *,
    eps: float = DEFAULT_EPS,
) -> np.ndarray:
    """Compute Eq. (40) incumbent-anchored signed relative margin for one or more coordinates.

    Matches `prototypes.assign` relative margin when the coordinate remains assigned to
    `incumbent`, equals zero on the Voronoi boundary, turns strictly negative on a flip,
    and remains bounded in [-1, 1].
    """
    z = np.asarray(features, dtype=np.float64)
    p = np.asarray(prototypes, dtype=np.float64)
    if z.ndim == 1:
        z = z[None, :]
    if z.ndim != 2 or p.ndim != 2 or z.shape[1] != p.shape[1]:
        raise ValueError("features and prototypes must be 2D matrices with matching width")
    if p.shape[0] < 2:
        raise ValueError("Eq. (40) requires at least K=2 prototypes")
    if not (0 <= int(incumbent) < p.shape[0]):
        raise ValueError(f"incumbent index {incumbent} out of range for K={p.shape[0]}")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if not np.isfinite(z).all() or not np.isfinite(p).all():
        raise ValueError("features and prototypes must be finite")

    dists = np.linalg.norm(z[:, None, :] - p[None, :, :], axis=2)
    d_inc = dists[:, int(incumbent)]
    rival = dists.copy()
    rival[:, int(incumbent)] = np.inf
    d_riv = np.min(rival, axis=1)
    return (d_riv - d_inc) / (np.maximum(d_riv, d_inc) + eps)


def margin_drop_contrast(
    orig_margin: float,
    selected_margins: np.ndarray,
    control_margins: np.ndarray,
) -> tuple[float, float, float]:
    """Compute Eq. (41) paired margin-drop contrast `(delta_m, drop_sel, drop_ctrl)`.

    Verifies algebraically that baseline `orig_margin` cancels on matched valid draws:
    `drop_sel - drop_ctrl == mean(control_margins - selected_margins)`.
    """
    if not np.isfinite(orig_margin):
        raise ValueError("orig_margin must be finite")
    sel = np.asarray(selected_margins, dtype=np.float64)
    ctrl = np.asarray(control_margins, dtype=np.float64)
    if sel.ndim != 1 or ctrl.ndim != 1 or sel.size == 0 or sel.shape != ctrl.shape:
        raise ValueError("selected_margins and control_margins must be nonempty 1D arrays of equal shape")
    if not np.isfinite(sel).all() or not np.isfinite(ctrl).all():
        raise ValueError("margin arrays must be finite")
    drop_sel = float(np.mean(float(orig_margin) - sel))
    drop_ctrl = float(np.mean(float(orig_margin) - ctrl))
    delta_m = drop_sel - drop_ctrl
    return delta_m, drop_sel, drop_ctrl


def continuous_resistance(mean_random_margin_drop: float) -> float:
    """Compute Eq. (41) continuous edit resistance `R_i^M = 1 - D_bar_i^rand`."""
    if not np.isfinite(mean_random_margin_drop):
        raise ValueError("mean_random_margin_drop must be finite")
    return 1.0 - float(mean_random_margin_drop)


def null_quantile_threshold(
    null_deltas: np.ndarray,
    *,
    alpha_gate: float,
    min_floor: float = 1e-4,
) -> float:
    """Compute Eq. (42) null-calibrated threshold `tau_{Delta M}^null(alpha_gate)`.

    Uses the upper `(1 - alpha_gate)` empirical quantile over finite null contrasts,
    clamped below by the positive floor `min_floor`.
    """
    if not np.isfinite(alpha_gate) or not (0.0 < float(alpha_gate) < 1.0):
        raise ValueError("alpha_gate must lie strictly in (0, 1)")
    if not np.isfinite(min_floor) or float(min_floor) <= 0.0:
        raise ValueError("min_floor must be positive and finite")
    vals = np.asarray(null_deltas, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise ValueError("null_deltas contains no finite values")
    q = float(np.quantile(vals, 1.0 - float(alpha_gate)))
    return max(float(min_floor), q)


@dataclass(frozen=True)
class MarginGateDecision:
    """Result of evaluating Eq. (42) continuous selective-reporting gate `A_i^M`."""

    accepted: bool
    score: float | None
    reasons: tuple[str, ...]


def b7_margin_decision(
    *,
    margin: float | None,
    stability: float | None,
    delta_m: float | None,
    resistance_m: float | None,
    tau_margin: float,
    tau_stability: float,
    tau_delta_m: float,
    tau_resistance_m: float,
    require_resistance: bool = True,
) -> MarginGateDecision:
    """Evaluate Eq. (42) `A_i^M` (`B7_margin+B5_M` or `B7_margin` when `require_resistance=False`).

    Uses ratio alignment (`value / threshold`) so every threshold sits at `1.0`.
    Unavailable measurements never silently coerce to zero and always force refusal.
    """
    cuts = (tau_margin, tau_stability, tau_delta_m, tau_resistance_m)
    if any(not np.isfinite(c) or c <= 0.0 for c in cuts):
        raise ValueError("all thresholds must be positive and finite")

    checks = [
        (margin, tau_margin, "MARGIN_UNAVAILABLE", "LOW_MARGIN"),
        (stability, tau_stability, "STABILITY_UNAVAILABLE", "UNSTABLE_BOOTSTRAP"),
        (delta_m, tau_delta_m, "EXPLANATION_UNAVAILABLE", "UNFAITHFUL_EXPLANATION"),
    ]
    if require_resistance:
        checks.append((resistance_m, tau_resistance_m, "RANDOM_EDIT_UNAVAILABLE", "EDIT_SENSITIVE"))

    reasons: list[str] = []
    ratios: list[float] = []
    for val, cut, miss_code, fail_code in checks:
        if val is None or not np.isfinite(val):
            reasons.append(miss_code)
        else:
            ratios.append(float(val) / float(cut))
            if float(val) < float(cut):
                reasons.append(fail_code)

    score = min(ratios) if len(ratios) == len(checks) else None
    return MarginGateDecision(accepted=(len(reasons) == 0), score=score, reasons=tuple(reasons))
