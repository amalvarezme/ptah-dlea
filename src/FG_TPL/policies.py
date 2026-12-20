"""Frozen native decisions and diagnostic scores, without outcome labels."""

from dataclasses import dataclass, fields
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

__provenance__ = {
    "revision": "research-concept-faithfulness-gated-temporal-prototype-learning-r05.md",
    "sections": ["4", "5.3", "6.4"],
    "equations": ["9", "10", "11", "24", "25"],
    "invariants": ["native_gates_signed_rank_and_missing_order_support",
                   "raw_round_half_up_and_fractional_ties"],
}


@dataclass(frozen=True)
class EpisodeSignals:
    distance: float | None = None
    margin: float | None = None
    stability: float | None = None
    faithfulness: float | None = None
    general_flip: float | None = None
    placebo: float | None = None
    ordered: float | None = None
    order: float | None = None
    radius: float | None = None
    surrogate: float | None = None
    counterfactual: float | None = None
    random_score: float | None = None
    exclusions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Thresholds:
    margin: float = .05
    stability: float = .05
    faithfulness: float = .05
    order: float = .05
    distance: float = .05
    resistance: float = .05
    radius: float = .05
    counterfactual: float = .05
    random: float = .5

    def __post_init__(self):
        if any(not np.isfinite(getattr(self, field.name)) or getattr(self, field.name) <= 0
               for field in fields(self)):
            raise ValueError("thresholds must be positive and finite")


@dataclass(frozen=True)
class ArmDecision:
    score: float | None
    accepted: bool
    reasons: tuple[str, ...]


def _finite(value):
    return value is not None and np.isfinite(value)


def calibrate_thresholds(development):
    """Outcome-free calibration; supported signed signals are not clamped."""
    records = tuple(x for x in development if not x.exclusions)

    def median(name, *, transform=lambda x: x):
        vals = [transform(getattr(x, name)) for x in records if _finite(getattr(x, name))]
        return max(.05, float(np.median(vals))) if vals else .05

    return Thresholds(margin=median("margin"), stability=median("stability"),
                      faithfulness=median("faithfulness"), order=median("order"),
                      distance=median("distance"), resistance=median("general_flip", transform=lambda x: 1-x),
                      radius=median("radius"), counterfactual=median("counterfactual"))


def score_episode(signals, thresholds):
    """Measure all v01 arms; exclusions and absent measurements never become zero scores."""
    s, t = signals, thresholds

    def decide(score, reasons=()):
        reasons = tuple(dict.fromkeys((*s.exclusions, *reasons)))
        return ArmDecision(None if s.exclusions else score, not reasons, reasons)

    def singular(value, cutoff, missing, failed, *, descending=True, infinite=False):
        if not _finite(value) and not (infinite and value == np.inf):
            return decide(None, (missing,))
        meets = value >= cutoff if descending else value <= cutoff
        return decide(float(value) if descending else -float(value), () if meets else (failed,))

    def joint(features):
        reasons, components = [], []
        for value, threshold, missing, failed in features:
            if not _finite(value):
                reasons.append(missing)
            else:
                components.append(value / threshold)
                if value < threshold:
                    reasons.append(failed)
        return decide(min(components) if len(components) == len(features) else None, reasons)

    base = [
        (s.margin, t.margin, "MARGIN_UNAVAILABLE", "LOW_MARGIN"),
        (s.stability, t.stability, "STABILITY_UNAVAILABLE", "UNSTABLE_BOOTSTRAP"),
    ]

    def faithfulness(value):
        return (value, t.faithfulness, "EXPLANATION_UNAVAILABLE", "UNFAITHFUL_EXPLANATION")

    order = (s.order, t.order, "ORDER_CONTRAST_UNAVAILABLE", "LOW_ORDER_EXCESS")
    matched = [*base, faithfulness(s.ordered)]
    matched_7 = joint(matched)
    if not _finite(s.order):
        matched_7 = decide(None, (*matched_7.reasons, "ORDER_CONTRAST_UNAVAILABLE"))

    return {
        "B0": decide(0.0),
        "B1": singular(s.random_score, t.random, "RANDOM_SCORE_UNAVAILABLE", "RANDOM_REJECTION"),
        "B2": singular(s.distance, t.distance, "DISTANCE_UNAVAILABLE", "DISTANT_MATCH", descending=False),
        "B3": singular(*base[0]),
        "B4": joint(base),
        "B5": singular(1-s.general_flip if _finite(s.general_flip) else None, t.resistance,
                       "RANDOM_EDIT_UNAVAILABLE", "EDIT_SENSITIVE"),
        "B6": singular(*faithfulness(s.faithfulness)),
        "B7": joint([*base, faithfulness(s.faithfulness)]),
        "placebo": joint([*base, faithfulness(s.placebo)]),
        "B7_matched": matched_7,
        "B8": singular(s.radius, t.radius, "RADIUS_UNAVAILABLE", "LOW_RADIUS", infinite=True),
        "B9": joint([*base, faithfulness(s.surrogate)]),
        "B10": singular(s.counterfactual, t.counterfactual, "COUNTERFACTUAL_UNAVAILABLE", "LOW_CF_DISTANCE"),
        "B11": joint([*matched, order]),
    }


def quota_from_raw(coverage, population):
    """Decimal round-half-up at the original support denominator."""
    if not 0 <= coverage <= 1 or not isinstance(population, (int, np.integer)) or population < 0:
        raise ValueError("invalid coverage or population")
    return int((Decimal(str(coverage)) * int(population)).to_integral_value(rounding=ROUND_HALF_UP))


def quota_weights(scores, quota):
    """Expected inclusion under uniform exact ties; NaN marks unsupported rows."""
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1:
        raise ValueError("expected a one-dimensional score vector")
    usable = ~np.isnan(s)
    if quota < 1 or quota > usable.sum():
        return None
    values = s[usable]
    cutoff = np.partition(values, len(values) - quota)[len(values) - quota]
    above = usable & (s > cutoff)
    ties = usable & (s == cutoff)
    return above.astype(float) + ties * ((quota - above.sum()) / ties.sum())
