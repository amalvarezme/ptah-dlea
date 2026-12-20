"""Pre-gate audit and support-preserving E3 policy comparisons."""

from dataclasses import dataclass

import numpy as np

from .policies import quota_from_raw, quota_weights

__provenance__ = {
    "revision": "research-concept-faithfulness-gated-temporal-prototype-learning-r05.md",
    "sections": ["4", "5.3", "5.6", "6.4"],
    "equations": ["11", "13", "14", "15", "25"],
    "invariants": ["pre_gate_audit_weighted_strata", "whole_panel_matching_and_separate_order_support"],
}

GRID = tuple(k / 10 for k in range(3, 10))


@dataclass(frozen=True)
class Audit:
    raw: int
    support: int
    mean: float | None
    vs_placebo: float | None
    accepted: float | None
    rejected: float | None
    coverage: float | None
    excluded_by_group: dict


@dataclass(frozen=True)
class Interval:
    lower95: float | None
    p: float | None
    valid_draws: int


@dataclass(frozen=True)
class RiskPoint:
    target: float
    quota: int
    risk: dict[str, float]
    swaps: dict[str, float]


@dataclass(frozen=True)
class Comparison:
    raw: int
    support: int
    requested_grid: tuple[float, ...]
    points: tuple[RiskPoint, ...]
    mean_gains: dict[str, float]
    uncertainty: dict[str, Interval]
    sufficient_grid: bool


@dataclass(frozen=True)
class PanelEvaluation:
    primary: Comparison
    pair: Comparison | None = None


def _average(values):
    return float(np.mean(values)) if len(values) else None


def _vector(data, name, dtype=float):
    values = np.asarray(data, dtype=dtype)
    if values.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector")
    return values


def pre_gate_audit(fidelity, placebo, accepted, *, groups=None):
    """Equation 15 on joint finite support, ignoring acceptance for the primary means."""
    f, p = _vector(fidelity, "fidelity"), _vector(placebo, "placebo")
    mask = _vector(accepted, "accepted", bool)
    label = np.full(len(f), "all", dtype=object) if groups is None else _vector(groups, "groups", object)
    if not len(f) == len(p) == len(mask) == len(label):
        raise ValueError("audit inputs must cover identical ordered episodes")
    finite = np.isfinite(f) & np.isfinite(p)
    excluded = {}
    for group in label[~finite]:
        excluded[group] = excluded.get(group, 0) + 1
    return Audit(len(f), int(finite.sum()), _average(f[finite]), _average(f[finite]-p[finite]),
                 _average(f[finite & mask]), _average(f[finite & ~mask]),
                 _average(mask[finite]), excluded)


def mismatch(query_classes, assigned_indices, medoid_classes, *, data_kind):
    """Equation 13's generating-class loss, never a label for real or continuous data."""
    _require_synthetic(data_kind)
    q, k, p = (_vector(query_classes, "query classes", object),
               _vector(assigned_indices, "assigned indices", None),
               _vector(medoid_classes, "medoid classes", object))
    if (len(q) != len(k) or k.dtype.kind not in "iu" or np.any(k < 0)
            or np.any(k >= len(p)) or any(x is None for x in q) or any(x is None for x in p)):
        raise ValueError("need a known query class and valid original medoid assignment on every row")
    if any(isinstance(x, (int, float, np.number)) and (not np.isfinite(x) or x < 0)
           for x in (*q, *p)):
        raise ValueError("missing generator classes are not truth labels")
    return (q != p[k]).astype(float)


def _require_synthetic(data_kind):
    if data_kind != "synthetic":
        raise ValueError("known-class mismatch is restricted to labelled synthetic panels")


def _paired_indices(panel_ids, rng, reps):
    units = {}
    for index, panel in enumerate(panel_ids):
        if panel is None or isinstance(panel, (float, np.floating)) and np.isnan(panel):
            raise ValueError("every synthetic episode needs an independent panel identifier")
        units.setdefault(panel, []).append(index)
    if len(units) < 2:
        return
    blocks = tuple(np.asarray(rows, dtype=int) for rows in units.values())
    for _ in range(reps):
        drawn = rng.integers(len(blocks), size=len(blocks))
        yield np.concatenate([blocks[i] for i in drawn])


def _curve(scores, losses, grid, policy, *, include_swap=True):
    raw = len(losses)
    usable = np.logical_and.reduce(tuple(~np.isnan(x) for x in scores.values()))
    support = int(usable.sum())
    points = []
    for coverage in grid:
        quota = quota_from_raw(coverage, raw)
        if not 1 <= quota <= support:
            continue
        weights = {key: quota_weights(value[usable], quota) for key, value in scores.items()}
        risk = {key: float(w @ losses[usable] / quota) for key, w in weights.items()}
        swaps = {key: float(np.abs(w-weights[policy]).sum() / 2) for key, w in weights.items()
                 if key != policy} if include_swap else {}
        points.append(RiskPoint(coverage, quota, risk, swaps))
    return support, tuple(points)


def _contrasts(points, policy):
    if not points:
        return {}
    return {key: float(np.mean([p.risk[key]-p.risk[policy] for p in points]))
            for key in points[0].risk if key != policy}


def interval(observed, draws, requested):
    """One-sided percentile bound and null-centred plus-one p, or unavailable."""
    usable = np.asarray([d for d in draws if d is not None and np.isfinite(d)])
    if observed is None or not np.isfinite(observed) or not requested or len(usable) < .95 * requested:
        return Interval(None, None, len(usable))
    probability = (1 + np.count_nonzero(usable - observed >= observed)) / (1 + len(usable))
    return Interval(float(np.quantile(usable, .05)), float(probability), len(usable))


def holm_adjust(p_values):
    """Retain every named test slot, including missing tests, in family size."""
    if any(not 0 <= p <= 1 for p in p_values.values() if p is not None):
        raise ValueError("p-values must lie in [0, 1]")
    usable = sorted(((key, p) for key, p in p_values.items() if p is not None),
                    key=lambda item: item[1])
    result = dict.fromkeys(p_values)
    adjusted = 0.
    for rank, (key, p) in enumerate(usable):
        adjusted = max(adjusted, min(1., (len(p_values) - rank) * p))
        result[key] = adjusted
    return result


def _order_grid_sufficient(points):
    grid = {p.target for p in points}
    return {.3, .4, .5} <= grid


def _comparison(vectors, loss, panels, grid, *, policy, check_grid, seed, reps):
    support, points = _curve(vectors, loss, grid, policy)
    sufficient = check_grid(points)
    observed = _contrasts(points, policy) if sufficient else {}
    draws = {name: [] for name in vectors if name != policy}
    if observed and reps:
        frozen = tuple(p.target for p in points)
        for idx in _paired_indices(panels, np.random.default_rng(seed), reps):
            resampled = {k: v[idx] for k, v in vectors.items()}
            _, curve = _curve(resampled, loss[idx], frozen, policy, include_swap=False)
            if tuple(p.target for p in curve) != frozen:
                # Do not replace a missing prespecified quota with a better-looking one.
                continue
            for name, effect in _contrasts(curve, policy).items():
                draws[name].append(effect)
    uncertainty = {name: interval(observed.get(name), draw, reps) for name, draw in draws.items()}
    return Comparison(len(loss), support, grid, points, observed, uncertainty, sufficient)


def panel_evaluation(scores, losses, panel_ids, *, family, data_kind, seed, reps, grid=GRID):
    """H1c primary and H1f all-arm/separate pair results on independent panels.

    The caller passes one reserved family and scale, not a post-hoc union. The
    denominator is the same upstream episode list for all curves, including
    unavailable arm scores. Repeated panels retain every paired episode and
    rerank within each redraw. Accepted case identities are not fixed.
    """
    _require_synthetic(data_kind)
    if not isinstance(reps, (int, np.integer)) or reps < 0:
        raise ValueError("bootstrap budget must be a nonnegative integer")
    if family not in ("H1c", "H1f"):
        raise ValueError("unknown E3 comparison family")
    loss = _vector(losses, "losses")
    panels = _vector(panel_ids, "panel IDs", object)
    if len(loss) != len(panels) or not np.isin(loss, (0, 1)).all():
        raise ValueError("paired mismatch must be binary and have an independent panel ID")
    grid = tuple(float(c) for c in grid)
    if len(set(grid)) != len(grid) or any(not 0 < c < 1 for c in grid):
        raise ValueError("coverage grid must be unique and strictly internal")
    arms = ("B7", "B4", "B5", "placebo") if family == "H1c" else ("B11", "B7_matched", "B8", "B9", "B10")
    vectors = {key: _vector(scores[key], key) for key in arms}
    if any(len(val) != len(loss) for val in vectors.values()):
        raise ValueError("all scores and truth must refer to identical episodes")
    if family == "H1c":
        return PanelEvaluation(_comparison(vectors, loss, panels, grid, policy="B7", seed=seed, reps=reps,
                                           check_grid=lambda points: len(points) == len(GRID) and
                                           {p.target for p in points} == set(GRID)))
    joint = _comparison(vectors, loss, panels, grid, policy="B11", seed=seed, reps=reps,
                        check_grid=_order_grid_sufficient)
    pair_vectors = {key: vectors[key] for key in ("B11", "B7_matched")}
    pair = _comparison(pair_vectors, loss, panels, grid, policy="B11", seed=seed, reps=reps,
                       check_grid=lambda points: bool(points))
    return PanelEvaluation(joint, pair)


def audit_uncertainty(fidelity, placebo, accepted, redraws, *, reps):
    """Compute H1b on explicit paired cluster/calendar redraw indices supplied by the caller."""
    center = pre_gate_audit(fidelity, placebo, accepted)
    f, p, a = np.asarray(fidelity, dtype=float), np.asarray(placebo, dtype=float), np.asarray(accepted)
    effects = [pre_gate_audit(f[idx], p[idx], a[idx]) for idx in redraws]
    return {"fidelity": interval(center.mean, [x.mean for x in effects], reps),
            "vs_placebo": interval(center.vs_placebo, [x.vs_placebo for x in effects], reps)}


def order_uncertainty(order_excess, redraws, *, reps):
    """H1f's pre-gate order endpoint, distinct from the mismatch decision claim."""
    v = _vector(order_excess, "order excess")

    def mean(z):
        return _average(z[np.isfinite(z)])

    return interval(mean(v), [mean(v[idx]) for idx in redraws], reps)


def family_verdicts(h1c, h1f, *, h1b, order):
    """Apply both five-slot Holm families without borrowing pair-only evidence.

    `h1b` contains the two Interval objects and `order` is its separate H1f
    analogue. For a real endpoint with two resampling schemes the caller must
    pass the lower (less favorable) bound and larger p across those schemes.
    """
    scores = {"H1b_fidelity": h1b["fidelity"], "H1b_placebo": h1b["vs_placebo"],
              **{f"H1c_{k}": h1c.primary.uncertainty[k] for k in ("B4", "B5", "placebo")}}
    order_scores = {"H1f_order": order, **{f"H1f_{k}": h1f.primary.uncertainty[k]
                                           for k in ("B7_matched", "B8", "B9", "B10")}}
    adjusted = holm_adjust({k: v.p for k, v in scores.items()})
    adjusted.update(holm_adjust({k: v.p for k, v in order_scores.items()}))
    outcomes = {}
    for key, value in (scores | order_scores).items():
        outcomes[key] = None if value.lower95 is None or adjusted[key] is None else (
            value.lower95 > 0 and adjusted[key] < .05)
    return adjusted, outcomes
