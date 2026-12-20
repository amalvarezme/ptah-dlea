"""Independent, support-matched block perturbations of a frozen original model."""

from collections import Counter
from dataclasses import dataclass
import hashlib
from typing import Callable

import numpy as np

from .geometry import interior_starts, paired_starts

__provenance__ = {
    "revision": "research-concept-faithfulness-gated-temporal-prototype-learning-r05.md",
    "sections": ["3", "6.2", "6.3", "6.4"],
    "equations": ["7", "8", "22", "23"],
    "invariants": ["frozen_independent_interventions", "historical_availability_and_uniform_valid_orders"],
}

Source = Callable[[int, int, np.random.Generator], np.ndarray | None]


@dataclass(frozen=True)
class EditBudget:
    valid: int = 64
    attempts: int = 512

    def __post_init__(self):
        if not 1 <= self.valid <= self.attempts:
            raise ValueError("valid draw budget must be positive and no larger than attempts")


@dataclass(frozen=True)
class EditScales:
    """Development-only SDs of boundary jumps, raw distances and normalized distances."""

    boundary: float = 1.0
    raw: float = 1.0
    shape: float = 1.0
    caliper: float = .25
    min_intensity: float = 1e-8

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in
               (self.boundary, self.raw, self.shape, self.caliper, self.min_intensity)):
            raise ValueError("edit scales, caliper and intensity floor must be positive and finite")


@dataclass(frozen=True)
class HistoricalWindow:
    values: tuple[float, ...]
    start_quarter: int
    available_at: int
    break_free: bool = True


def historical_source(donors, *, query_last_quarter, query_start_quarter):
    """Supply earlier season-matched donor blocks; the caller owns the fold embargo.

    Quarters are consecutive integer ordinals. `available_at` bounds release of
    the full donor window, not just observation period. Missing/broken windows
    are excluded; donors extending into the query are not sampled.
    """
    if query_start_quarter > query_last_quarter:
        raise ValueError("query quarters are reversed")
    bank = []
    for donor in donors:
        values = np.asarray(donor.values, dtype=float)
        last = donor.start_quarter + len(values) - 1
        if donor.break_free and values.ndim == 1 and len(values) and np.isfinite(values).all() and (
            last < query_start_quarter and last <= donor.available_at <= query_last_quarter
        ):
            bank.append((donor.start_quarter, values.copy()))
    cache = {}

    def source(start, length, rng):
        key = ((query_start_quarter + start) % 4, length)
        if key not in cache:
            cache[key] = tuple(values[k:k + length] for quarter, values in bank
                               for k in interior_starts(len(values), length)
                               if (quarter + k) % 4 == key[0])
        candidates = cache[key]
        return candidates[int(rng.integers(len(candidates)))].copy() if candidates else None

    return source


def gaussian_source(moments):
    """Wrap precomputed conditional Gaussian block means/covariances, never fit them."""
    frozen = {start: (np.array(mean, dtype=float, copy=True), np.array(cov, dtype=float, copy=True))
              for start, (mean, cov) in moments.items()}

    def source(start, length, rng):
        if start not in frozen:
            return None
        mean, covariance = frozen[start]
        if mean.shape != (length,) or covariance.shape != (length, length):
            raise ValueError("Gaussian moments do not match the block length")
        return rng.multivariate_normal(mean, covariance, check_valid="raise")

    return source


@dataclass(frozen=True)
class Contrast:
    ordered: float
    reference: float | None
    excess: float | None
    valid_draws: int
    raw_imbalance: float | None = None
    shape_imbalance: float | None = None
    boundary_imbalance: float | None = None


def paired_contrast(selected, controls, *, weights=None):
    """Use the as-drawn order for T and both distinct valid orders for R."""
    a, b = np.asarray(selected, dtype=float), np.asarray(controls, dtype=float)
    if a.ndim != 2 or a.shape != b.shape or a.shape[1] != 2 or not len(a):
        raise ValueError("expected paired nonempty two-order populations")
    if not np.isin(a, (0, 1)).all() or not np.isin(b, (0, 1)).all():
        raise ValueError("undefined assignments are not flip outcomes")
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (len(a),) or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("invalid common multiset weights")
    diff = a-b
    ordered = float(np.average(diff[:, 0], weights=w))
    reference = float(np.average(diff.mean(axis=1), weights=w))
    return Contrast(ordered, reference, ordered-reference, len(a))


@dataclass(frozen=True)
class PhaseCounts:
    attempted: int
    valid: int
    invalid_by_rule: dict[str, int]
    model_calls: int
    surrogate_calls: int = 0


@dataclass(frozen=True)
class Counterfactual:
    distance: float | None
    status: str
    checked: int


@dataclass(frozen=True)
class AssayResult:
    nominations: dict[str, tuple[int, int] | None]
    discovery: dict[str, Contrast | None]
    gate: dict[str, Contrast | None]
    audit: dict[str, Contrast | None]
    phases: dict[str, PhaseCounts]
    general_flip: float | None
    counterfactual: Counterfactual
    reason: str | None = None


def phase_rng(seed, episode_key, phase):
    """Reproducible distinct streams for each episode and phase, including future alignment."""
    if phase not in {"discovery", "gate", "audit", "alignment", "placebo", "comparators"}:
        raise ValueError("unknown intervention phase")
    digest = hashlib.blake2b(f"{episode_key}\0{phase}".encode(), digest_size=16).digest()
    return np.random.default_rng(np.random.SeedSequence([int(seed), int.from_bytes(digest, "little")]))


def surrogate_agreement(original_labels, surrogate_labels):
    """Report matched prediction counts after a frozen surrogate has been evaluated."""
    original, surrogate = tuple(original_labels), tuple(surrogate_labels)
    if len(original) != len(surrogate):
        raise ValueError("original and surrogate labels must be paired")
    valid = tuple((a, b) for a, b in zip(original, surrogate) if a is not None and b is not None)
    return sum(a == b for a, b in valid), len(valid)


def _shape(x, floor):
    if not np.isfinite(x).all():
        return None
    z = x - x.mean()
    intensity = np.linalg.norm(z)
    return z / intensity if np.isfinite(intensity) and intensity > floor else None


@dataclass(frozen=True)
class _Edit:
    windows: tuple[np.ndarray, ...]
    metrics: np.ndarray  # orders x [left edge change, right edge change, raw norm, shape norm]


class _Phase:
    def __init__(self, x, shape, starts, length, source, assignment, original, rng, *,
                 pair_order, budget, scales, admissible):
        self.x, self.assignment, self.original = x, assignment, original
        self.budget, self.scales, self.length = budget, scales, length
        self.calls = self.surrogate_calls = 0
        self.rows = {}
        self.invalid = Counter()
        self.cache = {}
        for start in starts:
            rows = []
            self.rows[start] = rows
            for _ in range(budget.attempts):
                values = source(start, length, rng)
                if values is None:
                    self.invalid["DONOR_UNAVAILABLE"] += 1
                    rows.append(None)
                    continue
                values = np.asarray(values, dtype=float)
                if values.shape != (length,) or not np.isfinite(values).all():
                    self.invalid["INVALID_REPLACEMENT"] += 1
                    rows.append(None)
                    continue
                if pair_order and values[0] == values[1]:
                    self.invalid["ONLY_ONE_ORDER"] += 1
                    rows.append(None)
                    continue
                windows, metrics = [], []
                for order in (values, values[::-1]) if pair_order else (values,):
                    edited = x.copy()
                    stop = start + length
                    edited[start:stop] = order
                    normalized = _shape(edited, scales.min_intensity)
                    if normalized is None:
                        self.invalid["UNDEFINED_SHAPE"] += 1
                        break
                    if admissible is not None and not admissible(edited.copy(), start, length):
                        self.invalid["INADMISSIBLE_PATH"] += 1
                        break
                    windows.append(edited)
                    metrics.append((order[0] - x[start], order[-1] - x[stop-1],
                                    np.linalg.norm(edited-x), np.linalg.norm(normalized-shape)))
                if len(windows) != (2 if pair_order else 1):
                    rows.append(None)
                    continue
                scaled = np.asarray(metrics) / [scales.boundary, scales.boundary, scales.raw, scales.shape]
                if pair_order and np.any(np.ptp(scaled, axis=0) > scales.caliper):
                    self.invalid["ORDER_DISPLACEMENT_IMBALANCE"] += 1
                    rows.append(None)
                else:
                    rows.append(_Edit(tuple(windows), scaled))

    def opportunities(self, start):
        return tuple(i for i, edit in enumerate(self.rows[start]) if edit is not None)

    def pairs(self, a, b):
        if abs(a-b) < self.length:
            return ()
        common = []
        for i, (left, right) in enumerate(zip(self.rows[a], self.rows[b])):
            if left is not None and right is not None and np.all(
                np.ptp(np.vstack((left.metrics, right.metrics)), axis=0) <= self.scales.caliper
            ):
                common.append(i)
                if len(common) == self.budget.valid:
                    break
        return tuple(common)

    def flips(self, start, rows, *, ordered_only=False):
        results = []
        for i in rows:
            outcomes = []
            for k, edited in enumerate(self.rows[start][i].windows):
                if ordered_only and k:
                    break
                key = (start, i, k)
                if key not in self.cache:
                    label = self.assignment(edited.copy())
                    self.calls += 1
                    if label is not None and not isinstance(label, (str, int, np.integer)):
                        raise ValueError("assignment must return a scalar label or None")
                    self.cache[key] = None if label is None else int(label != self.original)
                outcomes.append(self.cache[key])
            results.append(outcomes)
        return np.asarray(results, dtype=float)

    def measure(self, nomination, *, ordered_only=False):
        if nomination is None:
            return None
        a, b = nomination
        rows = self.pairs(a, b)
        if len(rows) < self.budget.valid:
            return None
        flip_a, flip_b = [self.flips(start, rows, ordered_only=ordered_only) for start in nomination]
        if not np.isfinite(flip_a).all() or not np.isfinite(flip_b).all():
            self.invalid["ASSIGNMENT_UNAVAILABLE"] += int((~np.isfinite(flip_a)).sum() +
                                                         (~np.isfinite(flip_b)).sum())
            return None
        m = np.array([np.ptp(np.vstack((self.rows[a][i].metrics, self.rows[b][i].metrics)), axis=0)
                      for i in rows]).mean(axis=0)
        secondary = float(m[2]), float(m[3]), float(max(m[0], m[1]))
        if flip_a.shape[1] == 2:
            contrast = paired_contrast(flip_a, flip_b)
            return Contrast(contrast.ordered, contrast.reference, contrast.excess, len(rows), *secondary)
        return Contrast(float((flip_a-flip_b).mean()), None, None, len(rows), *secondary)

    def counts(self):
        return PhaseCounts(sum(map(len, self.rows.values())), sum(edit is not None
                           for draws in self.rows.values() for edit in draws),
                           dict(self.invalid), self.calls, self.surrogate_calls)


def run_assay(x, assignment, source: Source, *, seed, episode_key, length=1,
              budget=EditBudget(), scales=EditScales(), paired_order=False,
              surrogate=None, admissible=None):
    """Call a frozen assignment on finite corrected histories; this function never fits it.

    Every contrast requires `budget.valid` jointly admissible paired draws.
    `source` supplies replacements; `admissible(path, start, length)` must not
    use the assignment, flip outcomes or target labels. `surrogate(path, incumbent)`
    is an optional separately frozen original-winner score; only discovery calls it.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not len(x):
        raise ValueError("expected one corrected episode")
    if paired_order and length != 2:
        raise ValueError("strict paired order supports two-quarter segments only")
    empty = {arm: None for arm in ("selected", "placebo", "surrogate")}

    def unavailable(reason):
        return AssayResult(empty.copy(), empty.copy(), empty.copy(), empty.copy(), {},
                           None, Counterfactual(None, "unavailable", 0), reason)

    starts = interior_starts(len(x), length)
    if not paired_starts(len(x), length):
        return unavailable("ORDER_SUPPORT_UNAVAILABLE" if paired_order else "MATCHED_SUPPORT_UNAVAILABLE")
    shape = _shape(x, scales.min_intensity)
    if shape is None:
        return unavailable("UNDEFINED_ORIGINAL_SHAPE")
    original = assignment(x.copy())
    if original is None:
        return unavailable("ORIGINAL_ASSIGNMENT_UNAVAILABLE")
    if not isinstance(original, (str, int, np.integer)):
        raise ValueError("assignment must return a scalar label or None")

    def phase(name):
        return _Phase(x, shape, starts, length, source, assignment, original,
                      phase_rng(seed, episode_key, name), pair_order=paired_order,
                      budget=budget, scales=scales, admissible=admissible)

    discovery = phase("discovery")
    candidates, pairs = {}, {}
    for a in starts:
        for b in starts:
            if a < b:
                pairs[a, b] = discovery.pairs(a, b)
    for a in starts:
        for b in starts:
            if a != b:
                rows = pairs[min(a, b), max(a, b)]
                if len(rows) == budget.valid:
                    candidates[a] = (b, rows)
                    break

    def select(values):
        return max(values, key=values.get) if values else None

    values = {}
    for a, (_, rows) in candidates.items():
        scores = discovery.flips(a, rows, ordered_only=True)
        if np.isfinite(scores).all():
            values[a] = float(scores.mean())
    chosen = select(values)
    random = phase_rng(seed, episode_key, "placebo").choice(tuple(candidates)) if candidates else None
    rival = None
    if surrogate is not None and candidates:
        score_before = float(surrogate(x.copy(), original))
        discovery.surrogate_calls += 1
        scores = {}
        for a, (_, rows) in candidates.items():
            after = np.asarray([surrogate(discovery.rows[a][i].windows[0].copy(), original) for i in rows])
            discovery.surrogate_calls += len(rows)
            if np.isfinite(after).all() and np.isfinite(score_before):
                scores[a] = score_before - float(after.mean())
        rival = select(scores)
    nominations = {arm: (int(a), candidates[a][0]) if a is not None else None
                   for arm, a in (("selected", chosen), ("placebo", random), ("surrogate", rival))}
    discovery_values = {arm: discovery.measure(pair) for arm, pair in nominations.items()}
    gate, audit = phase("gate"), phase("audit")
    gate_values = {arm: gate.measure(pair) for arm, pair in nominations.items()}
    audit_values = {arm: audit.measure(pair) for arm, pair in nominations.items()}

    # Use a dedicated comparator stream so general perturbation sensitivity and
    # shortest found edits do not choose the explanation segment or its controls.
    comparators = phase("comparators")
    block_rates, distances = [], []
    valid_checks = 0
    for start in starts:
        rows = comparators.opportunities(start)[:budget.valid]
        flips = comparators.flips(start, rows)
        if len(rows) == budget.valid and np.isfinite(flips[:, 0]).all():
            block_rates.append(float(flips[:, 0].mean()))
        for i, indicators in zip(rows, flips):
            for k, indicator in enumerate(indicators):
                if np.isfinite(indicator):
                    valid_checks += 1
                    if indicator:
                        distances.append(float(comparators.rows[start][i].metrics[k, 2] * scales.raw))
    cf = Counterfactual(min(distances) if distances else None,
                        "found" if distances else ("search_failed" if valid_checks else "unavailable"),
                        comparators.calls)
    counts = {name: run.counts() for name, run in (("discovery", discovery), ("gate", gate),
                                                  ("audit", audit), ("comparators", comparators))}
    # Alignment owns its own stream; an assay never recycles discovery/gate/audit draws for it.
    return AssayResult(nominations, discovery_values, gate_values, audit_values, counts,
                       float(np.mean(block_rates)) if block_rates else None, cf,
                       None if candidates else "MATCHED_SUPPORT_UNAVAILABLE")
