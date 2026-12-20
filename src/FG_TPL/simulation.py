"""Independent whole-panel generators under r05 Eq. (12), without fitted state."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .panel import STRATA, parse_quarter

__provenance__ = {
    "revision": "research-concept-faithfulness-gated-temporal-prototype-learning-r05.md",
    "sections": ["5.1", "5.2"],
    "equations": ["12"],
    "invariants": [
        "null_panels_never_fabricate_classes", "independent_panels_and_fixed_observation_schedule",
        "held_out_shift_preserves_classes_and_changes_nuisance",
        "hybrid_marks_continuum_units_without_class_truth",
    ],
}

KINDS = ("N0", "N1", "N2", "discrete", "hybrid", "shift")
CLASSES = ("rapid", "slow", "persistence", "relapse")
ROLE_IDS = {"development": 1, "heldout": 2}
CONTINUUM = -1


@dataclass(frozen=True)
class SyntheticPanel:
    values: np.ndarray
    labels: np.ndarray | None
    breaks: np.ndarray
    segments: np.ndarray
    quarters: np.ndarray
    strata: tuple[str, ...]
    observed: np.ndarray
    shape_signal: np.ndarray
    common_factor: np.ndarray
    loadings: np.ndarray
    shock_quarters: tuple[int, ...]
    regime_boundary: int | None
    kind: str
    role: str
    # Seed sequence entropy, not a random stream handed to a learner.
    stream_key: tuple[int, int, int, int]


def _schedule(mask, shape, default, name):
    """Preserve externally frozen observation and survey masks."""
    if mask is None:
        return default
    mask = np.asarray(mask)
    if mask.dtype.kind != "b" or mask.shape != shape:
        raise ValueError(f"{name} must be a boolean matrix with the shape of the panel")
    return mask.copy()


def _shape_signal(kind, countries, quarters, rng):
    t = np.arange(quarters)
    onset = rng.integers(2, max(3, quarters // 3), size=countries)
    age = t[None, :] - onset[:, None]
    since = np.maximum(age, 0)
    amplitude = rng.uniform(0.8, 2.6, size=(countries, 1))
    signal = np.zeros((countries, quarters))
    segments = np.zeros_like(signal, dtype=bool)
    if kind in ("N0", "N2"):
        return signal, None, segments
    decay = rng.uniform(0.11, 0.88, size=(countries, 1))
    if kind == "N1":
        return amplitude * np.exp(-decay * t), None, segments
    continuous = np.exp(-decay * since)

    labels = rng.integers(0, len(CLASSES), size=countries)
    if kind == "hybrid":
        labels[rng.random(countries) < 0.35] = CONTINUUM
    templates = (
        np.exp(-0.85 * since),
        np.exp(-0.20 * since),
        np.ones_like(since, dtype=float),
        np.exp(-0.60 * since) + 0.95 * np.exp(-0.5 * ((since - 6) / 1.4)**2),
    )
    for label, template in enumerate(templates):
        rows = labels == label
        signal[rows] = template[rows]
        lower, upper = (4, 8) if label == 3 else (1, 4)
        segments[rows] = (age[rows] >= lower) & (age[rows] < upper)
    signal[labels == CONTINUUM] = continuous[labels == CONTINUUM]
    return amplitude * np.where(age >= 0, signal, 0), labels, segments


def _common_shock(kind, periods, countries, rng):
    size = len(periods)
    factor = np.zeros(size)
    loadings = np.zeros((countries, size))
    if kind not in ("N2", "hybrid", "shift"):
        return factor, loadings, (), None
    start = int(rng.integers(size // 3, size // 2))
    shocks = (start,)
    boundary = None
    if kind == "shift":
        boundary = size // 2
        # Test a distinct nuisance regime: a second, later common innovation
        # and opposite country loadings after the fixed halfway cut.
        shocks += (min(size - 3, start + max(4, size // 3)),)
    for i, shock in enumerate(shocks):
        amplitude = rng.uniform(0.7, 1.4) if i == 0 else rng.uniform(0.8, 1.7)
        factor[shock:] += amplitude * np.exp(-0.23 * np.arange(size - shock))
    loadings[:] = rng.uniform(0.3, 0.9, size=(countries, 1))
    if boundary is not None:
        loadings[:, boundary:] *= -1
    return factor, loadings, tuple(int(periods[i]) for i in shocks), (
        None if boundary is None else int(periods[boundary])
    )


def _disturbance(countries, quarters, rng):
    # Gaussian AR(1) with a separate, country-specific scale. Initialise
    # from its stationary distribution so early positions aren't special.
    rho = rng.uniform(0.17, 0.70, size=countries)
    sd = rng.uniform(0.10, 0.35, size=countries)
    innovation = rng.normal(size=(countries, quarters))
    noise = np.empty_like(innovation)
    noise[:, 0] = sd * innovation[:, 0]
    scale = sd * np.sqrt(1 - rho**2)
    for i in range(1, quarters):
        noise[:, i] = rho * noise[:, i - 1] + scale * innovation[:, i]
    return noise


def simulate_panel(kind: str, *, seed: int = 2711, countries: int = 8, quarters: int = 48,
                   replicate: int = 0, role: str | None = None,
                   calendar: Sequence[str | int] | None = None,
                   strata: Sequence[str] | None = None,
                   observed=None, breaks=None) -> SyntheticPanel:
    """Return one reproducible panel, the independent synthetic sampling unit.

    The default schedules are toy assumptions. Supply a shared regular
    calendar and fixed observation/break masks for the fitted-null protocol.
    In hybrid panels labels equal to -1 identify continuum episodes, not
    another class. The shift is always held out; no fitting happens here.
    """
    if kind not in KINDS:
        raise ValueError(f"Unknown simulation family: {kind}")
    if role is None:
        role = "heldout" if kind == "shift" else "development"
    if role not in ROLE_IDS or (kind == "shift" and role != "heldout"):
        raise ValueError("The shifted generator is held-out only")
    if type(seed) is not int or type(replicate) is not int or min(seed, replicate) < 0:
        raise ValueError("Simulation seed and replicate must be nonnegative integers")
    if type(countries) is not int or type(quarters) is not int or countries < 1 or quarters < 12:
        raise ValueError("A panel needs at least one country and twelve quarters")
    if calendar is None:
        start = parse_quarter("2000Q1")
        periods = np.arange(start, start + quarters)
    else:
        periods = np.array([parse_quarter(t) for t in np.asarray(calendar).tolist()])
        if periods.shape != (quarters,) or not np.all(np.diff(periods) == 1):
            raise ValueError("Use one common regular quarterly calendar")
    if strata is None:
        roster = tuple(sorted(STRATA))
        strata = tuple(roster[i % len(roster)] for i in range(countries))
    if len(strata) != countries or any(group not in STRATA for group in strata):
        raise ValueError("Each simulated country needs one declared geographic stratum")

    stream = (seed, ROLE_IDS[role], KINDS.index(kind) + 1, replicate)
    shape, climate, innovation, schedule = (
        np.random.default_rng(k) for k in np.random.SeedSequence(stream).spawn(4)
    )
    signal, labels, segments = _shape_signal(kind, countries, quarters, shape)
    factor, loadings, shocks, boundary = _common_shock(kind, periods, countries, climate)
    level = climate.uniform(5, 11, size=(countries, 1))
    seasonal = 0.0
    if kind not in ("N0", "N1"):
        seasonal = climate.uniform(0, 0.43, size=(countries, 1)) * np.sin(
            np.pi * (periods % 4) / 2 + climate.uniform(0, 2 * np.pi, size=(countries, 1))
        )
    data = level + signal + seasonal + loadings * factor + _disturbance(countries, quarters, innovation)
    grid = (countries, quarters)
    # Missingness has a common calendar component plus country-specific
    # variation, independent of class and the nuisance/core shape streams.
    keep = (schedule.random(quarters) >= 0.02) & (schedule.random(grid) >= 0.05)
    observed = _schedule(observed, grid, keep, "observed")
    breaks = _schedule(breaks, grid, schedule.random(grid) < 0.015, "breaks")
    data = np.where(observed, data, np.nan)
    for array in (data, observed, breaks, segments, periods, signal, factor, loadings):
        array.setflags(write=False)
    if labels is not None:
        labels.setflags(write=False)
    return SyntheticPanel(data, labels, breaks, segments, periods, tuple(strata), observed,
                          signal, factor, loadings, shocks, boundary, kind, role, stream)
