"""Calendar-first history eligibility, seasonal profiles and shape normalization."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .panel import Panel, parse_quarter

__provenance__ = {
    "revision": "research-concept-faithfulness-gated-temporal-prototype-learning-r05.md",
    "sections": ["1", "5.1"],
    "equations": ["1", "2", "3"],
    "invariants": [
        "visible_shape_does_not_leak_hidden_values", "regular_and_shock_windows_are_distinct",
        "geographic_and_calendar_embargoes_include_seasonal_rows", "history_rejects_invalid_episodes",
        "seasonal_profile_uses_only_available_past_window",
    ],
}

DEVELOPMENT_START = "2000Q1"
DEVELOPMENT_END = "2022Q4"
SHOCK_START = "2020Q2"
SHOCK_END = {4: "2021Q4", 8: "2022Q1"}
WARMUP = 8


def normalize(x, mask=None, floor=1e-8):
    """Return shape, visible mean and scale; True means visible.

    Hidden values do not enter arithmetic, including when they are nonfinite.
    A visible-flat masked row is allowed with the floor. An entirely observed
    flat episode is ineligible; near-flat screening is a separate decision.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim not in (1, 2) or x.shape[-1] < 2:
        raise ValueError("Expected a vector or batch with at least two time positions")
    if not math.isfinite(floor) or floor <= 0:
        raise ValueError("The normalization floor must be positive and finite")
    if mask is None:
        visible = np.ones(x.shape, dtype=bool)
    else:
        visible = np.asarray(mask)
        if visible.dtype.kind != "b" or visible.shape not in (x.shape, (x.shape[-1],)):
            raise ValueError("Expected a boolean visible mask aligned with the episode")
        visible = np.broadcast_to(visible, x.shape)
    count = visible.sum(axis=-1)
    if np.any(count == 0):
        raise ValueError("Every episode needs a visible position")
    if not np.isfinite(x[visible]).all():
        raise ValueError("All visible observations must be finite")
    safe = np.where(visible, x, 0.0)
    mean = safe.sum(axis=-1) / count
    centered = np.where(visible, safe - mean[..., None], 0.0)
    norm = np.linalg.norm(centered, axis=-1)
    complete = visible.all(axis=-1)
    if np.any(complete & (norm == 0)):
        raise ValueError("A complete flat episode has no shape")
    scale = np.where(complete, norm, np.maximum(norm, floor))
    return centered / scale[..., None], mean, scale


def _width(width: int) -> int:
    if type(width) is not int or width not in (4, 8):
        raise ValueError("History length must be four or eight quarters")
    return width


def regular_starts(start: str | int, end: str | int, width: int) -> tuple[int, ...]:
    """One nonoverlapping common grid anchored at the last allowed quarter."""
    width = _width(width)
    first, last = parse_quarter(start), parse_quarter(end)
    if first > last:
        raise ValueError("The inventory start is later than its end")
    return tuple(reversed(range(last - width + 1, first - 1, -width)))


def shock_starts(width: int) -> tuple[int, ...]:
    """Separate overlapping stress-test windows, never members of the regular grid."""
    width = _width(width)
    first, last = parse_quarter(SHOCK_START), parse_quarter(SHOCK_END[width])
    return tuple(range(first, last - width + 2))


@dataclass(frozen=True)
class Partition:
    kind: str
    width: int
    train: tuple[str, ...]
    evaluate: tuple[str, ...]
    train_end: int
    evaluation: tuple[int, int] | None
    reserved: tuple[tuple[int, int], ...]
    warmup: int

    def excludes_raw(self, quarters: Iterable[int]) -> bool:
        return any(a <= q <= b for q in quarters for a, b in self.reserved)


def make_partition(panel: Panel, kind: str, width: int, *, holdout: int | str | None = None,
                   train_end: str | int = DEVELOPMENT_END,
                   evaluation: tuple[str | int, str | int] | None = None,
                   warmup: int = WARMUP) -> Partition:
    """Bind geographic or temporal holdouts before generating any histories."""
    width = _width(width)
    train_end = parse_quarter(train_end)
    if type(warmup) is not int or warmup < WARMUP or warmup % 4:
        raise ValueError("Seasonal warm-up must contain at least two complete annual cycles")
    if kind in ("loeo", "logo"):
        if evaluation is not None:
            raise ValueError("Use a forward partition for a separate evaluation interval")
        if kind == "loeo" and type(holdout) is int:
            held = tuple(c for c in panel.countries if panel.folds[c] == holdout)
        elif kind == "logo" and isinstance(holdout, str):
            held = tuple(c for c in panel.countries if panel.strata[c] == holdout)
        else:
            raise ValueError("Use a registered fold number or named geographic stratum")
        donors = tuple(c for c in panel.countries if c not in held)
        if not held or not donors:
            raise ValueError("Partition must have distinct nonempty training and held-out countries")
        return Partition(kind, width, donors, held, train_end, None, (), warmup)
    if holdout is not None:
        raise ValueError("A calendar partition does not accept geographic holdout IDs")
    if kind == "shock":
        if evaluation is not None:
            raise ValueError("Shock bounds are registered separately at each window length")
        period = parse_quarter(SHOCK_START), parse_quarter(SHOCK_END[width])
        reserved = (period,)
    elif kind == "forward" and evaluation is not None:
        period = parse_quarter(evaluation[0]), parse_quarter(evaluation[1])
        if not train_end < period[0] <= period[1]:
            raise ValueError("Forward evaluation must start after the training cutoff")
        # Test preprocessing reads these earlier quarters too. Embargo them
        # from the fitted side, even where a nominal split would keep them.
        reserved = ((period[0] - warmup, period[1]),)
    else:
        raise ValueError("Expected loeo, logo, shock or forward with an evaluation interval")
    return Partition(kind, width, panel.countries, panel.countries,
                     train_end, period, reserved, warmup)


@dataclass(frozen=True)
class Episode:
    country: str
    stratum: str
    quarters: tuple[int, ...]
    season_quarters: tuple[int, ...]
    season_profile: tuple[float, ...]
    values: np.ndarray
    intensity: float


@dataclass(frozen=True)
class WindowRead:
    episode: Episode | None
    reason: str


def screen_history(panel: Panel, country: str, start: str | int, width: int, *,
                   partition: Partition | None = None, side: str = "inventory",
                   min_intensity: float = 1e-8) -> WindowRead:
    """Screen and correct one candidate, without granting training or release authority."""
    start, width = parse_quarter(start), _width(width)
    if not math.isfinite(min_intensity) or min_intensity < 0:
        raise ValueError("The near-flat cutoff must be finite and nonnegative")
    if country not in panel.strata:
        raise ValueError(f"Unknown country: {country}")
    if (partition is None and side != "inventory") or (
        partition is not None and (side not in ("train", "evaluate") or width != partition.width)
    ):
        raise ValueError("A named partition is required for the training and evaluation sides")
    end = start + width - 1
    warmup = partition.warmup if partition is not None else WARMUP
    if partition is not None:
        countries = partition.train if side == "train" else partition.evaluate
        if country not in countries:
            return WindowRead(None, "outside_geography")
        bounds = partition.evaluation if side == "evaluate" else None
        if (bounds is None and end > partition.train_end) or (
            bounds is not None and not bounds[0] <= start <= end <= bounds[1]
        ):
            return WindowRead(None, "outside_calendar")
    season_end = start
    if partition is not None and partition.kind == "shock" and side == "evaluate":
        season_end = partition.evaluation[0]
    prior = tuple(range(season_end - warmup, season_end))
    quarters = tuple(range(start, end + 1))
    if partition is not None and side == "train" and partition.excludes_raw((*prior, *quarters)):
        return WindowRead(None, "reserved_overlap")
    # Survey continuity spans the full interval, including intervening
    # shock quarters when a stress-test history starts later than the
    # beginning of that shock. Only prior + history *values* enter the work.
    span = tuple((country, q) for q in range(prior[0], end + 1))
    if any(key not in panel.rows for key in span):
        return WindowRead(None, "missing_quarter")
    if any(key in panel.break_keys for key in span):
        return WindowRead(None, "break")
    if len({panel.rows[key].survey for key in span}) != 1:
        return WindowRead(None, "survey_change")
    used = {q: panel.rows[(country, q)].unemployment for q in (*prior, *quarters)}
    if any(value is None for value in used.values()):
        return WindowRead(None, "missing_value")
    seasons = np.asarray([np.mean([used[q] for q in prior if q % 4 == k]) for k in range(4)])
    seasons -= seasons.mean()
    values = np.asarray([used[q] - seasons[q % 4] for q in quarters])
    intensity = float(np.linalg.norm(values - values.mean()))
    numerical = 64 * np.finfo(float).eps * max(1.0, float(np.abs(values).max()))
    if intensity <= max(min_intensity, numerical):
        return WindowRead(None, "near_flat")
    values.setflags(write=False)
    return WindowRead(Episode(country, panel.strata[country], quarters, prior,
                             tuple(seasons), values, intensity), "eligible")


@dataclass(frozen=True)
class Screen:
    episodes: tuple[Episode, ...]
    by_country: dict[str, dict[str, int]]


def screen_partition(panel: Panel, partition: Partition, *, side: str,
                     start: str | int = DEVELOPMENT_START, min_intensity: float = 1e-8) -> Screen:
    """Count all country slots, including countries with no eligible history."""
    if side not in ("train", "evaluate"):
        raise ValueError("Unknown split side")
    countries = partition.train if side == "train" else partition.evaluate
    first, end = parse_quarter(start), partition.train_end
    if side == "evaluate" and partition.evaluation is not None:
        first, end = partition.evaluation
    starts = (
        shock_starts(partition.width) if partition.kind == "shock" and side == "evaluate"
        else regular_starts(first, end, partition.width)
    )
    episodes, by_country = [], {}
    for country in countries:
        counts = Counter(eligible=0)
        for t in starts:
            read = screen_history(panel, country, t, partition.width, partition=partition,
                                  side=side, min_intensity=min_intensity)
            counts[read.reason] += 1
            if read.episode is not None:
                episodes.append(read.episode)
        by_country[country] = dict(counts)
    return Screen(tuple(episodes), by_country)


def build_donor_bank(panel: Panel, partition: Partition, *,
                     start: str | int = DEVELOPMENT_START, min_intensity: float = 1e-8) -> tuple[Episode, ...]:
    """Admit only checked, eligible training histories, not forecast targets."""
    panel.require_checked_union()
    return screen_partition(panel, partition, side="train", start=start,
                            min_intensity=min_intensity).episodes
