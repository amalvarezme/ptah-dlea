"""Read the pinned country-quarter snapshot without making it training-ready."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType

__provenance__ = {
    "revision": "research-concept-faithfulness-gated-temporal-prototype-learning-r05.md",
    "sections": ["1", "5.1"],
    "equations": ["1"],
    "invariants": [
        "panel_pin_and_fold_identity", "panel_rejects_invalid_keys_and_assignments",
        "refused_auxiliary_is_never_opened", "checked_union_verifies_bytes_and_includes_auxiliary_flag",
        "retrospective_override_does_not_admit_training",
        "override_requires_reviewed_binding_before_auxiliary_read",
        "retrospective_override_rejects_changed_bytes",
        "origin_evidence_refuses_unknown_late_and_revised_inputs",
    ],
}

SLUG = "oe1-ilostat-quarterly"
AUXILIARY_SLUG = "oe1-eurostat-breaks"
PANEL_FILE = ".papersmith/cache/oe1-r05/ilostat/panel.csv"
SPLITS_FILE = "datasets/oe1-ilostat-quarterly/splits.json"
AUXILIARY_FILE = "datasets/oe1-eurostat-breaks/breaks.csv"
STRATA = frozenset({"Europe", "Balkans", "Pacific Alliance", "Other Latin America"})
AUXILIARY_TABLES = frozenset({"lfsq_agaed", "lfsq_ugad", "lfsq_urgaed", "une_ltu_q"})
Key = tuple[str, int]


class PanelError(ValueError):
    """A data, permission or as-of condition needed by the caller failed."""


@dataclass(frozen=True)
class DatasetPin:
    """Binding supplied by the experiment; there is no guessed digest."""

    panel_sha256: str
    splits_sha256: str
    rows: int
    folds: int


PANEL_V01 = DatasetPin(
    "2068f33fb771239df052eda6776a2013aa29a6095ce3b965713bde74c74f5f50",
    "8d5c143f71e97918578d91d6ba92b7d5c4e9120f4f5aacb440bd1551b9900637",
    rows=2712,
    folds=28,
)


@dataclass(frozen=True)
class AuxiliaryPin:
    """A separately reviewed auxiliary snapshot and covered flag roster."""

    sha256: str
    countries: tuple[str, ...]


# OE1 v02: authorization for exactly one retrospective snapshot, not for
# overridden sources in general. Pin the scoped registry entry, not unrelated
# datasets, and the QC report naming the same CSV. See FG-TPL/Data-design.md.
EUROSTAT_V02 = AuxiliaryPin(
    "c81587ac83dad445ea77760563f5166d8cfc2ed28f0ec426639a4c913048000c",
    ("MKD", "MNE", "SRB"),
)
_REVIEWED_ENTRY = "ec5fea49044ad2721726d888908f5aecd01e57105d057ec538fbf3a1bfd31594"
_REVIEWED_QC = "bc8c417527b44f018cc1bd9d6eba59c7ec5f8be555b0e2333e7478d06b51b26d"
_RETROSPECTIVE_FILE = ".papersmith/cache/oe1-r05/eurostat/breaks.csv"


@dataclass(frozen=True)
class Observation:
    country: str
    stratum: str
    quarter: int
    survey: str
    unemployment: float | None


@dataclass(frozen=True)
class Panel:
    rows: Mapping[Key, Observation]
    folds: Mapping[str, int]
    strata: Mapping[str, str]
    break_keys: frozenset[Key]
    panel_sha256: str
    auxiliary_license: str
    auxiliary_sha256: str | None = None

    @property
    def countries(self) -> tuple[str, ...]:
        return tuple(sorted(self.folds))

    @property
    def status(self) -> str:
        if self.auxiliary_sha256 is None:
            return "provisional_ilostat_only"
        if self.auxiliary_license == "overridden":
            return "retrospective_break_union"
        return "checked_break_union"

    def require_checked_union(self) -> None:
        """This data prerequisite does not authorize any training run."""
        if self.auxiliary_license != "allowed" or self.auxiliary_sha256 is None:
            raise PanelError("A checked auxiliary break union is required before training")


def parse_quarter(value: str | int) -> int:
    """Canonical ordinal: four times the year plus zero-based quarter."""
    if type(value) is int and 4000 <= value < 40000:
        return value
    if isinstance(value, str):
        match = re.fullmatch(r"([1-9][0-9]{3})-?Q([1-4])", value)
        if match:
            return 4 * int(match[1]) + int(match[2]) - 1
    raise PanelError(f"Invalid quarterly period: {value!r}")


def _file(root: Path, relative: str) -> bytes:
    try:
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise PanelError(f"Not an approved file within the workspace: {relative}")
        return path.read_bytes()
    except OSError as exc:
        raise PanelError(f"Cannot read workspace file {relative}: {exc}") from exc


def _read_pin(root: Path, relative: str, digest: str) -> bytes:
    data = _file(root, relative)
    if hashlib.sha256(data).hexdigest() != digest:
        raise PanelError(f"SHA-256 digest mismatch: {relative}")
    return data


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise PanelError("Duplicate JSON keys in data preparation metadata")
    return obj


def _json(data: bytes):
    try:
        return json.loads(data, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError) as exc:
        raise PanelError(f"Invalid data preparation metadata: {exc}") from exc


def _entries(root: Path) -> dict:
    entries = _json(_file(root, "datasets/registry.json"))
    if not isinstance(entries, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("slug"), str) for item in entries
    ):
        raise PanelError("Invalid Smith dataset registry")
    by_slug = {item["slug"]: item for item in entries}
    if len(entries) != len(by_slug):
        raise PanelError("Duplicate slugs in Smith dataset registry")
    return by_slug


def _license(entry: object) -> str:
    if not isinstance(entry, dict) or entry.get("role") != "full":
        return "missing"
    source, license_ = entry.get("source"), entry.get("license")
    if not isinstance(source, dict) or source.get("kind") != "external" or not isinstance(license_, dict):
        return "missing"
    state = license_.get("decision")
    return state if state in ("allowed", "refused", "overridden") else "missing"


def _table(data: bytes, required: set[str]):
    try:
        text = data.decode("utf-8-sig")
        table = csv.DictReader(io.StringIO(text, newline=""), strict=True)
        names = table.fieldnames or []
        if not required <= set(names) or len(set(names)) != len(names):
            raise PanelError("Incomplete or ambiguous CSV header")
        for row in table:
            if None in row or any(value is None for value in row.values()):
                raise PanelError("Malformed CSV row")
            yield row
    except (UnicodeError, csv.Error) as exc:
        raise PanelError(f"Cannot parse registered CSV: {exc}") from exc


def _read_inventory(root: Path, pins: DatasetPin, entries: dict) -> Panel:
    primary = entries.get(SLUG)
    if _license(primary) != "allowed":
        raise PanelError("An allowed ILOSTAT source license is required")
    prep = primary.get("preparation")
    files = primary.get("files")
    if (not isinstance(prep, dict) or type(prep.get("version")) is not int
            or not isinstance(files, list) or PANEL_FILE not in files
            or (prep.get("version"), prep.get("sha256"), prep.get("splits"))
            != (1, pins.panel_sha256, SPLITS_FILE)):
        raise PanelError("Registry preparation does not match the pinned v01 source")

    rows, strata, flags = {}, {}, set()
    data = _read_pin(root, PANEL_FILE, pins.panel_sha256)
    required = {"country", "group", "quarter", "period", "source", "brk", "une15"}
    for r in _table(data, required):
        country, stratum = r["country"], r["group"]
        if not re.fullmatch(r"[A-Z]{3}", country) or stratum not in STRATA:
            raise PanelError("Unexpected country ID or geographic stratum")
        if strata.setdefault(country, stratum) != stratum:
            raise PanelError(f"Inconsistent geographic stratum for {country}")
        quarter = parse_quarter(r["period"])
        if r["quarter"] != str(quarter):
            raise PanelError(f"Numeric quarter disagrees with period for {country} {r['period']}")
        key = (country, quarter)
        if key in rows:
            raise PanelError(f"Duplicate country-quarter key: {key}")
        if not r["source"].strip() or r["brk"] not in ("0", "1"):
            raise PanelError(f"Missing survey identity or ambiguous break record: {key}")
        try:
            value = float(r["une15"]) if r["une15"].strip() else None
        except ValueError as exc:
            raise PanelError(f"Invalid unemployment rate at {key}") from exc
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 100):
            raise PanelError(f"Invalid unemployment rate at {key}")
        rows[key] = Observation(country, stratum, quarter, r["source"], value)
        if r["brk"] == "1":
            flags.add(key)
    if len(rows) != pins.rows or len(strata) != pins.folds:
        raise PanelError("Unexpected panel row or country count")

    split = _json(_read_pin(root, SPLITS_FILE, pins.splits_sha256))
    expected = {"slug": SLUG, "version": 1, "file": PANEL_FILE, "sha256": pins.panel_sha256,
                "label": "group", "group": "country", "folds": pins.folds, "seed": 1701}
    if not isinstance(split, dict) or any(split.get(name) != value for name, value in expected.items()):
        raise PanelError("The country folds are not the registered geographic preparation")
    folds = split.get("assignment")
    if (not isinstance(folds, dict) or set(folds) != set(strata)
            or any(type(fold) is not int for fold in folds.values())
            or set(folds.values()) != set(range(pins.folds))):
        raise PanelError("Each fold must hold exactly one country from the pinned roster")
    return Panel(MappingProxyType(rows), MappingProxyType(folds), MappingProxyType(strata),
                 frozenset(flags), pins.panel_sha256, _license(entries.get(AUXILIARY_SLUG)))


def load_inventory(workspace: Path | str, *, pins: DatasetPin = PANEL_V01) -> Panel:
    """Read ILOSTAT only; no auxiliary data or release timestamps are inferred."""
    root = Path(workspace).resolve()
    return _read_inventory(root, pins, _entries(root))


def _auxiliary_path(root: Path, entry: dict | None, auxiliary: AuxiliaryPin,
                    pins: DatasetPin) -> str:
    decision = _license(entry)
    if decision == "overridden":
        canonical = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()
        if (pins != PANEL_V01 or auxiliary != EUROSTAT_V02
                or hashlib.sha256(canonical).hexdigest() != _REVIEWED_ENTRY):
            raise PanelError("Eurostat license does not match the reviewed override")
        _read_pin(root, "datasets/oe1-eurostat-breaks/qc.json", _REVIEWED_QC)
        return _RETROSPECTIVE_FILE
    if decision != "allowed":
        raise PanelError("An allowed Eurostat source license is required")
    files = entry.get("files")
    if not isinstance(files, list) or AUXILIARY_FILE not in files:
        raise PanelError("No registered Eurostat break snapshot")
    return AUXILIARY_FILE


def load_checked_panel(workspace: Path | str, *, auxiliary: AuxiliaryPin,
                       pins: DatasetPin = PANEL_V01) -> Panel:
    """Load registered flags. EUROSTAT_V02 under the override is retrospective only."""
    root = Path(workspace).resolve()
    entries = _entries(root)
    path = _auxiliary_path(root, entries.get(AUXILIARY_SLUG), auxiliary, pins)
    panel = _read_inventory(root, pins, entries)
    covered = set(auxiliary.countries)
    if not covered or len(covered) != len(auxiliary.countries) or not covered <= set(panel.countries):
        raise PanelError("The reviewed auxiliary roster does not match the panel")
    flags, visited = set(), set()
    for row in _table(_read_pin(root, path, auxiliary.sha256),
                      {"country", "freq", "provider", "dataset", "period"}):
        if row["provider"] != "eurostat" or row["freq"] != "Q":
            continue
        country = row["country"]
        if country not in covered or row["dataset"] not in AUXILIARY_TABLES:
            raise PanelError("Unreviewed auxiliary country or table")
        flags.add((country, parse_quarter(row["period"])))
        visited.add(country)
    if visited != covered:
        raise PanelError("Auxiliary flag roster differs from its reviewed binding")
    return replace(panel, break_keys=panel.break_keys | flags, auxiliary_sha256=auxiliary.sha256)


@dataclass(frozen=True)
class Release:
    """One archival input observation; issued outside the retrospective CSV."""

    identifier: str
    published_at: datetime
    vintage: str
    survey: str
    unemployment: float


def require_origin_inputs(panel: Panel, keys: Iterable[Key], issue_at: datetime,
                          evidence: Mapping[Key, Release]) -> tuple[str, ...]:
    """Require exact matching first-release records known no later than issue."""
    if issue_at.utcoffset() is None:
        raise PanelError("A timezone-aware issue timestamp is required")
    keys = tuple(keys)
    if not keys or len(set(keys)) != len(keys):
        raise PanelError("Origin input keys must be nonempty and unique")
    identities = []
    for key in keys:
        row, release = panel.rows.get(key), evidence.get(key)
        if row is None or row.unemployment is None or release is None or not release.identifier.strip():
            raise PanelError(f"Missing input or unknown vintage for {key}")
        if release.vintage == "revised":
            raise PanelError(f"A revised vintage cannot certify origin input {key}")
        if release.vintage != "first" or release.published_at.utcoffset() is None:
            raise PanelError(f"Unknown vintage or publication time for {key}")
        if release.published_at > issue_at:
            raise PanelError(f"Rejected post-issue release for {key}")
        next_year, next_season = divmod(row.quarter + 1, 4)
        if release.published_at < datetime(next_year, 1 + 3 * next_season, 1, tzinfo=timezone.utc):
            raise PanelError(f"Quarter was not complete at the stated release for {key}")
        if release.survey != row.survey or release.unemployment != row.unemployment:
            raise PanelError(f"Archived release does not bind the input bytes for {key}")
        identities.append(release.identifier)
    return tuple(identities)
