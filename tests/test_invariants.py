"""E0 contract checks over fictional country-quarter records only."""

import csv
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pytest

from FG_TPL import panel as panels
from FG_TPL.panel import (
    AUXILIARY_FILE, PANEL_FILE, SPLITS_FILE, AuxiliaryPin, DatasetPin, PanelError,
    Release, load_checked_panel, load_inventory, parse_quarter, require_origin_inputs,
)
from FG_TPL.windows import (
    build_donor_bank, make_partition, normalize, regular_starts, screen_history,
    screen_partition, shock_starts,
)


def _json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(start="2017Q1", count=32):
    q = parse_quarter(start)
    return [
        {"country": country, "group": region, "quarter": t, "period": f"{t // 4}Q{t % 4 + 1}",
         "source": "survey-A", "brk": 0, "une15": 6 + k / 10 + (t % 4) / 2 + max(0, k - 7) * 0.02}
        for country, region in (("AAA", "Europe"), ("BBB", "Balkans"))
        for k, t in enumerate(range(q, q + count))
    ]


def _workspace(root, rows, auxiliary_license="refused", assignment=None, auxiliary_period="2018-Q4"):
    r = root / PANEL_FILE
    r.parent.mkdir(parents=True, exist_ok=True)
    with r.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    panel_sha = hashlib.sha256(r.read_bytes()).hexdigest()
    folds = {"slug": "oe1-ilostat-quarterly", "version": 1, "file": PANEL_FILE, "sha256": panel_sha,
             "label": "group", "group": "country", "folds": 2, "seed": 1701,
             "assignment": {"AAA": 0, "BBB": 1} if assignment is None else assignment}
    split_sha = _json(root / SPLITS_FILE, folds)
    aux = root / AUXILIARY_FILE
    aux.parent.mkdir(parents=True, exist_ok=True)
    aux.write_text(f"country,freq,provider,dataset,period\nAAA,Q,eurostat,lfsq_urgaed,{auxiliary_period}\n",
                   encoding="utf-8")
    aux_sha = hashlib.sha256(aux.read_bytes()).hexdigest()
    _json(root / "datasets/registry.json", [
        {"slug": "oe1-ilostat-quarterly", "role": "full", "source": {"kind": "external"},
         "files": [PANEL_FILE], "license": {"decision": "allowed"},
         "preparation": {"version": 1, "sha256": panel_sha, "splits": SPLITS_FILE}},
        {"slug": "oe1-eurostat-breaks", "role": "full", "source": {"kind": "external"},
         "files": [AUXILIARY_FILE], "license": {"decision": auxiliary_license}},
    ])
    return DatasetPin(panel_sha, split_sha, rows=len(rows), folds=2), AuxiliaryPin(aux_sha, ("AAA",))


def test_panel_pin_and_fold_identity(tmp_path):
    pins, _ = _workspace(tmp_path, _rows())
    panel = load_inventory(tmp_path, pins=pins)
    assert panel.status == "provisional_ilostat_only"
    assert dict(panel.folds) == {"AAA": 0, "BBB": 1}
    assert panel.rows[("AAA", parse_quarter("2017Q1"))].stratum == "Europe"
    assert set(panel.countries) == {"AAA", "BBB"}
    path = tmp_path / PANEL_FILE
    with path.open("ab") as stream:
        stream.write(b"\n")
    assert hashlib.sha256(path.read_bytes()).hexdigest() != pins.panel_sha256
    with pytest.raises(PanelError, match="digest"):
        load_inventory(tmp_path, pins=pins)
    pins, _ = _workspace(tmp_path, _rows())
    folds = tmp_path / SPLITS_FILE
    folds.write_bytes(folds.read_bytes() + b" ")
    assert hashlib.sha256(folds.read_bytes()).hexdigest() != pins.splits_sha256
    with pytest.raises(PanelError, match="digest"):
        load_inventory(tmp_path, pins=pins)


@pytest.mark.parametrize("mutation,pattern", [
    ("duplicates", "Duplicate"),
    ("period", "quarter"),
    ("fold", "one country"),
])
def test_panel_rejects_invalid_keys_and_assignments(tmp_path, mutation, pattern):
    rows = _rows()
    assignment = None
    if mutation == "duplicates":
        rows.append(rows[0].copy())
    if mutation == "period":
        rows[0]["period"] = "2017Q2"
    if mutation == "fold":
        assignment = {"AAA": 0, "BBB": 0}
    pins, _ = _workspace(tmp_path, rows, assignment=assignment)
    with pytest.raises(PanelError, match=pattern):
        load_inventory(tmp_path, pins=pins)


def test_refused_auxiliary_is_never_opened(tmp_path):
    pins, aux = _workspace(tmp_path, _rows())
    (tmp_path / AUXILIARY_FILE).unlink()
    panel = load_inventory(tmp_path, pins=pins)
    assert panel.auxiliary_license == "refused"
    with pytest.raises(PanelError, match="license"):
        load_checked_panel(tmp_path, pins=pins, auxiliary=aux)
    split = make_partition(panel, "loeo", 4, holdout=0)
    with pytest.raises(PanelError, match="break union"):
        build_donor_bank(panel, split)


def test_checked_union_verifies_bytes_and_includes_auxiliary_flag(tmp_path):
    pins, aux = _workspace(tmp_path, _rows(), auxiliary_license="allowed")
    panel = load_checked_panel(tmp_path, pins=pins, auxiliary=aux)
    assert panel.status == "checked_break_union"
    assert ("AAA", parse_quarter("2018Q4")) in panel.break_keys
    assert screen_history(panel, "AAA", "2019Q1", 4).reason == "break"
    path = tmp_path / AUXILIARY_FILE
    path.write_text(path.read_text().replace("2018-Q4", "2018-Q3"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() != aux.sha256
    with pytest.raises(PanelError, match="digest"):
        load_checked_panel(tmp_path, pins=pins, auxiliary=aux)


@pytest.fixture
def reviewed_lookup(tmp_path, monkeypatch):
    """Pin a fictional local preparation without shipping any Eurostat rows."""
    pins, aux = _workspace(tmp_path, _rows(), auxiliary_license="overridden")
    path = tmp_path / ".papersmith/cache/oe1-r05/eurostat/breaks.csv"
    path.parent.mkdir(parents=True)
    (tmp_path / AUXILIARY_FILE).rename(path)
    registry = tmp_path / "datasets/registry.json"
    entries = json.loads(registry.read_text())
    entry = entries[1]
    entry["license"]["override"] = "Retrospective preparation only"
    entry["files"] = [path.relative_to(tmp_path).as_posix()]
    entry["qc"] = {"status": "warn", "report": "datasets/oe1-eurostat-breaks/qc.json"}
    _json(registry, entries)
    qc = tmp_path / entry["qc"]["report"]
    qc_digest = _json(qc, {"sha256": aux.sha256, "status": "warn"})
    canonical = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()
    monkeypatch.setattr(panels, "PANEL_V01", pins)
    monkeypatch.setattr(panels, "EUROSTAT_V02", aux)
    monkeypatch.setattr(panels, "_REVIEWED_ENTRY", hashlib.sha256(canonical).hexdigest())
    monkeypatch.setattr(panels, "_REVIEWED_QC", qc_digest)
    return pins, aux, registry, qc, path


def test_retrospective_override_does_not_admit_training(tmp_path, reviewed_lookup):
    pins, aux, _, _, _ = reviewed_lookup
    inventory = load_inventory(tmp_path, pins=pins)
    assert inventory.auxiliary_sha256 is None
    assert inventory.status == "provisional_ilostat_only"
    panel = load_checked_panel(tmp_path, pins=pins, auxiliary=aux)
    assert panel.status == "retrospective_break_union"
    assert panel.auxiliary_license == "overridden"
    assert panel.auxiliary_sha256 == aux.sha256
    assert panel.break_keys == inventory.break_keys | {("AAA", parse_quarter("2018Q4"))}
    assert screen_history(panel, "AAA", "2019Q1", 4).reason == "break"
    with pytest.raises(PanelError, match="break union"):
        build_donor_bank(panel, make_partition(panel, "loeo", 4, holdout=0))


@pytest.mark.parametrize("change", ["scope", "source", "file", "roster", "digest", "panel", "qc"])
def test_override_requires_reviewed_binding_before_auxiliary_read(tmp_path, reviewed_lookup, change):
    pins, aux, registry, qc, path = reviewed_lookup
    entries = json.loads(registry.read_text())
    entry = entries[1]
    if change == "scope":
        entry["license"]["override"] = "Different exception"
    elif change == "source":
        entry["source"]["url"] = "https://example.invalid/"
    elif change == "file":
        entry["files"] = [AUXILIARY_FILE]
    elif change == "roster":
        aux = AuxiliaryPin(aux.sha256, ("BBB",))
    elif change == "digest":
        aux = AuxiliaryPin("0" * 64, aux.countries)
    elif change == "panel":
        pins = DatasetPin(pins.panel_sha256, pins.splits_sha256, pins.rows, 3)
    elif change == "qc":
        _json(qc, {"sha256": aux.sha256, "status": "fail"})
    _json(registry, entries)
    path.unlink()
    with pytest.raises(PanelError, match="reviewed override|digest mismatch: datasets/.*/qc.json"):
        load_checked_panel(tmp_path, pins=pins, auxiliary=aux)


def test_retrospective_override_rejects_changed_bytes(tmp_path, reviewed_lookup):
    pins, aux, _, _, path = reviewed_lookup
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(PanelError, match="digest mismatch: .*breaks.csv"):
        load_checked_panel(tmp_path, pins=pins, auxiliary=aux)


def test_origin_evidence_refuses_unknown_late_and_revised_inputs(tmp_path):
    pins, _ = _workspace(tmp_path, _rows())
    panel = load_inventory(tmp_path, pins=pins)
    key = ("AAA", parse_quarter("2017Q1"))
    issue = datetime(2017, 6, 30, 12, tzinfo=timezone.utc)
    first = Release("release-1", datetime(2017, 4, 3, tzinfo=timezone.utc),
                    "first", "survey-A", 6.0)
    assert require_origin_inputs(panel, (key,), issue, {key: first}) == ("release-1",)
    with pytest.raises(PanelError, match="unknown vintage"):
        require_origin_inputs(panel, (key,), issue, {})
    late = Release("release-2", datetime(2017, 7, 1, tzinfo=timezone.utc),
                   "first", "survey-A", 6.0)
    with pytest.raises(PanelError, match="post-issue"):
        require_origin_inputs(panel, (key,), issue, {key: late})
    revised = Release("revision-2", first.published_at, "revised", "survey-A", 6.0)
    with pytest.raises(PanelError, match="revised"):
        require_origin_inputs(panel, (key,), issue, {key: revised})
    premature = Release("premature", datetime(2017, 3, 20, tzinfo=timezone.utc),
                        "first", "survey-A", 6.0)
    with pytest.raises(PanelError, match="not complete"):
        require_origin_inputs(panel, (key,), issue, {key: premature})


def test_visible_shape_does_not_leak_hidden_values():
    x = np.array([[4.0, 7.0, np.nan, 9.0], [4.0, 4.0, 999.0, 4.0]])
    mask = np.array([True, True, False, True])
    z, mean, scale = normalize(x, mask, floor=1e-6)
    changed = x.copy()
    changed[:, 2] = [-999, -444]
    np.testing.assert_allclose(z, normalize(changed, mask, floor=1e-6)[0])
    np.testing.assert_allclose(mean, [20 / 3, 4])
    np.testing.assert_allclose(scale, [np.linalg.norm(x[0, mask] - mean[0]), 1e-6])
    assert not z[:, 2].any()
    with pytest.raises(ValueError, match="flat"):
        normalize(np.ones(4))
    with pytest.raises(ValueError, match="visible"):
        normalize(np.ones(4), [False] * 4)


def test_regular_and_shock_windows_are_distinct():
    starts = regular_starts("2000Q1", "2022Q4", 4)
    assert len(starts) == 23
    assert np.all(np.diff(starts) == 4)
    assert starts[-1] + 3 == parse_quarter("2022Q4")
    assert len(shock_starts(4)) == 4
    assert shock_starts(8) == (parse_quarter("2020Q2"),)


def test_geographic_and_calendar_embargoes_include_seasonal_rows(tmp_path):
    pins, aux = _workspace(tmp_path, _rows(), auxiliary_license="allowed")
    panel = load_checked_panel(tmp_path, pins=pins, auxiliary=aux)
    country = make_partition(panel, "loeo", 4, holdout=0)
    group = make_partition(panel, "logo", 4, holdout="Balkans")
    assert country.evaluate == ("AAA",) and country.train == ("BBB",)
    assert group.evaluate == ("BBB",) and group.train == ("AAA",)
    bank = build_donor_bank(panel, country, start="2017Q1")
    assert bank and {item.country for item in bank} == {"BBB"}
    forward = make_partition(panel, "forward", 4, train_end="2022Q4",
                             evaluation=("2023Q1", "2024Q4"))
    held = screen_history(panel, "BBB", "2021Q1", 4, partition=forward, side="train")
    assert held.reason == "reserved_overlap"
    shock = make_partition(panel, "shock", 4)
    held = screen_history(panel, "BBB", "2022Q1", 4, partition=shock, side="train")
    assert held.reason == "reserved_overlap"
    scored = screen_history(panel, "BBB", "2020Q3", 4, partition=shock, side="evaluate")
    assert scored.episode is not None
    assert max(scored.episode.season_quarters) < parse_quarter("2020Q2")
    assert min(scored.episode.season_quarters) == parse_quarter("2018Q2")
    coverage = screen_partition(panel, country, side="evaluate", start="2022Q4")
    assert coverage.by_country == {"AAA": {"eligible": 0}}


@pytest.mark.parametrize("cause,reason", [
    ("gap", "missing_quarter"), ("break", "break"), ("source", "survey_change"),
    ("flat", "near_flat"),
])
def test_history_rejects_invalid_episodes(tmp_path, cause, reason):
    rows = _rows()
    first = parse_quarter("2019Q1")
    selected = [r for r in rows if r["country"] == "AAA" and r["quarter"] == first][0]
    if cause == "gap":
        rows.remove(selected)
    if cause == "break":
        selected["brk"] = 1
    if cause == "source":
        selected["source"] = "survey-B"
    if cause == "flat":
        for r in rows:
            if r["country"] == "AAA":
                r["une15"] = 6.0
    pins, _ = _workspace(tmp_path, rows)
    panel = load_inventory(tmp_path, pins=pins)
    screen = screen_history(panel, "AAA", "2019Q1", 4)
    assert screen.episode is None and screen.reason == reason


def test_seasonal_profile_uses_only_available_past_window(tmp_path):
    rows = _rows()
    pins, _ = _workspace(tmp_path, rows)
    panel = load_inventory(tmp_path, pins=pins)
    episode = screen_history(panel, "BBB", "2019Q1", 4).episode
    assert episode is not None
    np.testing.assert_allclose(episode.season_profile, [-0.9, -0.3, 0.3, 0.9], atol=1e-12)
    assert episode.season_quarters == tuple(range(parse_quarter("2017Q1"), parse_quarter("2019Q1")))
    for row in rows:
        if row["quarter"] >= parse_quarter("2020Q1"):
            row["une15"] = 99
    pins, _ = _workspace(tmp_path, rows)
    rerun = screen_history(load_inventory(tmp_path, pins=pins), "BBB", "2019Q1", 4).episode
    np.testing.assert_array_equal(rerun.values, episode.values)
