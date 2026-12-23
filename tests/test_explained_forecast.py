"""Contributions calibrated on past outcomes, and trees whose forecast is an exact sum by group of inputs."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture()
def mods(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    import additive
    import calibrate

    yield calibrate, additive
    for name in ("calibrate", "additive", "tables", "common", "score"):
        sys.modules.pop(name, None)


def panel(slopes, noise=.1):
    rng = np.random.default_rng(0)
    unit, year = (q.ravel() for q in np.meshgrid(np.arange(20), np.arange(2005, 2016), indexing="ij"))
    phi = rng.normal(size=(len(unit), 3))
    return phi, phi @ np.array(slopes) + noise * rng.normal(size=len(unit)), unit, year


def test_slopes_recover_what_each_input_gave_and_never_change_its_sign(mods):
    phi, t, unit, _ = panel([1., .3, -.5])
    b = mods[0].slopes(phi, t, unit, 0., 0.)
    np.testing.assert_allclose(b[:2], [1., .3], atol=.05)
    assert b[2] == 0
    np.testing.assert_allclose(mods[0].slopes(phi, t, unit, 1e6, 1e6), 1, atol=.01)
    common = mods[0].slopes(phi, t, unit, 1e6, 0.)
    assert np.ptp(common) < .01 and common[0] < .9


def test_calibration_of_a_year_does_not_see_its_outcomes(mods):
    phi, t, unit, year = panel([1., .3, .1])
    due = year + 1  # last year in which the outcome is dated
    a = mods[0].roll(phi, t, unit, year, due, [2013])
    changed = np.where(due >= 2013, 99., t)
    b = mods[0].roll(phi, changed, unit, year, due, [2013])
    np.testing.assert_array_equal(a["by_input"][year == 2013], b["by_input"][year == 2013])
    assert np.isnan(a["by_input"][year != 2013]).all()


def test_additive_trees_split_exactly_by_group(mods):
    ad = mods[1]
    rng, cm = np.random.default_rng(0), ad.cm
    n, c = 400, len(cm.CHANNELS)
    x = rng.normal(size=(n, cm.L, c)).cumsum(1)
    y = (x[:, -1, 0] * x[:, -1, 2])[:, None] * np.ones(cm.H)
    d = {"x": x, "brk": np.zeros((n, cm.L), bool), "y": y, "country": np.arange(n) % 5, "region": np.arange(n) % 2, "end": 40 + np.arange(n) % 8, "names": list("abcde"), "regions": ["r", "s"]}
    tr, idx = np.arange(300), np.arange(300, 330)
    f, parts, base = ad.fit_explain(d, (tr, y[tr]), idx, np.arange(16))
    np.testing.assert_allclose(base + parts.sum(1), f, atol=1e-9)
    assert parts.shape == (30, len(cm.GROUPS), cm.H)
    # moving one group moves only its own part
    d2 = d | {"x": x.copy()}
    d2["x"][300:, :, cm.CHANNELS.index("emp15")] += 3
    f2, parts2, _ = ad.fit_explain(d2, (tr, y[tr]), idx, np.arange(16))
    k = list(cm.GROUPS).index("employment")
    np.testing.assert_allclose(np.delete(parts2, k, 1), np.delete(parts, k, 1), atol=1e-9)


def test_a_member_that_sees_only_the_total_adds_to_that_part_alone(mods, monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    import exact

    rng, cm = np.random.default_rng(0), mods[1].cm
    n, c = 60, len(cm.CHANNELS)
    d = {"x": rng.normal(size=(n, cm.L, c)), "brk": np.zeros((n, cm.L), bool), "y": rng.normal(size=(n, cm.H)), "country": np.arange(n) % 5, "region": np.arange(n) % 2, "end": 4 * 10 + np.arange(n) % 8, "names": list("abcde"), "regions": ["r", "s"]}
    back = {q: np.flatnonzero(d["end"][:40] % 4 == q)[:4] for q in range(4)}
    at, mix = exact.mixtures(d, np.arange(40, 60), back)
    rate_only = lambda z: z["x"][:, -1, :1] ** 2 + z["country"][:, None] * np.ones(cm.H)
    f, base = exact.split(rate_only(mix), 20)
    own = d["x"][40:, -1, 0] ** 2
    np.testing.assert_allclose(f[:, 0], own + d["country"][40:])
    past = np.array([(d["x"][back[q], -1, 0] ** 2).mean() for q in d["end"][40:] % 4])
    np.testing.assert_allclose((f - base)[:, 0], own - past)
    assert (d["end"][at] == mix["end"]).all()
    sys.modules.pop("exact", None)


def test_a_dropped_group_leaves_no_trace(mods):
    ad = mods[1]
    rng, cm = np.random.default_rng(0), ad.cm
    n = 400
    x = rng.normal(size=(n, cm.L, len(cm.CHANNELS))).cumsum(1)
    d = {"x": x, "brk": np.zeros((n, cm.L), bool), "y": x[:, -1, :1] * np.ones(cm.H), "country": np.arange(n) % 5, "region": np.arange(n) % 2, "end": 40 + np.arange(n) % 8, "names": list("abcde"), "regions": ["r", "s"]}
    tr = np.arange(300)
    _, parts, _ = ad.explain(ad.fit(d, (tr, d["y"][tr]), (0,)), d, np.arange(300, 330), np.arange(16))
    assert np.abs(parts[:, 0]).max() < 1e-12
    assert np.abs(ad.fit_explain(d, (tr, d["y"][tr]), np.arange(300, 330), np.arange(16))[1][:, 0]).max() > .1
