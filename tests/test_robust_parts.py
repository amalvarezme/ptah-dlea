"""Other origins, replacements and quarters for the exact parts (rule L81)."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture()
def rb(monkeypatch):
    before = set(sys.modules)
    monkeypatch.syspath_prepend(str(HERE))
    import robust

    yield robust
    for name in set(sys.modules) - before:
        if str(HERE) in str(getattr(sys.modules[name], "__file__", "")):
            sys.modules.pop(name)


@pytest.fixture()
def d(rb):
    if not (rb.cm.CACHE / "ilostat/panel.csv").exists():
        pytest.skip("panel not available")
    d = rb.cm.load()
    return d | {"atoms": rb.qu.atoms(d["x"])}


def forecast(z):
    """Any function of the windows, with products between inputs."""
    import quarters

    last, move, _ = quarters.atoms(z["x"])
    a = np.nan_to_num(last)
    return np.repeat((a[:, 0] * move[:, 3:, 6].sum(1) + np.tanh(a[:, 7]) * a[:, 1] + move[:, :3, 0].sum(1))[:, None], 4, 1)


def test_parts_add_up_and_the_stored_sample_equals_quarters(rb, d):
    seen = {}
    for name, idx, fill in rb.readings(d, 2012):
        phi, base, full = rb.parts(forecast, d, idx[0], fill(idx[0]))
        assert np.allclose(base + phi.sum((0, 1)), full), name
        seen[name] = phi
        if name == "stored":
            assert np.allclose(phi, rb.qu.owen(forecast, d, idx[:1], rb.sh.background(d, 2012), rb.PIECES)[0])
    assert set(seen) == {"stored", *rb.DRAWS, "near", "own", *rb.QUARTERS}


def test_every_replacement_comes_from_known_origins_of_the_right_quarter(rb, d):
    on = rb.masks(0).reshape(-1, rb.qu.A, len(rb.qu.OWNER))
    for name, idx, fill in rb.readings(d, 2015):
        src = fill(idx[0])(on)
        assert (d["end"][src] < 4 * 2015).all() and (d["end"][src] % 4 == d["end"][idx[0]] % 4).all(), name
        if name == "own":
            assert (d["country"][src] == d["country"][idx[0]]).all()


def test_near_keeps_the_closest_origins(rb, d):
    known, i = rb.past(d, 2015, 2), rb.sh.cases(d, 2015)[0]
    on = np.zeros((2, rb.qu.A, len(rb.qu.OWNER)), bool)
    on[1, 0, 0] = True
    got = rb.nearest(d, i, known, on, 16, known[:16])
    level = d["atoms"][0][:, 0]
    assert (got[0] == known[:16]).all()
    assert np.isclose(np.abs(level[got[1]] - level[i]).max(), np.sort(np.abs(level[known] - level[i]))[15])


def test_season_leaves_the_mean_of_each_economy(rb):
    import robust_read as rr

    unit, quarter = np.repeat([0, 1], 8), np.tile(np.arange(4), 4)
    x = unit * 5.0 + np.array([1, -1, 2, 0])[quarter] * (1 + unit) + np.repeat(np.arange(4), 4)
    y = rr.seasonless(x, unit, quarter)
    for u in (0, 1):
        assert np.isclose(y[unit == u].mean(), x[unit == u].mean())
        assert np.allclose([y[(unit == u) & (quarter == q)].mean() for q in range(4)], x[unit == u].mean())


def test_joint_slopes_separate_level_and_change(rb):
    import robust_read as rr

    rng = np.random.default_rng(0)
    level = rng.normal(size=400)
    change = .6 * level + rng.normal(size=400)
    t = np.column_stack([-.5 * level + .2 * change] * 4)
    got = rr.joint(level, change, t, np.repeat(np.arange(20), 20), np.tile(np.arange(20), 20))
    assert np.allclose(got["level"]["value"], -.5 * level.std()) and np.allclose(got["last year"]["value"], .2 * change.std())
    assert [rr.V[j] for j in rr.RATES] == ["total", "youth", "education"]


def test_slopes_within_economies_keep_the_unit_of_the_panel(rb):
    import robust_read as rr

    rng, co = np.random.default_rng(1), np.repeat(np.arange(20), 20)
    level = 3 * rng.normal(size=20)[co] + rng.normal(size=400)
    change = rng.normal(size=400)
    t = np.column_stack([-.5 * level + .2 * change + 7 * rng.normal(size=20)[co]] * 4)
    got = rr.inner(level, change, t, co, np.tile(np.arange(20), 20))
    assert got["level"]["deviation within over panel"] < .6
    assert np.allclose(got["level"]["value"], -.5 * level.std()) and np.allclose(got["last year"]["value"], .2 * change.std())
