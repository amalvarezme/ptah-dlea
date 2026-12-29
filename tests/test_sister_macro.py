"""GDP and consumer price growth in the pipeline of the sister repository, on a synthetic panel.  The sister modules are read, never written."""
import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def sm():
    sys.path.insert(0, str(FOLDER))
    import sister_macro
    yield sister_macro
    sys.path.remove(str(FOLDER))


@pytest.fixture(scope="module")
def ns(sm):
    if not sm.SISTER.exists():
        pytest.skip("needs the sister repository")
    return sm.modules(sm.SISTER, 2024)[0]


@pytest.fixture
def panel(ns, monkeypatch):
    """Two economies, 20 quarters from 2018; every frozen series is the quarter index, so windows are easy to read."""
    m = ns.m
    names = list(m.COUNTRY)[:2]
    rows = {(c, q): dict({f: float(q) for f in m.RATES + m.STRUCTURE + m.FLOWS}, brk=0) for c in names for q in range(4 * 2018, 4 * 2023)}
    monkeypatch.setattr(m, "load", lambda: {k: dict(v) for k, v in rows.items()})
    return names


def growth(names):
    """gdp = quarter + 0.5, cpi = -quarter; one quarter of gdp is missing, and there is a later quarter that no window may show."""
    q = range(4 * 2018, 4 * 2025)
    out = {"gdp": {(c, t): t + .5 for c in names for t in q}, "cpi": {(c, t): -float(t) for c in names for t in q}}
    del out["gdp"][names[0], 4 * 2019]
    return out


def samples(ns):
    m = ns.m
    return m.samples(m.load(), m.RATES + m.STRUCTURE + m.FLOWS)


def test_each_channel_carries_its_own_quarter_and_nothing_after_the_origin(sm, ns, panel):
    g = len(ns.ph.FEATURES)
    with sm.channel(ns, growth(panel)):
        d = samples(ns)
        assert ns.ph.FEATURES[g:] == ("gdp", "cpi") and d["x"].shape[2] == g + 2 + 3
    for i, (c, o) in enumerate(d["keys"]):
        for t, q in enumerate(range(o - ns.m.L + 1, o + 1)):
            if (c, q) != (panel[0], 4 * 2019) and q >= 4 * 2018:
                assert d["x"][i, t, g] == q + .5 and d["x"][i, t, g + 1] == -q
        assert np.nanmax(d["x"][i, :, g]) <= o + .5


def test_missing_values_stay_missing_and_are_masked(sm, ns, panel):
    g = len(ns.ph.FEATURES)
    with sm.channel(ns, growth(panel)):
        d = samples(ns)
        i = d["keys"].index((panel[0], 4 * 2019))
        assert np.isnan(d["x"][i, -1, g]) and d["x"][i, -1, g + 1] == -4 * 2019
        z = ns.m.design(d, np.array([i]), ns.m.fit_stats(d, np.arange(len(d["y"]))))[0]
        n = d["x"].shape[2]
        assert z[0, -1, g] == 0 and z[0, -1, n + g] == 0 and z[0, -1, n + g + 1] == 1


def test_a_quarter_without_survey_keeps_gdp_and_prices_and_nothing_else(sm, ns, panel):
    """The panel has no row for such a quarter: its labor series and flags stay missing, and the two growths are read."""
    m, g, gap = ns.m, len(ns.ph.FEATURES), 4 * 2020
    whole = m.load()
    m.load = lambda: {k: dict(v) for k, v in whole.items() if k != (panel[0], gap)}
    plain = samples(ns)
    with sm.channel(ns, growth(panel)):
        d = samples(ns)
    assert d["keys"] == plain["keys"] and (panel[0], gap) not in d["keys"] and np.array_equal(d["y"], plain["y"], equal_nan=True)
    i, t = d["keys"].index((panel[0], gap + 2)), m.L - 3
    assert d["x"][i, t, g] == gap + .5 and d["x"][i, t, g + 1] == -gap
    assert np.array_equal(np.delete(d["x"], (g, g + 1), 2), plain["x"], equal_nan=True) and np.isnan(d["x"][i, t, :g]).all() and np.isnan(d["x"][i, t, -3:]).all()


def test_the_regime_flags_keep_the_last_three_columns(sm, ns, panel):
    plain = samples(ns)["x"]
    with sm.channel(ns, growth(panel)):
        x = samples(ns)["x"]
    assert np.array_equal(x[:, :, -3:], plain[:, :, -3:], equal_nan=True) and np.array_equal(x[:, :, :-5], plain[:, :, :-3], equal_nan=True)


def test_one_new_group_holds_both_series_and_every_name_is_restored(sm, ns, panel):
    saved = ns.m.load, ns.m.samples, ns.ph.FEATURES, ns.ph.GROUPS, ns.ph.NAMES
    with sm.channel(ns, growth(panel)):
        assert ns.ph.GROUPS["output and prices"] == ("gdp", "cpi") and ns.ph.NAMES == [*saved[4], "output and prices"]
    assert (ns.m.load, ns.m.samples, ns.ph.FEATURES, ns.ph.GROUPS, ns.ph.NAMES) == saved
    with pytest.raises(KeyError), sm.channel(ns, growth(panel)):
        raise KeyError
    assert (ns.m.load, ns.m.samples, ns.ph.FEATURES, ns.ph.GROUPS, ns.ph.NAMES) == saved


def test_without_series_nothing_changes(sm, ns, panel):
    saved = ns.m.load, ns.m.samples, ns.ph.FEATURES, ns.ph.GROUPS, ns.ph.NAMES
    with sm.channel(ns, None):
        assert (ns.m.load, ns.m.samples, ns.ph.FEATURES, ns.ph.GROUPS, ns.ph.NAMES) == saved


def test_local_linear_reads_both_series(sm, ns, panel):
    rng = np.random.default_rng(0)
    with sm.channel(ns, growth(panel)):
        d = samples(ns)
        d["x"][:, :, :-3] = rng.normal(size=d["x"][:, :, :-3].shape)
        d["y"] = rng.normal(size=d["y"].shape)
        tr = ev = np.arange(len(d["y"]))
        g, out = len(ns.ph.FEATURES) - 2, sm.local_linear(ns.m, d, tr, ev)
        for k in (g, g + 1):
            x = d["x"].copy()
            x[:, -1, k] += 1
            moved = sm.local_linear(ns.m, d | {"x": x}, tr, ev)
            assert np.abs(moved - out).max() > 1e-6


def test_the_further_series_join_the_groups_of_our_layout(sm, ns, panel):
    group = {"growth_ahead": sm.GROUP, "sentiment": sm.GROUP, "vacancies": "labour-market flows"} | dict.fromkeys(("protection", "union", "self_employed"), "education composition")
    s = growth(panel) | {n: {(c, t): float(t) for c in panel for t in range(4 * 2018, 4 * 2023)} for n in sm.FURTHER}
    g, saved = len(ns.ph.FEATURES), dict(ns.ph.GROUPS)
    with sm.channel(ns, s):
        d = samples(ns)
        assert ns.ph.FEATURES[g:] == sm.ADDED and d["x"].shape[2] == g + 8 + 3 and ns.ph.NAMES == [*saved, sm.GROUP]
        for n in sm.FURTHER:
            assert n in ns.ph.GROUPS[group[n]]
            assert d["x"][0, -1, ns.ph.FEATURES.index(n)] == d["keys"][0][1]
    assert ns.ph.GROUPS == saved


def test_the_series_are_those_of_our_panel(sm):
    if not sm.PANEL.exists():
        pytest.skip("needs the panel")
    s = sm.series()
    assert tuple(s) == sm.ADDED and len(s["gdp"]) > 1000 and all(np.isfinite(v) for v in s["cpi"].values())


def test_the_first_version_is_never_a_place_to_write(sm):
    assert sm.CACHE.resolve() != sm.FIRST.resolve()
    with pytest.raises(AssertionError):
        sm.save(sm.FIRST / "x.npz", a=np.zeros(1))


def test_the_refitted_forecasts_replace_the_stored_ones_at_the_same_cells(sm):
    import psanh

    nan, keys = float("nan"), ["AUT|8091", "BEL|8092"]
    old = {"path": {}, "one quarter": {}, "development": {}}
    for m in (*psanh.REFITTED, "SARIMA"):
        old["path"][m] = {keys[0]: [1.] * 4}
        old["one quarter"][m] = {k: 1. for k in keys}
        old["development"][m] = {keys[1]: [1., None, nan, 1.]}
    del old["development"]["Local linear"]
    new = {m: {k: np.array([5., 6., 7., 8.]) for k in keys} for m in psanh.REFITTED}
    out = psanh.replaced(old, new)
    for m in psanh.REFITTED:
        assert out["path"][m] == {keys[0]: [5., 6., 7., 8.]} and out["one quarter"][m] == {k: 5. for k in keys}
    got = out["development"]["PSANH"][keys[1]]
    assert got[0] == 5. and got[1] is None and np.isnan(got[2]) and got[3] == 8.
    assert "Local linear" not in out["development"]
    assert out["path"]["SARIMA"] == old["path"]["SARIMA"] and out["one quarter"]["SARIMA"] == old["one quarter"]["SARIMA"]
    with pytest.raises(AssertionError):
        psanh.replaced(old, new | {"PSANH": {k: np.full(4, nan) for k in keys}})


def test_the_parts_by_group_are_written_once_the_three_years_are_there(sm, tmp_path, monkeypatch):
    import adopted

    monkeypatch.setattr(adopted, "STORE", tmp_path)
    monkeypatch.setattr(adopted, "PARTS", tmp_path / "wide" / "psanh-parts.npz")
    for k, year in enumerate(adopted.TRACED):
        adopted.traced()
        assert not adopted.PARTS.exists()
        np.savez(tmp_path / f"model-{year}.npz", economy=np.array(["AUT"]), end=np.array([4 * year]), groups=np.array(["a", "output and prices"]), phi=np.full((1, 2, 4), float(k)))
    adopted.traced()
    z = np.load(adopted.PARTS)
    assert z["key"].tolist() == [f"AUT|{4 * y}" for y in adopted.TRACED] and z["phi"].shape == (3, 2, 4) and z["groups"].tolist() == ["a", "output and prices"]
