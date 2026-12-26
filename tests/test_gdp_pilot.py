import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def gdp():
    sys.path.insert(0, str(FOLDER))
    pytest.importorskip("pandas")
    import gdp
    yield gdp
    sys.path.remove(str(FOLDER))


def test_growth_needs_the_quarter_of_the_year_before(gdp):
    got = gdp.growth({0: 100.0, 1: 50.0, 4: 110.0, 9: 1.0})
    assert list(got) == [4] and got[4] == pytest.approx(100 * np.log(1.1))


def test_the_channel_is_aligned_and_can_come_late_or_from_another_economy(gdp):
    d = {"x": np.zeros((2, 8, 8)), "country": np.array([0, 1]), "end": np.array([20, 20]), "names": ["AAA", "BBB"]}
    s = {"AAA": {q: float(q) for q in range(30)}}
    now, late, other = gdp.add(d, s), gdp.add(d, s, lag=1), gdp.add(d, s, take={"AAA": "BBB", "BBB": "AAA"})
    assert now["x"].shape == (2, 8, 9) and now["x"][0, :, -1].tolist() == list(range(13, 21))
    assert late["x"][0, -1, -1] == 19 and np.isnan(now["x"][1, :, -1]).all()
    assert np.isnan(other["x"][0, :, -1]).all() and other["x"][1, -1, -1] == 20


def test_no_economy_keeps_its_own_series_in_the_placebo(gdp):
    names = sorted(gdp.GEO)
    p = gdp.swap(names, 1)
    assert sorted(p.values()) == names and all(a != b for a, b in p.items()) and p != gdp.swap(names, 2)


def test_shapley_values_add_up_and_follow_a_sum(gdp):
    w = np.arange(1.0, gdp.PLAYERS + 1)
    v = (gdp.SETS @ w)[:, None] * np.ones((1, 2)) + 3
    out = gdp.shapley(v)
    assert np.allclose(out, w[:, None])
    rng = np.random.default_rng(0).normal(size=(len(gdp.SETS), 1))
    assert gdp.shapley(rng).sum() == pytest.approx(float(rng[-1, 0] - rng[0, 0]))
