"""The economic readings of PTAH (economy.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
import economy as ey  # noqa: E402


def test_the_own_mean_reads_only_the_same_quarter_of_earlier_years():
    rate = {("COL", 4 * y + 2): float(y - 2000) for y in range(2000, 2011)} | {("COL", 4 * y + 1): 99. for y in range(2000, 2011)}
    out = ey.own_mean(rate, ["COL", "COL", "GRC"], [4 * 2010 + 2, 4 * 2003 + 2, 4 * 2010 + 2])
    assert out[0] == np.mean(range(10)) and np.isnan(out[1]) and np.isnan(out[2])


def test_the_two_slopes_are_told_apart():
    rng = np.random.default_rng(0)
    m, g = rng.normal(size=200), rng.normal(size=200)
    assert np.allclose(ey.two_slopes(1 - .1 * m - .6 * g, m, g)(np.ones(200)), [-.1, -.6])


def test_a_slowdown_moves_only_the_last_four_quarters_of_gdp():
    x = np.zeros((2, 8, 20))
    y = ey.slowed(x, 2)
    assert (x == 0).all() and y[0, -4:, ey.GDP].tolist() == [-.5, -1, -1.5, -2]
    y[:, -4:, ey.GDP] = 0
    assert (y == 0).all()


def test_the_slope_on_growth_is_found_inside_each_economy():
    rows = []
    for k, c in enumerate(("AUT", "DEU", "COL", "CHL")):
        rate = {}
        for q in range(4 * 2011, 4 * 2022):
            g = np.sin(q * (k + 1)) + k
            rate[q] = rate.get(q - 4, 5.) + (-.4 if q < 4 * 2020 else -.1) * g + k
            rows.append({"country": c, "quarter": q, "group": "Europe" if k < 2 else "Pacific Alliance", "une15": rate[q], "gdp": g})
    out = ey.okun(pd.DataFrame(rows).set_index(["country", "quarter"]))["all"]
    assert abs(out["2012-2019"]["value"] + .4) < 1e-9 and abs(out["2020-2021"]["value"] + .1) < 1e-9


def test_a_cause_needs_its_words_and_two_readers():
    item = {"text": "Unemployment fell because of strong exports."}
    assert ey.named(item, {"cause": "demand", "words": "because of strong  exports"}) == "demand"
    assert ey.named(item, {"cause": "demand", "words": "due to migration"}) == "none"
    assert ey.agreed(["demand", "demand", "none"]) == "demand" and ey.agreed(["demand", "none", "none"]) == "none" and ey.agreed(["demand", "policy", "none"]) == "another"


def test_the_change_of_the_slope_is_compared_between_regions():
    rows = []
    for k, c in enumerate(("AUT", "DEU", "COL", "CHL")):
        rate = {}
        for q in range(4 * 2011, 4 * 2022):
            g = np.sin(q * (k + 1)) + k
            rate[q] = rate.get(q - 4, 5.) + (-.4 if q < 4 * 2020 or k > 1 else -.1) * g + k
            rows.append({"country": c, "quarter": q, "group": "Europe" if k < 2 else "Pacific Alliance", "une15": rate[q], "gdp": g})
    out = ey.okun(pd.DataFrame(rows).set_index(["country", "quarter"]))
    assert abs(out["difference, Europe less Latin America"]["value"] - .3) < 1e-9


def test_the_slope_on_past_growth_holds_the_rate_and_its_rise():
    rng = np.random.default_rng(1)
    unit, z = np.repeat(np.arange(4), 60), rng.normal(size=(240, 3))
    z[:, 1] += z[:, 0]
    y = -.12 * z[:, 0] - .3 * z[:, 1] + .2 * z[:, 2] + 5 * unit
    assert np.allclose(ey.within(z, y, unit)(rng.integers(1, 4, 240).astype(float)), [-.12, -.3, .2])
