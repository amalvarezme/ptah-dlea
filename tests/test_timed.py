"""The test that allows errors correlated in time: known values by hand and the stored reading."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"
sys.path.insert(0, str(HERE))
import timed as ti  # noqa: E402


def test_each_quarter_is_one_observation_whatever_its_number_of_economies():
    a, b = {"AUT|8": 1., "BEL|8": 3., "AUT|9": 5., "BEL|9": np.nan}, {"AUT|8": 0., "BEL|8": 0., "AUT|9": 1., "BEL|9": 0., "CHE|9": 9.}
    assert ti.series(a, b).tolist() == [2., 4.]


def test_without_lags_and_one_step_ahead_it_is_the_paired_t_test():
    from scipy import stats
    d = np.array([.1, -.2, .4, .3, .05, .2])
    got, plain = ti.test(d, 0, 1), stats.ttest_1samp(d, 0)
    assert got["t"] == pytest.approx(plain.statistic) and got["p"] == pytest.approx(plain.pvalue)


def test_positive_correlation_in_time_makes_the_test_less_sure():
    d = np.repeat([.1, .5, -.1, .4], 4)
    assert abs(ti.test(d, 3, 1)["t"]) < abs(ti.test(d, 0, 1)["t"])


def test_holm_keeps_the_order_and_never_exceeds_one():
    assert ti.holm({"a": .01, "b": .04, "c": .03}) == pytest.approx({"a": .03, "c": .06, "b": .06})
    assert ti.holm({"a": .6, "b": .9}) == {"a": 1, "b": 1}


def test_stored_reading_uses_the_origins_of_the_accuracy_table():
    r, m = (json.loads((HERE / f).read_text()) for f in ("timed.json", "modern.json"))
    assert {v: t["PSANH"]["quarters"] for v, t in r.items()} == {"one quarter": 12, "path": 9, "one quarter, two lags": 12}
    for v, t in r.items():
        assert set(t) == set(m["held out"][v.split(",")[0]]["against PTAH"])


def test_what_the_text_says_is_separated():
    r = json.loads((HERE / "timed.json").read_text())
    apart = {v: {m for m, g in t.items() if g["holm"] < .05} for v, t in r.items()}
    naive = {"Persistence", "Seasonal naive"}
    assert apart == {"one quarter": naive | {"Local linear"}, "path": {"Seasonal naive"}, "one quarter, two lags": naive}
