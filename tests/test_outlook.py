"""Expectations, vacancies and institutions as further inputs (outlook.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
import outlook as ol  # noqa: E402

GROWTH = {4 * 2019 + 1: {"NGDP_RPCH": {"COL": {"2019": 2., "2020": 4.}}}, 4 * 2019 + 3: {"NGDP_RPCH": {"COL": {"2019": 1., "2020": 3.}, "CYP": {}}}, 4 * 2020 + 1: {"NGDP_RPCH": {"COL": {"2020": -8., "2021": 4.}}}}


def test_expected_growth_uses_only_releases_out_at_the_origin():
    assert ol.ahead(4 * 2019 + 2, GROWTH, "COL") == (1 * 2 + 3 * 4) / 4  # third quarter: the April release
    assert ol.ahead(4 * 2019 + 3, GROWTH, "COL") == 3  # fourth quarter: the October release, all of the next year
    assert np.isnan(ol.ahead(4 * 2019, GROWTH, "COL"))  # nothing out yet
    assert np.isnan(ol.ahead(4 * 2019 + 3, GROWTH, "CYP"))


def test_institutions_come_from_an_earlier_year_and_the_last_value_stays():
    v = {2018: 1., 2019: 2.}
    assert ol.year_before(v, 4 * 2019 + 3) == 1 and ol.year_before(v, 4 * 2024) == 2 and np.isnan(ol.year_before(v, 4 * 2018))


def test_the_rule_needs_an_interval_below_zero_and_no_loss_later():
    g = lambda a, b: {"mean": {"path": {"2012-2021": {"value": a, "both": [a - .02, a + .02]}, "2022-2025": {"value": b, "both": [0, 0]}}}}
    assert ol.adopted({"X": g(-.03, -.01), "S": g(-.01, -.01), "V": g(-.03, .01)}) == {"X": True, "S": False, "V": False}


def test_the_change_of_the_yearly_mean():
    r = {("COL", 4 * 2019 + q): 10. for q in range(4)} | {("COL", 4 * 2020 + q): 12. + q for q in range(4)}
    assert ol.yearly_change(r, "COL", 2020) == 3.5 and np.isnan(ol.yearly_change(r, "COL", 2021))


def test_a_control_with_the_same_error_leaves_no_gain():
    n, year = 80, np.tile(np.arange(2012, 2022), 8)
    d = {"y": np.zeros((n, 4)), "end": 4 * year, "country": np.repeat(np.arange(8), 10)}
    f = {a: {"trees": np.full((n, 4), v), "timexer": np.full((n, 4), v)} for a, v in (("D", 1.), ("V", .5), ("V1", .5), ("V2", .5), ("S", .5), ("S1", 1.), ("S2", 1.), ("X", .5))}
    out = ol.controls(d, f, "XSV")
    assert set(out) == {"S", "V"}  # X has no controls
    assert out["V"]["arm less its controls"]["value"] == 0 and not out["V"]["adopted"]
    assert out["S"]["arm less its controls"]["value"] == -.5 and out["S"]["adopted"]
