import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def tr():
    sys.path.insert(0, str(FOLDER))
    import triad
    yield triad
    sys.path.remove(str(FOLDER))


def test_a_reason_is_confirmed_only_when_every_reading_gives_its_sign(tr):
    value = np.array([1., 1., -1., 0.])
    reads = {"a": np.array([.2, .2, -3., 0.]), "b": np.array([.1, -.1, -.1, 0.])}
    assert tr.confirmed(reads, value).tolist() == [True, False, True, False]
    assert tr.confirmed(reads, value, ("a",)).tolist() == [True, True, True, False]


def test_a_part_is_stable_only_if_no_other_filling_turns_its_sign(tr):
    value = np.array([[1.], [-1.], [1.]])
    others = [(np.array([7, 9]), np.array([[2.], [-1.]])), (np.array([8]), np.array([[-.1]]))]
    assert tr.kept(value, np.array([7, 8, 9]), others).ravel().tolist() == [True, True, False]


def test_the_rival_takes_as_many_parts_of_the_largest_score(tr):
    flag = np.array([True, False, True, False]).reshape(4, 1, 1)
    assert tr.chosen(flag, np.array([1., 4., 2., 3.]).reshape(4, 1, 1)).ravel().tolist() == [False, True, False, True]


def test_the_implied_sign_does_not_use_the_year_of_the_case(tr):
    year, change = np.repeat([1, 2, 3], 4), np.tile([-1., 1., -2., 2.], 3)[:, None]
    part = np.where(year[:, None] == 3, -9 * change, change)
    got = tr.implied(np.ones((12, 1)), change, part, year)[:, 0]
    assert got[year == 3].tolist() == [1.] * 4


def test_a_report_counts_only_beyond_those_of_the_other_economies(tr):
    n, rng = 40, np.random.default_rng(0)
    co, year = np.tile(np.arange(8), 5), np.repeat(np.arange(5), 8)
    change = np.where(rng.random((n, 6)) < .5, -1., 1.) * (1 + rng.random((n, 6)))
    rows = [{"class": "documented", "stated": "rise" if c > 0 else "fall"} for c in change.ravel()]
    got = tr.reports(rows, change, np.ones((n, 6), bool) & (rng.random((n, 6)) < .5), change, co, year)
    assert got["statements"] == 240 and got["equal sign"]["confirmed"] == 1
    assert got["own minus other economies"]["all"]["both"][0] > 0


def test_the_amount_covered_counts_the_quarters_of_the_quote(tr):
    rows = [{"case": "AAA-2020", "input": v, "class": "documented" if v == "total" else "not stated", "quote": "q"} for v in tr.V]
    answers = [{"AAA-2020": {"variables": {v: {"quote": "q", "from_quarter": "2020Q1", "to_quarter": "2020Q2"} for v in tr.V}}}]
    got = tr.covered(rows, answers, np.tile([1., 3., -5., 1.], (1, 6, 1)), np.array([0]), np.array([2020]))
    assert got["reasons"] == 1 and got["quarters covered"] == 2 and got["amount covered"]["value"] == pytest.approx(.8)
    assert got["less the share of quarters"]["value"] == pytest.approx(.3)


def test_the_grades_split_every_reason_once(tr):
    rows = [{"class": "documented"}, {"class": "not stated"}] * 3
    got = tr.grades(rows, np.ones((1, 6)), np.array([[True, True, False, False, False, False]]), np.ones((1, 6), bool))
    assert [g["reasons"] for g in got.values()] == [1, 1, 2, 2] and sum(g["weight"] for g in got.values()) == pytest.approx(1)


def test_the_stored_result_repeats_the_exact_parts_and_keeps_the_verdicts(tr):
    import json
    r = json.loads((FOLDER / "triad.json").read_text())
    assert r["cases"] == 480 and r["stored parts repeated, largest distance"] < 1e-12
    # the mark of the text has four readings; with relevance as a fifth the rule fails, so relevance stays out
    last, four = r["last year"]["stability"]["four quarters"], r["without relevance"]["last year"]["four quarters"]
    assert last["confirmed against other"]["difference_at_equal_size"]["both"][0] < 0
    assert four["confirmed against other"]["difference_at_equal_size"]["both"][0] > 0
    assert four["minus rivals of equal number"]["by size"]["both"][1] < 0  # size alone chooses more stable parts: the text must say it
    assert r["without relevance"]["reports"]["own minus other economies"]["confirmed"]["both"][0] > 0
    assert r["without relevance"]["level"]["four quarters"]["confirmed against other"]["difference_at_equal_size"]["both"][0] < 0
    assert sum(g["reasons"] for g in r["without relevance"]["grades"].values()) == 2880
