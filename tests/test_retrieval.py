import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def rt():
    sys.path.insert(0, str(FOLDER))
    import retrieval
    yield retrieval
    sys.path.remove(str(FOLDER))


def test_the_passages_keep_every_word_of_the_report(rt):
    text = "One rose. Two  fell;\nthree stayed. " * 40
    got = rt.passages(text, 100)
    assert " ".join(got).split() == text.split() and max(map(len, got)) <= 101  # the joining space is not counted


def test_a_quote_cut_in_two_is_found_by_its_ends(rt):
    a, b = "The unemployment rate rose strongly in the first half of the year", "and employment kept falling until the end of the third quarter"
    assert rt.holds(f"{a} {b}", [f"x {a}", "other", f"{b} y"]) == [0, 2]
    assert rt.holds(a, [f"x {a}", "other"]) == [0] and rt.holds("nothing of this is written in any passage", ["other"]) == []


def test_the_place_is_that_of_the_first_right_passage(rt):
    assert rt.place(np.array([.1, .9, .5, .7]), np.array([0, 2])) == 3


def test_chance_is_exact(rt):
    assert rt.chance(10, 1, 3) == pytest.approx(.3) and rt.chance(4, 1, 10) == 1 and rt.chance(5, 0, 2) == 0
