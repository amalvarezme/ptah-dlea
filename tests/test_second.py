"""The second document of each case (second.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
import second as se  # noqa: E402


def test_the_national_document_is_the_closest_to_the_end_of_the_year_inside_the_window():
    assert se.nearest(["2019-09", "2020-07", "2020-02", "2019-11-30"], 2019) == 3
    assert se.nearest(["2019-09", "2020-10"], 2019) is None and se.nearest([], 2019) is None


def test_the_first_mark_stays_and_a_contradiction_is_counted_apart():
    a = ["documented", "documented", "not stated", "states another movement", "not stated"]
    b = ["states another movement", "documented", "documented", "documented", ""]
    m = se.joined(a, b)
    assert m["either"].tolist() == [True, True, True, True, False]
    assert m["only the second"].tolist() == [False, False, True, True, False]
    assert m["both"].tolist() == [False, True, False, False, False] and m["opposed"].tolist() == [True, False, False, True, False]


def test_the_two_forms_ask_about_the_nineteen_inputs():
    import wide as wd

    assert len(se.EARLIER) == 13 and sorted(se.ALL) == sorted(wd.layout("D")[0]) and {"total", "adult", "output", "prices"} <= set(se.ALL)
