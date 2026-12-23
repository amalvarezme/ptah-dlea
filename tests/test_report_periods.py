"""Reports of the same autumn for every economy, and the share of a forecast that they document."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture()
def mods(monkeypatch):
    before = set(sys.modules)
    monkeypatch.syspath_prepend(str(HERE))
    import autumn_corpus
    import documents_by_period

    yield autumn_corpus, documents_by_period
    for name in set(sys.modules) - before:
        if str(HERE) in str(getattr(sys.modules[name], "__file__", "")):
            sys.modules.pop(name)


def test_only_sentences_about_the_year_count(mods):
    text = "The unemployment rate fell in the second quarter. Employment rose in 2013. The unemployment rate is high. In 2014 the participation rate was stable."
    n = mods[0].about(text, 2014)
    assert (n["total"], n["employment"], n["participation"], n["youth"]) == (1, 0, 1, 0)


def test_a_national_report_fills_a_gap_but_never_replaces_the_series(mods, tmp_path):
    for d in ("complementary/eclac", "complementary/national"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "complementary/eclac/eclac-2021-COL.plain").write_text("series")
    for y in (2021, 2022):
        (tmp_path / f"complementary/national/COL_{y}-10_dane.plain").write_text("national")
    docs = mods[0].documents(tmp_path)
    assert docs["COL", 2021][2] == "series" and docs["COL", 2021][1] == "2022-01"
    assert docs["COL", 2022] == ("National report dane", "2022-10", "national")


def test_a_kept_and_right_statement_documents_its_weight_and_a_dropped_one_nothing(mods):
    n = 12
    c = {"said": np.array([["rise", "fall"]] * n), "word": np.array([["rise", "rise"]] * n), "year": np.repeat([2010, 2011], 6), "co": np.tile(np.arange(6), 2), "w": np.tile([3., 1.], (n, 1))}
    r = mods[1].share(c, np.ones((n, 2), bool), "w", slice(None))
    assert r["documented"]["value"] == pytest.approx(.75) and r["own minus others"]["value"] == pytest.approx(0)
    assert mods[1].share(c, np.zeros((n, 2), bool), "w", slice(None))["documented"]["value"] == 0


@pytest.fixture()
def reading(mods):
    import autumn_reading

    return autumn_reading


def test_quarters_covered_by_a_period(reading):
    end = 2013 * 4 + 2  # third quarter of 2013: the changes of 2012Q4 to 2013Q3
    assert reading.covered("2012Q4", "2013Q3", end) == 4
    assert reading.covered("2013Q1", "2013Q4", end) == 3
    assert reading.covered("2012Q1", "2012Q4", end) == 1
    assert reading.covered("2013Q4", "2013Q4", end) == reading.covered("", "", end) == reading.covered("2011Q1", "2011Q4", end) == 0


def test_a_quote_that_is_not_in_the_text_is_not_a_statement(reading):
    a = {"direction": "fall", "from_quarter": "2013Q1", "to_quarter": "2013Q3", "kind": "observed", "quote": "Unemployment  fell in 2013."}
    case = {"end": 2013 * 4 + 2, "text": "Growth was weak.\nUnemployment fell in 2013."}
    assert reading.checked(case, {"variables": dict.fromkeys(reading.V, a)})["total"] == ("fall", 3, "observed")
    assert reading.checked(case | {"text": "Growth was weak."}, {"variables": dict.fromkeys(reading.V, a)})["total"][0] == "not_stated"


def test_the_majority_needs_two_readers_with_the_same_direction(reading):
    one = lambda s, n: dict.fromkeys(reading.V, (s, n, "observed"))  # noqa: E731
    assert reading.majority([one("rise", 4), one("rise", 2), one("fall", 4)])["total"] == ("rise", 3, "observed")
    assert reading.majority([one("rise", 4), one("fall", 4), one("not_stated", 0)])["total"][0] == "not_stated"


def test_a_row_of_a_table_is_marked_and_a_sentence_with_figures_is_not(reading):
    text = "Employment\n\n0.7\n\n1.4\n\n1.6 The unemployment rate rose from 5.6% in 2012 to 5.9% in 2013."
    kind = lambda q: reading.checked({"end": 2013 * 4 + 2, "text": text}, {"variables": dict.fromkeys(reading.V, {"direction": "rise", "from_quarter": "2013Q1", "to_quarter": "2013Q4", "kind": "estimate", "quote": q})})["total"][2]  # noqa: E731
    assert kind("Employment\n\n0.7\n\n1.4\n\n1.6") == "table" and kind("The unemployment rate rose from 5.6% in 2012 to 5.9% in 2013.") == "estimate"


def test_relation_inside_economies_ignores_their_means(mods):
    import by_forecaster as bf

    unit, u = np.repeat(np.arange(4), 5), np.tile(np.arange(5.), 4)
    t = -2 * u + 10 * unit
    x = u + 3 * unit
    inside = np.divide(*bf.slope(np.ones(20), bf.within(x, unit), bf.within(t, unit)))
    assert inside == pytest.approx(-2) and np.divide(*bf.slope(np.ones(20), x, t)) > 0


def test_a_later_document_adds_its_case_and_keeps_the_packets_already_read(reading, monkeypatch):
    names, ends = np.array(["AAA", "BBB", "CCC"]), np.array([2013 * 4 + 2] * 3)
    docs = {(c, 2013): ("report", "2013-11", f"text of {c}") for c in ("AAA", "BBB")}
    monkeypatch.setattr(reading.ac, "documents", lambda root: docs)
    monkeypatch.setattr(reading.cm, "load", lambda: {"names": names, "country": np.arange(3), "end": ends})
    monkeypatch.setattr(reading.qr, "load", lambda: {"idx": np.arange(3)})
    monkeypatch.setattr(reading, "DECOYS", 1)
    first = reading.packets(None)
    docs["CCC", 2013] = ("report", "2013-12", "text of CCC")
    docs["AAA", 2013] = ("report", "2013-11", "changed")
    assert [x["id"] for x in first[:2]] == ["AAA-2013", "BBB-2013"] and len(first) == 3
    later = reading.packets(None, first)
    assert later[:3] == first and [x["id"] for x in later[3:]] == ["CCC-2013"]


def test_status_of_a_reason_asks_for_the_period_before_the_direction(reading):
    import autumn_record as rec

    assert rec.status("fall", 3, "fall") == "documented" and rec.status("fall", 1, "fall") == "background"
    assert rec.status("rise", 2, "fall") == "opposite" and rec.status("stable", 2, "fall") == rec.status("rise", 4, "stable") == "stable or not"
    assert rec.status("not_stated", 0, "fall") == "not stated"
    assert rec.status("fall", 4, "unknown") == "no data"


def test_a_quote_with_a_number_alone_in_a_line_is_a_table(reading):
    assert reading.block("Unemployment rate (a)\nGDP deflator\n\n9.6\n\n9.5") and not reading.block("The rate fell to 6.1%\nin 2024.")


def test_an_observed_sentence_is_a_document_and_an_estimate_or_a_table_is_not(mods):
    import autumn_reading as ar
    import observed as ob

    text = "Unemployment fell to 6 percent in the first half. Employment will rise next year. Unemployment rate (a)\n7.1\n6.0"
    case = {"text": text, "end": 4 * 2015 + 2}
    none = {"direction": "not_stated", "quote": "", "from_quarter": "", "to_quarter": "", "kind": "observed"}
    give = lambda quote, kind: {"direction": "fall", "quote": quote, "from_quarter": "2015Q1", "to_quarter": "2015Q3", "kind": kind}  # noqa: E731
    for quote, what, kept in (("Unemployment fell to 6 percent in the first half.", "observed", True), ("Employment will rise next year.", "estimate", False), ("Unemployment rate (a)\n7.1\n6.0", "observed", False)):
        got = ob.observed(case, {"variables": {v: none for v in ar.V} | {"total": give(quote, what)}})["total"]
        assert (got[0] == "fall") == kept, quote


def test_class_of_a_reason(mods):
    import observed as ob

    row = lambda status, kind="observed", moved="fall": {"status": status, "kind": kind, "moved": moved}  # noqa: E731
    assert ob.kind(row("documented"), "fall", 3) == "documented"
    assert ob.kind(row("documented"), "rise", 2) == "states another movement"
    assert ob.kind(row("documented", "estimate"), "not_stated", 0) == "only an estimate for the year"
    assert ob.kind(row("documented", "table"), "not_stated", 0) == "only a row of a table"
    assert ob.kind(row("not stated"), "fall", 1) == "another period"
    assert ob.kind(row("documented", moved="unknown"), "fall", 3) == "no data"


def test_a_statement_is_compared_with_those_of_others_on_the_same_input(mods):
    import observed as ob

    said, word = np.array([["rise", "none"], ["fall", "rise"], ["rise", "rise"], ["fall", "none"]]), np.array([["rise", "fall"], ["rise", "rise"], ["fall", "rise"], ["fall", "rise"]])
    keep = said != "none"
    right = lambda i, j, p=None: said[i, j] == word[i, j] if p is None else said[p, j] == word[i, j]  # noqa: E731
    own, less = ob.accuracy(keep, right, np.array([2020, 2020, 2020, 2021]), np.arange(4))
    assert np.array_equal(own[:, 0], [1, 0, 0, 1]) and np.isnan(own[0, 1])
    assert np.allclose(less[:3, 0], [1 - .5, 0 - 1, 0 - .5])  # others of the same year only
    assert np.isnan(less[3, 0]) and less[1, 1] == 0  # nobody to compare with; both say the same
    assert np.isnan(ob.accuracy(keep, right, np.full(4, 2020), np.arange(4), np.arange(4))[1]).all()
