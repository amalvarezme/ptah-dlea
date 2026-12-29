import json
import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def asked():
    sys.path.insert(0, str(FOLDER))
    import asked as a
    yield a
    sys.path.remove(str(FOLDER))


def answer(asked, **said):
    none = {"direction": "not_stated", "from_quarter": "", "to_quarter": "", "kind": "none", "quote": ""}
    return {"variables": {v: said.get(v, none) for v in asked.V}}


def test_the_new_question_changes_only_the_indicators(asked):
    case = {"country": "PRT", "end": 4 * 2012 + 2, "issued": "2012-12", "text": "x"}
    old, new = asked.ar.prompt(case), asked.ar.prompt(case, meaning=asked.MEANING, events=False)
    assert "2. events" in old and "2. events" not in new and "job finding" in new and "long-term" not in new
    assert old.split("For each statement")[1].split("2. events")[0].strip() == new.split("For each statement")[1].split("Use only the report")[0].strip()
    assert list(asked.ar.schema(asked.V, False)["properties"]) == ["variables"]


def test_stable_depends_on_the_input(asked):
    assert [asked.moved(x, "job finding") for x in (.5, 1., -1., float("nan"))] == ["stable", "rise", "fall", "unknown"]
    assert asked.moved(.2, "job loss") == "rise" and asked.moved(.2, "adult") == "stable"


def test_a_document_needs_two_readers_and_the_movement_of_the_data(asked):
    text = "Lay-offs rose sharply during the past year. Hiring of the unemployed fell in the year."
    case = {"id": "PRT-2012", "end": 4 * 2012 + 2, "text": text, "document": "r", "issued": "2012-12"}
    s = lambda way, quote: {"direction": way, "from_quarter": "2011Q4", "to_quarter": "2012Q3", "kind": "observed", "quote": quote}  # noqa: E731
    loss, hire = s("rise", text[:43]), s("fall", text[44:])
    answers = [answer(asked, **{"job loss": loss, "job finding": hire}), answer(asked, **{"job loss": loss}), answer(asked)]
    word = dict.fromkeys(asked.V, "stable") | {"job loss": "rise", "job finding": "fall"}
    rows = {r["input"]: r for r in asked.classes(case, answers, word)}
    assert rows["job loss"]["class"] == "documented" and rows["job loss"]["quote"] == text[:43]
    assert rows["job finding"]["class"] == "not stated" and rows["adult"]["class"] == "not stated"
    assert {r["input"]: r for r in asked.classes(case, answers, word | {"job loss": "fall"})}["job loss"]["class"] == "states another movement"


def test_the_stored_reading_has_every_case(asked):
    file = FOLDER / "asked.json"
    if not file.exists():
        pytest.skip("needs the reading")
    out = json.loads(file.read_text())
    assert out["cases"] == 480 and len(out["rows"]) == 480 * 5
    assert all(sum(v.values()) == 480 for v in out["classes by input"].values())


def test_growth_and_inflation_are_asked_as_rates_and_the_first_set_stays(asked):
    case = {"id": "DEU-2024", "country": "DEU", "end": 2024 * 4 + 2, "issued": "2024-11", "document": "a report", "text": "Growth slowed to 0.1% after 1.8% the year before. Inflation eased from 6% to 2.5%."}
    text = asked.ar.prompt(case, meaning=asked.GROWTH, events=False)
    assert "- output: the growth rate of GDP" in text and "- prices: the inflation rate" in text and "- adult:" not in text
    assert list(asked.SETS)[:2] == ["asked", "asked_growth"] and asked.SETS["asked"] is asked.MEANING and asked.V == list(asked.MEANING)
    say = lambda q: {"direction": "fall", "from_quarter": "2023Q4", "to_quarter": "2024Q3", "kind": "observed", "quote": q}  # noqa: E731
    one = {"variables": {"output": say("Growth slowed to 0.1% after 1.8% the year before."), "prices": say("Inflation eased from 6% to 2.5%.")}}
    word = {"output": asked.moved(-1.7, "output"), "prices": asked.moved(-.5, "prices")}
    rows = {r["input"]: r["class"] for r in asked.classes(case, [one, one, one], word, list(asked.GROWTH))}
    assert word == {"output": "fall", "prices": "stable"} and rows == {"output": "documented", "prices": "states another movement"}


def test_the_stored_reading_of_growth_and_inflation_has_every_case_and_no_decoy_speaks(asked):
    import wide as wd

    file = FOLDER / "asked_growth.json"
    if not file.exists():
        pytest.skip("not read yet")
    out = json.loads(file.read_text())
    assert len(out["rows"]) == 960 and not any(out["decoys with any statement"].values()) and min(out["quotes found in the text"].values()) > .9
    assert sum(r["class"] == "documented" for r in out["rows"]) == sum(v["documented"] for v in out["classes by input"].values()) == 232
    assert [len(part) // 480 for part in wd.answers()] [:3] == [6, 5, 2] and not {"output", "prices"} & set(wd.UNREAD)


def test_a_forecast_alone_is_not_a_movement_of_the_expected_growth(asked):
    """The input is a dated forecast, so the form asks for a revision (L348)."""
    import wide as wd

    assert list(asked.OUTLOOK) == list(wd.FURTHER.values()) and asked.SETS["asked_outlook"] is asked.SETS["second_outlook"] is asked.OUTLOOK
    text = asked.ar.prompt({"id": "DEU-2024", "country": "DEU", "end": 2024 * 4 + 2, "issued": "2024-11", "document": "a report", "text": "x"}, meaning=asked.OUTLOOK, events=False)
    assert "revised up from an earlier one" in text and "without a comparison with an earlier forecast" in text and "- output:" not in text
    assert [asked.moved(x, v) for x, v in ((-.4, "expected growth"), (.2, "expected growth"), (-3, "sentiment"), (.15, "vacancies"), (.01, "protection"), (float("nan"), "vacancies"))] == ["fall", "stable", "fall", "rise", "stable", "unknown"]
