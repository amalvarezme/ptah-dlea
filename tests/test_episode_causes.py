"""Checks for the documented-cause pilot; no model is called."""

import pandas as pd
import pytest

from FG_TPL_Benchmark import episode_causes as ec

TEXT = "[IMF A]\nUnemployment rose because the banks, badly hit , stopped lending to firms.\n\n[IMF B]\nExports fell and jobs were lost in industry."
EP = {"id": "x", "country": "COL", "period": "recent", "start": 8080, "end": 8087, "text": TEXT, "decoy": False, "true_direction": "rise"}


def _c(cause, doc, quote):
    return {"cause": cause, "document": doc, "quote": quote}


def test_quote_must_be_in_the_cited_document():
    q = "unemployment rose because the banks badly hit, stopped lending"
    assert ec.verified(EP, _c("pandemic", "IMF A", q)) and ec.verified(EP, _c("pandemic", "[IMF A]", q))
    assert not ec.verified(EP, _c("pandemic", "IMF B", q))
    assert not ec.verified(EP, _c("pandemic", "IMF A", "Unemployment rose because of the pandemic and lending"))
    assert not ec.verified(EP, _c("pandemic", "IMF A", "Unemployment rose"))


def test_primary_cause_without_a_verified_quote_becomes_no_evidence():
    good = _c("financial_debt_crisis", "IMF A", "Unemployment rose because the banks, badly hit , stopped lending")
    assert ec.final_label(EP, {"primary_cause": "financial_debt_crisis", "causes": [good]}) == "financial_debt_crisis"
    assert ec.final_label(EP, {"primary_cause": "pandemic", "causes": [good]}) == ec.NONE


def test_passages_drop_tables_and_text_without_unemployment():
    prose = "Unemployment increased due to weak exports. " * 5
    assert len(ec.passages(prose)) == 1
    assert ec.passages("Unemployment rate 8.1 8.2 8.3 9.1 9.2 10.4 10.5 11.2 12.1 13.4 " * 5) == []
    assert ec.passages("Employment grew in services. " * 5) == []


def test_packet_uses_only_documents_in_the_period_and_skips_copies():
    p = "Unemployment increased due to weak exports of coal and nickel in the north during the year. "
    docs = [{"id": i, "quarter": q, "text": t} for i, q, t in
            [("old", 8000, p), ("a", 8001, p), ("copy", 8002, p), ("late", 8013, "Unemployment fell because of new plants in the south. ")]]
    text, ids = ec.packet_text(docs, 8001, 8008)
    assert ids == ["a"] and "[a]" in text


def test_chapters_split_countries_and_efta():
    t = "\f5.\n\nGREECE\nUnemployment fell.\n\f35. TÜRKIYE\nProse.\n\f41. EFTA\nIntro\nSwitzerland\nSwiss text\nNorway\nNorse text\nIceland\nIce\n"
    ch = ec.ec_chapters(t)
    assert set(ch) == {"GRC", "TUR", "CHE", "NOR"} and "Swiss" in ch["CHE"] and "Ice" not in ch["NOR"]


def test_direction_cancels_the_season():
    s = pd.Series([1.0, 2, 3, 4, 1, 2, 3, 4], index=range(8000, 8008))
    assert ec.true_direction(s, 8000, 8007) == ("stable", 0.0)
    assert ec.true_direction(s + [0, 0, 0, 0, 1, 1, 1, 1], 8000, 8007)[0] == "rise"


def test_fleiss_matches_a_known_case_and_perfect_agreement():
    assert ec.fleiss([["a", "a"], ["b", "b"]]) == 1.0
    assert ec.fleiss([["a", "b"], ["b", "a"]]) == pytest.approx(-1.0)


def test_score_counts_coverage_decoys_and_direction():
    good = {"direction": "rise", "primary_cause": "financial_debt_crisis",
            "causes": [_c("financial_debt_crisis", "IMF A", "Unemployment rose because the banks, badly hit , stopped lending")]}
    none = {"direction": "not_stated", "primary_cause": ec.NONE, "causes": []}
    packets = [EP, {**EP, "id": "y", "true_direction": "fall"}, {**EP, "id": "d", "decoy": True}]
    r = ec.score(packets, {n: {"x": good, "y": none, "d": none} for n in ("m1", "m2", "m3")})
    assert r["coverage"] == 0.5 and r["kappa"] == 1.0 and not r["go"]
    assert r["annotators"]["m1"]["decoys_rejected"] == 1.0 and r["annotators"]["m1"]["direction_correct"] == 1.0


def test_prompt_hides_the_series_and_the_decision():
    p = ec.prompt({**EP, "true_change": 1.2345}, "a")
    assert "Colombia" in p and "2020Q1 to 2021Q4" in p and "1.2345" not in p and "prototype" not in p


def test_fallback_windows_are_contiguous_and_cross_no_break():
    df = pd.DataFrame({"country": "COL", "quarter": [*range(8000, 8012), *range(8013, 8022)], "une15": 9.0, "brk": 0})
    df.loc[df.quarter == 8003, "brk"] = 1
    assert ec.level_windows(df, "COL", 8000, 8021) == [(8003, 8010), (8004, 8011), (8013, 8020), (8014, 8021)]


def test_documents_are_assigned_by_content_and_dropped_when_the_date_disagrees():
    greece, grenada = "Greece grew in 2010 and Greece borrowed. " * 8, "Grenada grew in 2010 with Greece as a partner of Grenada. " * 8
    assert ec.document_country(greece) == "GRC" and ec.document_country(grenada) is None
    assert ec.document_country("Greece and Italy. " * 20) is None
    assert ec.document_country("Greece grew. " * 3) is None
    assert ec.date_agrees(greece, 2011) and ec.date_agrees(greece, 2010) and not ec.date_agrees(greece, 2014) and not ec.date_agrees(greece, 2008)


def test_chapters_accept_the_heading_styles_of_older_editions():
    t = "\f6. Greece\nOld prose.\n\f3. THE CZECH REPUBLIC\nCzech prose.\n\f29. THE FORMER YUGOSLAV REPUBLIC OF\nMACEDONIA\nProse.\n\f30. The euro area\nOther.\n"
    ch = ec.ec_chapters(t)
    assert set(ch) == {"GRC", "CZE", "MKD"} and "Other" not in ch["MKD"]


def test_codex_events_give_the_answer_and_reject_tool_use():
    msg = '{"type":"item.completed","item":{"type":"agent_message","text":"{\\"direction\\":\\"rise\\"}"}}'
    end = '{"type":"turn.completed","usage":{}}'
    assert ec.parse_codex(f"{msg}\n{end}") == {"direction": "rise"}
    with pytest.raises(RuntimeError, match="command_execution"):
        ec.parse_codex('{"type":"item.completed","item":{"type":"command_execution"}}\n' + f"{msg}\n{end}")
    with pytest.raises(RuntimeError):
        ec.parse_codex('{"type":"error","message":"limit"}')


def test_antigravity_events_give_the_answer_and_reject_tool_use():
    step = '{"event":"step_update","step_update":{"step_type":"%s"}}'
    end = '{"event":"result","result":{"status":"SUCCESS","structured_output":{"direction":"rise"}}}'
    assert ec.parse_agy("\n".join([step % "user_input", step % "agent_response", step % "finish", end])) == {"direction": "rise"}
    with pytest.raises(RuntimeError, match="run_command"):
        ec.parse_agy("\n".join([step % "run_command", end]))
    with pytest.raises(RuntimeError):
        ec.parse_agy('{"event":"result","result":{"status":"ERROR"}}')
    with pytest.raises(RuntimeError, match="no answer"):  # a service error, such as an exhausted quota, is not tool use
        ec.parse_agy("\n".join([step % "error_message", '{"event":"result","result":{"status":"ERROR"}}']))


def test_second_pilot_windows_stay_away_from_the_first(tmp_path):
    first = [{"id": "AAA-historical", "start": 100, "end": 107}]
    assert ec.away([(100, 107), (103, 110), (108, 115)], first[0]) == [(108, 115)]
    assert ec.away([(100, 107), (103, 110), (99, 106)], first[0]) == [(103, 110)]  # no disjoint window: the farthest ones
    assert ec.away([(100, 107)], first[0]) == [(100, 107)]


def test_second_taxonomy_splits_demand_and_leaves_the_first_prompt_alone():
    ep = {"country": "FIN", "start": 8000, "end": 8007, "text": "[R]\nx"}
    one, two = ec.prompt(ep), ec.prompt({**ep, "taxonomy": "v2"})
    assert "domestic_demand" in one and "household_consumption" not in one
    assert "domestic_demand" not in two and all(k in two for k in ("household_consumption", "investment_construction", "general_activity"))
    assert set(ec.schema("v2")["properties"]["primary_cause"]["enum"]) == {*ec.TAXONOMY["v2"], ec.NONE}
    assert ec.schema("v1") == ec.SCHEMA


def test_national_reports_are_read_by_country_and_date(tmp_path):
    (tmp_path / "national").mkdir()
    (tmp_path / "national" / "COL_2024-04_banrep-labour-report.plain").write_text("El desempleo")
    d = ec.load_national(tmp_path)
    assert d["COL"] == [{"id": "National report COL 2024-04 banrep-labour-report", "quarter": 4 * 2024 + 1, "text": "El desempleo"}]


def test_balanced_packets_take_turns_between_documents():
    words = ["alpha", "beta", "gamma", "delta", "omega", "sigma"]
    long = (" filler" * 200).join(f"Unemployment rose because {w} {w}x {w}y {w}z due to {w}q." for w in words)
    docs = [{"id": "Long", "quarter": 10, "text": long}, {"id": "Short", "quarter": 10, "text": "Unemployment and exports. " + "Plain text without reasons. " * 20}]
    one, two = ec.packet_text(docs, 10, 12, 2000), ec.packet_text(docs, 10, 12, 2000, balanced=True)
    assert one[1] == ["Long"] and two[1] == ["Long", "Short"]


def test_prose_next_to_a_table_is_kept_when_mentions_are_filtered_one_by_one():
    prose = "Growth was weak in every branch of the economy. " * 8 + "Unemployment rose because exports fell. " + "Hiring slowed in towns. " * 16
    table = "Unemployment rate " + "10.4 11.2 9.8 12.1 " * 60
    assert ec.passages(prose + table) == []
    kept = ec.passages(prose + table, by_mention=True)
    assert len(kept) == 1 and "because exports fell" in kept[0][2]


def test_third_pilot_windows_stay_away_from_both_earlier_ones():
    old = [{"start": 100, "end": 107}, {"start": 116, "end": 123}]
    assert ec.away([(100, 107), (108, 115), (116, 123)], *old) == [(108, 115)]
    assert ec.away([(100, 107), (110, 117), (116, 123)], *old) == [(110, 117)]  # none disjoint: farthest from its nearest pilot


def answer(prox, orig, quote="exports fell and output shrank in all regions"):
    q = lambda c: {"cause": c, "document": "R", "quote": quote if c != ec.NONE else ""}  # noqa: E731
    return {"direction": "rise", "proximate": q(prox), "origin": q(orig)}


def test_two_level_label_needs_the_origin_when_activity_is_the_proximate_cause():
    ep = {"text": "[R]\nReport says exports fell and output shrank in all regions."}
    assert ec.final_label(ep, answer("activity", "external_demand_trade")) == "external_demand_trade"
    assert ec.final_label(ep, answer("activity", ec.NONE)) == ec.NONE
    assert ec.final_label(ep, answer("labour_supply", "external_demand_trade")) == "labour_supply"
    assert ec.final_label(ep, answer("activity", "external_demand_trade", "words that are not in the text at all")) == ec.NONE
    assert len(ec.quotes(answer("activity", ec.NONE))) == 1


def test_third_packets_hold_labour_and_macro_passages():
    doc = {"id": "R", "quarter": 10, "text": "Unemployment rose because activity fell. " + "Nothing else is said here. " * 60 + "GDP contracted due to the debt crisis. " + "The end of it. " * 40}
    text, ids = ec.packet_text([doc], 10, 12, macro=True)
    assert "because activity fell" in text and "debt crisis" in text and ids == ["R"]
    assert "debt crisis" not in ec.packet_text([doc], 10, 12, balanced=True)[0]


def test_chance_match_is_the_share_of_recent_historical_pairs_with_one_cause():
    lab = {"AAA-recent": "x", "BBB-recent": "y", "AAA-historical": "x", "BBB-historical": "x", "CCC-historical": ec.NONE}
    assert ec.chance_match(lab) == 0.5  # AAA/BBB agree, BBB/AAA do not; pairs of one economy and unlabelled episodes are left out
