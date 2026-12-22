from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from FG_TPL_Benchmark import evidence_rag as er


def test_documents_after_the_forecast_date_never_enter_a_case():
    docs = [{"id": n, "quarter": q, "text": "Unemployment rose in the year because hiring fell in most sectors of the economy. " * 3} for n, q in (("old", 8000), ("in", 8010), ("last", 8011), ("late", 8012))]
    assert {c["document"] for c in er.chunks(docs, 8010)} == {"in", "last"}  # data up to 8010, reports up to the next quarter


def test_shap_of_the_ridge_adds_up_to_the_forecast_and_uses_only_known_targets():
    rng = np.random.default_rng(0)
    rows = [{"country": f"C{k % 6}", "end": 8000 + k // 6, "x": rng.normal(size=len(er.LABELS)), "y": 0.0} for k in range(360)]
    for r in rows:
        r["y"] = float(r["x"][0] + 0.1 * rng.normal())
    test = [r for r in rows if r["end"] == 8055]
    f, base, phi = er.forecast(rows, test, 8055)
    assert np.allclose(base + phi.sum(1), f) and phi.shape == (6, len(er.VARIABLES))
    late = [dict(r, y=99.0) if r["end"] + er.LEAD > 8055 else r for r in rows]
    assert np.allclose(er.forecast(late, test, 8055)[0], f)


@pytest.mark.parametrize("said, change, verdict", [("rise", 0.8, "confirmed"), ("fall", 0.8, "contradicted"), ("stable", 0.1, "confirmed"), ("stable", 0.8, "contradicted"), ("rise", 0.1, "contradicted"), ("not_stated", 0.8, "none"), ("rise", float("nan"), "none")])
def test_verdict_compares_what_the_report_says_with_the_data(said, change, verdict):
    assert er.verdict(said, change) == verdict


def test_an_answer_counts_only_with_a_verbatim_quote_and_its_number():
    text = "[R]\nThe unemployment rate rose over the year and is projected to reach 8.5 percent in 2013 after 7.9 percent this year."
    q = "is projected to reach 8.5 percent in 2013 after 7.9 percent this year"
    ok = {"document": "R", "quote": q}
    a = {"variables": {v: {"direction": "rise", **ok} if v == "total" else {"direction": "fall", "document": "R", "quote": "youth unemployment fell in every one of the regions"} for v in er.VARIABLES},
         "projection": {"next_year": 8.5, "this_year": 7.9, **ok}, "events": [{"event": "pandemic", **ok}, {"event": "fiscal_policy", "document": "R", "quote": "not in the text at all, sorry about that"}]}
    r = er.checked({"text": text}, a)
    assert r["said"]["total"] == "rise" and r["said"]["youth"] == "not_stated"
    assert r["projection"] == pytest.approx(0.6) and r["events"] == ["pandemic"]
    a["projection"]["next_year"] = 9.5
    assert er.checked({"text": text}, a)["projection"] is None


def test_backed_share_weights_by_shap_and_the_reference_is_the_same_year():
    phi = np.array([[3.0, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]])
    change = np.array([[1.0, 1, 0, 0, 0, 0], [-1, 1, 0, 0, 0, 0], [-1, -1, 0, 0, 0, 0]])
    said = np.array([["rise"] + ["not_stated"] * 5, ["fall"] + ["not_stated"] * 5, ["rise"] + ["not_stated"] * 5])
    own, other = er.backed(phi, change, said, np.array([2010, 2010, 2011]), np.array(["A", "B", "C"]))
    assert own.tolist() == [0.75, 0.5, 0.0]
    assert other[0] == 0.0 and other[1] == 0.0 and np.isnan(other[2])  # A read with B's report; C has no peer that year


def test_profiles_are_shares_and_group_test_moves_whole_economies():
    phi = np.abs(np.random.default_rng(0).normal(size=(40, len(er.VARIABLES))))
    c = np.repeat([f"C{k}" for k in range(8)], 5)
    p = er.profiles(phi, c)
    assert isinstance(p, pd.DataFrame) and np.allclose(p.sum(1), 1) and len(p) == 8
    sep = pd.DataFrame(np.vstack([np.eye(6)[0] + 0.01 * k * np.eye(6)[2] for k in range(4)] + [np.eye(6)[1] + 0.01 * k * np.eye(6)[2] for k in range(4)]), index=p.index)
    g = {f"C{k}": "X" if k < 4 else "Y" for k in range(8)}
    assert er.group_test(sep, g)["p"] < 0.05 < er.group_test(p, g)["p"]


def test_score_gives_the_gain_by_economy_and_places_events_without_moving_the_map():
    rng, V = np.random.default_rng(0), list(er.VARIABLES)
    cases, answers = [], {}
    for k in range(10):
        for y in range(2008, 2016):
            change = rng.choice([-1.0, 1.0], 6)
            i = f"C{k}-{y}"
            cases.append({"id": i, "country": f"C{k}", "group": "X" if k < 5 else "Y", "end": 4 * y + 2, "target": 0.5, "forecast": float(rng.normal()), "shap": rng.normal(size=6).tolist(), "change": change.tolist()})
            answers[i] = {"said": {v: "rise" if c > 0 else "fall" for v, c in zip(V, change)}, "projection": 0.4 if y > 2010 else None, "events": ["pandemic"] if y % 2 else []}
    s = er.score(cases, answers, draws=200)
    assert s["support"]["own"] == pytest.approx(1) and s["support"]["others"] < 0.6 and s["support"]["ci95"][0] > 0.3
    assert len(s["economies"]) == 10 and all(e["gain"] > 0.2 for e in s["economies"])
    bare = er.score(cases, {i: {**a, "events": []} for i, a in answers.items()}, draws=200)
    assert bare["map"]["xy"] == s["map"]["xy"] and "pandemic" in s["map"]["events"] and not bare["map"]["events"]


def _study(n_eco: int = 10, years=(2022, 2023, 2024)):
    """Economies whose reports repeat the data, in the format of the packets and of the raw answers."""
    rng, V = np.random.default_rng(1), list(er.VARIABLES)
    q = "every indicator moved in this direction over the year according to the survey"
    packets, raw = [], {}
    for k in range(n_eco):
        for y in years:
            change = rng.choice([-1.0, 1.0], 6)
            i = f"C{k}-{y}"
            packets.append({"id": i, "country": f"C{k}", "group": "X" if k < n_eco // 2 else "Y", "end": 4 * y + 2, "target": 0.5, "forecast": float(rng.normal()), "shap": rng.normal(size=6).tolist(), "change": change.tolist(), "text": f"[R]\n{q}"})
            raw[i] = {"variables": {v: {"direction": "rise" if c > 0 else "fall", "document": "R", "quote": q} for v, c in zip(V, change)}, "projection": {"this_year": None, "next_year": None, "document": "", "quote": ""}, "events": []}
    return packets, raw


def _silent(raw):
    return {i: {**a, "variables": {v: {"direction": "not_stated", "document": "", "quote": ""} for v in a["variables"]}} for i, a in raw.items()}


def test_declared_test_passes_only_if_each_reader_passes():
    packets, raw = _study()
    both = er.declared(packets, {"a": raw, "b": raw}, draws=200)
    assert both["pass"] and both["agreement"]["kappa"] == pytest.approx(1) and both["readers"]["a"]["support"]["ci95"][0] > 0
    assert both["combined"]["support"] == both["readers"]["a"]["support"]
    one = er.declared(packets, {"a": raw, "b": _silent(raw)}, draws=200)
    assert not one["pass"] and one["passes"] == {"a": True, "b": False}
    assert one["combined"]["support"]["own"] == 0  # a direction counts for both only when both readers verify it


def test_declared_test_refuses_an_incomplete_reading():
    packets, raw = _study()
    with pytest.raises(ValueError, match="b.*C0-2022"):
        er.declared(packets, {"a": raw, "b": {i: a for i, a in raw.items() if i != "C0-2022"}}, draws=20)


def test_read_sends_each_model_to_its_own_client_and_resumes(tmp_path, monkeypatch):
    packets, raw = _study(1)
    monkeypatch.setitem(er.ec.NAMES, "C0", "Country")
    calls = []
    for name in ("claude", "gpt"):
        monkeypatch.setitem(er.ec.ASK, name, lambda text, model, shape, name=name: calls.append((name, model)) or {"answer": {}, "models": [model]})
    for m in ("claude-opus-5-6", "gpt-6.3-astra", "gpt-6.3-astra"):
        er.read(packets, tmp_path / f"{m}.jsonl", m, 1)
    assert calls == [("claude", "claude-opus-5-6")] * 3 + [("gpt", "gpt-6.3-astra")] * 3


@pytest.mark.parametrize("extra", [[], ["--work", "w"], ["--output-dir", "o"]])
def test_other_years_cannot_write_over_the_historical_run(extra, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        er.main(["cases", "--years", "2022", "2023", *extra])
    assert "--work and --output-dir" in capsys.readouterr().err and not any(tmp_path.iterdir())


def test_cases_are_built_for_the_requested_years_only(tmp_path, monkeypatch):
    rows = [{"country": "C0", "group": "X", "end": 4 * y + 2, "x": np.zeros(len(er.LABELS)), "y": 0.0, "change": [0.0] * 6} for y in range(2005, 2026)]
    text = "Unemployment rose in the year because hiring fell in most sectors of the economy. " * 3
    monkeypatch.setattr(er, "panel_rows", lambda _: rows)
    monkeypatch.setattr(er.pd, "read_csv", lambda _: None)
    monkeypatch.setattr(er, "load_sources", lambda _: {"national": {"C0": [{"id": str(y), "quarter": 4 * y + 2, "text": text} for y in range(2005, 2026)]}})
    er.main(["cases", "--years", "2022", "2024", "--work", str(tmp_path / "w"), "--output-dir", str(tmp_path / "o")])
    assert [c["id"] for c in er.json.loads((tmp_path / "w/chunks.json").read_text())] == ["C0-2022", "C0-2024"]


def test_score_with_two_models_writes_the_declared_test(tmp_path):
    packets, raw = _study()
    (tmp_path / "w").mkdir(), (tmp_path / "o").mkdir()
    (tmp_path / "w/packets.json").write_text(er.json.dumps(packets))
    for m in ("a", "b"):
        (tmp_path / f"o/{m}.jsonl").write_text("".join(er.json.dumps({"id": i, "answer": a}) + "\n" for i, a in raw.items()))
    er.main(["score", "--work", str(tmp_path / "w"), "--output-dir", str(tmp_path / "o"), "--model", "a", "b"])
    s = er.json.loads((tmp_path / "o/summary.json").read_text())
    assert s["pass"] and s["readers"]["a"]["reading"] == {"model": "a", "answers": 30, "packets": 30, "verbatim": 1.0}


def test_map_leaves_a_cluster_of_one_case_without_a_biplot():
    phi = np.vstack([np.random.default_rng(0).normal(size=(40, 6)) + np.repeat([[0.0], [6.0]], 20, 0), np.full((1, 6), 90.0)])
    m = er.shap_map(phi)
    assert sorted(np.bincount(m["cluster"])) == [1, 20, 20] and len(m["biplots"]) == 2 and np.isfinite(m["xy"]).all()
