from __future__ import annotations

import numpy as np
import pytest

from FG_TPL_Benchmark import episode_causes as ec
from FG_TPL_Benchmark import source_agreement as sa

PROSE = "Economic activity and GDP growth slowed because exports to the main partners fell and unemployment rose in every region. "


def doc(name, quarter, text=PROSE):
    return {"id": name, "quarter": quarter, "text": text}


def test_packets_leave_out_documents_dated_after_the_window():
    docs = [doc("before", 8019), doc("inside", 8024, PROSE.replace("exports", "sales")), doc("after", 8028, "A recovery of GDP followed when orders returned, and unemployment came down again in the services sector.")]
    text, used = sa.packet(docs, 8020, 8027)
    assert used == ["inside"] and "orders" not in text
    assert "after" in ec.packet_text(docs, 8020, 8027, macro=True)[1]  # the earlier studies still admit four more quarters


def test_a_source_is_usable_only_with_enough_text_on_activity():
    assert sa.usable(PROSE * 40)
    assert not sa.usable(PROSE)
    assert not sa.usable("Unemployment rose in every region because hiring fell. " * 100)
    assert sa.usable("Unemployment rose in every region because hiring fell. " * 100, "COL") and not sa.usable(PROSE, "COL")


def frame():
    out = [{"country": c, "period": p, "start": e - 7, "end": e, "eligible": True}
           for c in ("AUT", "BEL", "COL", "DEU") for p, r in (("historical", range(8030, 8062)), ("recent", range(8092, 8104))) for e in r]
    return out


def test_sample_keeps_windows_of_an_economy_disjoint_and_takes_every_disjoint_colombian_one():
    s = sa.draw(frame(), 12, seed=1)
    assert len(s) == 12 and s == sa.draw(frame(), 12, seed=1)
    for c in ("AUT", "BEL", "COL", "DEU"):
        ends = sorted(w["end"] for w in s if w["country"] == c)
        assert all(b - a >= 8 for a, b in zip(ends, ends[1:]))
        assert {w["period"] for w in s if w["country"] == c} == {"historical", "recent"}
    assert len([w for w in s if w["country"] == "COL"]) == len(sa.disjoint([w for w in frame() if w["country"] == "COL"])) == 6


def test_each_window_gives_one_packet_per_source_and_decoys_carry_another_economy():
    sources = {f: {c: [doc(f"{f} {c} {q}", q, PROSE.replace("exports", f"{f}{c}{q}") * 30) for q in range(8020, 8104)] for c in ("AUT", "BEL")} for f in sa.SOURCES}
    windows = [{"country": c, "period": "historical", "start": 8020, "end": 8027, "eligible": True} for c in ("AUT", "BEL")]
    p = sa.build_packets(windows, sources, n_decoy=1)
    real = [x for x in p if not x["decoy"]]
    assert sorted(x["id"] for x in real) == ["AUT-8027-international", "AUT-8027-national", "BEL-8027-international", "BEL-8027-national"]
    assert all(d.startswith(f"{x['source']} {x['country']}") for x in real for d in x["documents"])
    decoys = [x for x in p if x["decoy"]]
    assert len(decoys) == 2 and all(x["text_country"] != x["country"] and x["documents"][0].startswith(x["source"]) for x in decoys)
    assert "national" not in ec.prompt({**real[0], "text": ""}).lower()  # the prompt does not say which source it is


def answers(packets, label):
    """One verified answer per packet; `label` maps a packet to a cause."""
    out = {}
    for p in packets:
        c = label(p)
        q = {"cause": c, "document": "" if c == ec.NONE else "R", "quote": "" if c == ec.NONE else "exports fell and output shrank in all regions"}
        out[p["id"]] = {"direction": "rise", "proximate": q, "origin": q}
    return {n: out for n in ("a", "b", "c")}


def packets(n=16):
    out = []
    for k in range(n):
        for s in sa.SOURCES:
            out.append({"id": f"C{k:02d}-{8092 + k % 3}-{s}", "window": f"C{k:02d}-{8092 + k % 3}", "country": f"C{k:02d}", "end": 8092 + k % 3, "period": "recent",
                        "source": s, "decoy": False, "text": "[R]\nReport says exports fell and output shrank in all regions."})
    return out


CAUSES = ("pandemic", "external_demand_trade", "fiscal_policy", "commodity_prices")


def test_agreement_of_the_two_sources_passes_and_noise_or_one_common_cause_does_not():
    p = packets()
    good = sa.score(p, answers(p, lambda x: CAUSES[int(x["country"][1:]) // 3 % 4]), n_boot=199)
    assert good["kappa"] == pytest.approx(1) and good["joint_coverage"] == 1 and good["decision"] == "go"
    by_date = sa.score(p, answers(p, lambda x: CAUSES[x["end"] % 4]), n_boot=199)
    assert by_date["kappa"] == pytest.approx(1) and by_date["own_minus_same_date"]["estimate"] > 0
    rng = np.random.default_rng(0)
    noise = {x["id"]: CAUSES[int(rng.integers(4))] for x in p}
    bad = sa.score(p, answers(p, lambda x: noise[x["id"]]), n_boot=199)
    assert bad["decision"] == "discard" and bad["kappa"] < 0.6
    same = sa.score(p, answers(p, lambda x: "pandemic"), n_boot=199)
    assert same["own_minus_same_date"]["estimate"] == 0 and same["decision"] == "inconclusive"  # one label: kappa is undefined


def test_windows_without_a_label_in_one_source_lower_coverage_and_leave_the_kappa():
    p = packets()
    r = sa.score(p, answers(p, lambda x: ec.NONE if x["source"] == "national" and int(x["country"][1:]) < 9 else CAUSES[int(x["country"][1:]) % 4]), n_boot=199)
    assert r["joint_coverage"] == 7 / 16 and r["n_both"] == 7 and r["kappa"] == pytest.approx(1)
    assert not r["criteria"]["joint_coverage_at_least_0.5"] and r["decision"] == "inconclusive"


def test_a_missing_answer_stops_the_scoring():
    p = packets()
    a = answers(p, lambda x: "pandemic")
    a["b"] = {k: v for k, v in a["b"].items() if k != p[0]["id"]}
    with pytest.raises(ValueError, match="answers are missing"):
        sa.score(p, a, n_boot=9)


def test_bank_reports_enter_the_packets_and_the_declared_sources_stay_reproducible(tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "load_corpus", lambda root: {})
    for folder, name in (("national", "COL_2005-06_office"), ("national3", "COL_2005-07_council"), ("national-bank", "COL_2005-08_bank")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / f"{name}.plain").write_text(PROSE)
    ids = lambda **k: {d["id"].split()[-1] for d in sa.load_sources(tmp_path, **k)["national"]["COL"]}  # noqa: E731
    assert ids() == {"office", "council", "bank"}
    assert ids(national=sa.DECLARED) == {"office", "council"}


def test_the_sensitivity_leaves_out_only_the_windows_that_the_amendment_changed(monkeypatch):
    p = packets()
    monkeypatch.setattr(sa, "CHANGED", (p[0]["window"], p[2]["window"]))
    a = answers(p, lambda x: CAUSES[int(x["country"][1:]) // 3 % 4])
    assert sa.score(p, a, n_boot=9)["n_windows"] == 16
    r = sa.without_changed(p, a, n_boot=9)
    assert r["n_windows"] == 14 and "decision" not in r
