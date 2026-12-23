from __future__ import annotations

import numpy as np
import pytest

from FG_TPL_Benchmark import analogy_context as ac
from FG_TPL_Benchmark.episode_causes import NONE


def pair(country, end, flag, near, proto="GRC-8060"):
    return {"id": f"{country}-{end}", "country": country, "end": end, "margin_stability": flag, "conjunctive": False, "prototype": proto, "nearest": near}


def test_nearest_windows_leave_out_the_own_economy_and_keep_the_order_of_distance():
    hist = [{"country": c, "end": e, "shape": np.array(s, float)} for c, e, s in (("AAA", 1, [0, 0]), ("BBB", 2, [0, 1]), ("CCC", 3, [0, 3]), ("DDD", 4, [0, 2]))]
    assert ac.nearest({"country": "AAA", "shape": np.zeros(2)}, hist, 2) == ["BBB-2", "DDD-4"]


def test_match_share_skips_neighbours_without_label_and_episodes_without_label():
    lab = {"AAA-9": "x", "B-1": "x", "C-1": "y", "D-1": NONE, "E-9": NONE}
    assert ac.match_share("AAA-9", ["B-1", "C-1", "D-1"], lab) == 0.5
    assert np.isnan(ac.match_share("E-9", ["B-1"], lab)) and np.isnan(ac.match_share("AAA-9", ["D-1"], lab))


def test_chance_uses_historical_windows_of_other_economies_only():
    lab = {"AAA-9": "x", "AAA-1": "x", "B-1": "y", "C-1": "x"}
    assert ac.expected_match("AAA-9", ["AAA-1", "B-1", "C-1"], lab) == 0.5


def test_majority_origin_needs_two_verified_quotes():
    text = "[R]\nReport says exports fell and output shrank in all regions."
    a = lambda c, q="exports fell and output shrank in all regions": {"origin": {"cause": c, "document": "R", "quote": q}}  # noqa: E731
    assert ac.majority({"text": text}, [a("external_demand_trade"), a("external_demand_trade"), a("pandemic")]) == "external_demand_trade"
    assert ac.majority({"text": text}, [a("pandemic"), a("pandemic", "words that nobody wrote in this text")]) == ac.SPLIT
    assert ac.majority({"text": text}, [a(NONE), a(NONE), a("pandemic")]) == NONE


def test_effect_recovers_a_planted_difference():
    rng, pairs, lab = np.random.default_rng(0), [], {"H-1": "x", "H-2": "y"}
    for c in "ABCDEFGHIJKLMNOP":
        for e in range(8092, 8104):
            f = bool(rng.random() < 0.4)
            lab[f"{c}-{e}"] = "x" if f else "y"
            pairs.append(pair(c, e, f, ["H-1"]))
    y = np.array([ac.match_share(p["id"], p["nearest"], lab) for p in pairs])
    r = ac.contrast(pairs, y, "margin_stability", n_boot=199)
    assert r["controlled"]["estimate"] == pytest.approx(1) and r["controlled"]["ci95"][0] > 0
    assert (r["reported"], r["refused"], r["raw"]["estimate"]) == (1, 0, 1)


def test_quarter_only_interval_resamples_economies():
    rng = np.random.default_rng(3)
    pairs = [pair(f"C{c}", e, bool((c + e) % 2), []) for c in range(8) for e in range(4)]
    y = rng.random(len(pairs))
    lo, hi = ac.contrast(pairs, y, "margin_stability", n_boot=199)["quarter"]["ci95"]
    assert lo < hi
