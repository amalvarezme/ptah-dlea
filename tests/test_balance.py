import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"
sys.path.insert(0, str(HERE))
import balance as bl  # noqa: E402


def test_the_frontier_keeps_the_points_that_no_other_improves():
    assert bl.frontier({"a": (1, 3), "b": (2, 2), "c": (3, 1), "worse than b": (2, 3), "far": (4, 4)}) == ["a", "b", "c"]


def test_the_stored_balance_repeats_its_sources():
    b, m, s = (json.loads((HERE / f).read_text()) for f in ("balance.json", "modern.json", "sizes.json"))
    for k, r in b["forecasters"].items():
        assert r["path"] == m["held out"]["path"]["mae"][k] and r["parameters"] == s[k]["parameters"]
    assert b["frontier"] == {"size and one quarter": ["PTAH", "PSANH", "TabICLv2", "TSMixer", "SARIMA"], "size and path": ["PTAH", "PSANH", "SARIMA"], "path and stable reasons": ["PTAH", "SARIMA"]}


def test_the_advantage_is_the_difference_of_the_stable_shares_over_reasons_that_exist():
    country, year = np.repeat(np.arange(6), 4), np.tile(np.arange(4), 6)
    real, all_kept = np.ones((24, 2), bool), np.ones((24, 2), bool)
    half = all_kept & (np.arange(2) == 0)
    got = bl.advantage((real, all_kept), (real, half), country, year)
    assert got["value"] == 0.5 and got["both"] == [0.5, 0.5]
    absent = real & (np.arange(2) == 0)  # the reason that changes sign does not exist, so it does not count
    assert bl.advantage((real, all_kept), (absent, half), country, year)["value"] == 0
