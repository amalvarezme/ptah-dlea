import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"
sys.path.insert(0, str(HERE))
import balance as bl  # noqa: E402


def test_the_frontier_keeps_the_points_that_no_other_improves():
    assert bl.frontier({"a": (1, 3), "b": (2, 2), "c": (3, 1), "worse than b": (2, 3), "far": (4, 4)}) == ["a", "b", "c"]


def test_the_stored_balance_repeats_its_sources():
    b, m, s = (json.loads((HERE / f).read_text()) for f in ("balance.json", "modern.json", "sizes.json"))
    for k, r in b["forecasters"].items():
        assert r["path"] == m["held out"]["path"]["mae"][k] and r["parameters"] == s[k]["parameters"]
    assert b["frontier"] == {"size and one quarter": ["PTAH", "PSANH", "SARIMA"], "size and path": ["PTAH", "PSANH", "SARIMA"], "path and stable reasons": ["PTAH"]}
