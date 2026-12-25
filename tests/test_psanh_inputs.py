import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def ip():
    sys.path.insert(0, str(FOLDER))
    import inputs
    yield inputs
    sys.path.remove(str(FOLDER))


def sample(ip):
    keys = [(c, q) for c in ("AAA", "BBB") for q in range(20)]
    s = pd.DataFrame({"a": [q + 100 * (c == "BBB") for c, q in keys], "b": [-q for _, q in keys]}, index=pd.MultiIndex.from_tuples(keys, names=["country", "quarter"]))
    return {"x": np.zeros((2, 8, 3)), "country": np.array([0, 1]), "end": np.array([10, 25]), "names": ["AAA", "BBB"]}, s


def test_the_new_series_end_at_the_origin_and_gaps_stay_empty(ip):
    d, s = sample(ip)
    x = ip.add(d, s, ("a", "b"))["x"]
    assert x.shape == (2, 8, 5) and x[0, :, 3].tolist() == list(range(3, 11)) and x[0, -1, 4] == -10
    assert x[1, 0, 3] == 118 and np.isnan(x[1, 2:, 3]).all()  # quarters 18 and 19 are the last with data
    assert d["x"].shape == (2, 8, 3)


def test_the_placebo_takes_the_series_of_the_other_economy(ip):
    d, s = sample(ip)
    assert ip.add(d, s, ("a",), {"AAA": "BBB", "BBB": "AAA"})["x"][0, -1, 3] == 110


def test_an_arm_must_pass_the_three_conditions(ip):
    g = lambda v, hi, new: {"2012-2021": {"value": v, "both": [v - .02, hi]}, "2022-2025": {"value": new, "both": [0, 0]}}
    got = ip.verdict({"B": g(-.02, -.001, .004), "C": g(-.02, .001, 0), "D": g(-.02, -.001, .006), "E1": g(-.01, 0, 0), "E2": g(0, 0, 0)})
    assert got == {"B": True, "C": False, "D": False}
    assert not ip.verdict({k: g(-.02, -.001, 0) for k in ("B", "C", "D")} | {"E1": g(-.03, 0, 0), "E2": g(0, 0, 0)})["B"]


def test_the_stored_result_keeps_the_six_inputs(ip):
    import json
    r = json.loads((ip.HERE / "inputs.json").read_text())
    assert max(r["largest distance of arm A to the stored forecasts"].values()) == 0
    assert not any(r["adopted by the rule"].values()) and r["adopted by the rule"] == ip.verdict(r["path"]["mean"])
