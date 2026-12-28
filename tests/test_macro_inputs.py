"""GDP and prices as inputs: nothing later than the origin, gaps masked, exact values that add up."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"
sys.path.insert(0, str(CODE))
gdp = pytest.importorskip("gdp")
import macro  # noqa: E402

needs_data = pytest.mark.skipif(not (macro.RAW / "hicp_minr.json").exists(), reason="prices not downloaded")


def test_a_quarter_with_a_missing_month_stays_missing():
    assert macro.quarterly({0: 1.0, 1: 2.0, 2: 3.0, 3: 5.0, 5: 5.0}) == {0: 2.0}


def test_the_parts_add_up_and_agree_with_the_seven_player_code():
    v = np.random.default_rng(0).normal(size=(128, 4))
    ours = macro.shapley(v)
    assert np.allclose(ours.sum(0), v[-1] - v[0]) and np.allclose(ours, gdp.shapley(v))


@needs_data
def test_each_window_holds_the_growth_of_its_own_quarters():
    d, g, p = macro.data("GP"), macro.output(), macro.prices()
    late = macro.data("L")
    assert set(d["names"]) <= set(g) and set(d["names"]) <= set(p)
    for i in range(0, len(d["end"]), 97):
        name, end = d["names"][d["country"][i]], d["end"][i]
        for t in range(d["x"].shape[1]):
            q = end - d["x"].shape[1] + 1 + t
            for got, want in ((d["x"][i, t, -2], g[name].get(q, np.nan)), (d["x"][i, t, -1], p[name].get(q, np.nan)), (late["x"][i, t, -2], g[name].get(q - 1, np.nan))):
                assert np.isclose(got, want, equal_nan=True)
    assert np.array_equal(d["x"][..., :-2], macro.data("A")["x"], equal_nan=True)


@pytest.mark.skipif(not (CODE / "macro.json").exists(), reason="not read yet")
def test_the_reading_covers_the_panel():
    r = json.loads((CODE / "macro.json").read_text())
    assert min(r["share of windows with the value at the origin"].values()) > 0.95
