import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"
sys.path.insert(0, str(HERE))
pytest.importorskip("torch")
import accuracy as a  # noqa: E402


def test_a_path_belongs_to_a_period_only_with_its_four_targets():
    q = lambda y, k: f"AUT|{4 * y + k - 1}"  # noqa: E731  origin in quarter k of year y
    assert a.inside(q(2019, 4), (2020, 2021), 1) and a.inside(q(2019, 4), (2020, 2021), 4)
    assert not a.inside(q(2019, 3), (2020, 2021), 1)
    assert a.inside(q(2021, 3), (2020, 2021), 1) and not a.inside(q(2021, 1), (2020, 2021), 4)


def test_differences_use_common_cells_and_count_economies():
    x, y = {"A|1": 1., "A|2": 1., "B|1": 3., "C|1": 9.}, {"A|1": 2., "A|2": 2., "B|1": 2.}
    r = a.minus(x, y)
    assert r["cells"] == 3 and r["of"] == 2 and r["lower in"] == 1 and np.isclose(r["value"], -1 / 3)
    assert set(a.common({"x": x, "y": y})["x"]) == set(y)


def test_a_path_without_an_outcome_is_not_scored():
    e = {"m": {"A|1": np.array([1., 2, 3, np.nan]), "A|2": np.ones(4)}}
    v = a.views(e)
    assert v["one quarter"]["m"] == {"A|1": 1., "A|2": 1.} and v["path"]["m"] == {"A|2": 1.}


def test_the_stored_reading_agrees_with_the_table_of_the_text():
    import json

    new, old = json.loads((HERE / "accuracy.json").read_text())["held out"], json.loads((HERE / "full_psanh.json").read_text())["same cut"]
    for v in ("one quarter", "path"):
        for m, e in old[v]["mae"].items():
            assert np.isclose(new[v]["error"]["PTAH" if m == a.ps.OURS else m], e, atol=1e-6), (v, m)
