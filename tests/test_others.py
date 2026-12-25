import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def ri():
    sys.path.insert(0, str(FOLDER))
    import others
    if not (others.STORE / "rivals-2024.npz").exists():
        pytest.skip("needs the exported weights")
    yield others
    sys.path.remove(str(FOLDER))


@pytest.fixture(scope="module")
def fold(ri):
    d, m = ri.ad.samples(), ri.model(2024)
    idx = ri.ad.cases(d, m, 2024, True)
    return d, m, idx, ri.ad.tables(d, m)[0][d["country"][idx], d["end"][idx]]


@pytest.mark.parametrize("name", ["801", "802", "803", "ridge"])
def test_our_functions_repeat_the_forecasts_of_the_refits(ri, fold, name):
    d, m, idx, r = fold
    f = (ri.ridge(d, m) if name == "ridge" else ri.lstnet(d, m, int(name)))[0]
    got = f({k: d[k][idx] for k in ("x", "country", "end")})
    assert np.abs(got - m[f"forecast|{name}"][r]).max() < 1e-4


@pytest.mark.parametrize("name", ["801", "ridge"])
def test_the_parts_add_up_and_a_linear_model_has_one_explanation(ri, fold, name):
    import wide as wd
    d, m, idx, _ = fold
    f, path = ri.ridge(d, m) if name == "ridge" else ri.lstnet(d, m, 801)
    out = wd.explain(d, 2024, (2,), idx[:2], wd.layout("D"), f, path, ("stored",), 4096)
    change = out["forecast"] - out["base"]
    assert np.abs(out["stored"].sum((1, 2)) - change).max() < 1e-4
    assert np.abs(out["path"].sum((1, 2)) - change).max() < (1e-4 if name == "ridge" else .05)
    if name == "ridge":
        assert np.abs(out["path"].sum(2) - out["stored"].sum(2)).max() < 1e-4  # inputs
        print(np.abs(out["path"] - out["stored"]).max())
