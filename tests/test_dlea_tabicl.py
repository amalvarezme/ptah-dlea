import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"
sys.path.insert(0, str(HERE))
pytest.importorskip("torch")
import dlea_tabicl as dt  # noqa: E402
import modern as mo  # noqa: E402
import quarters as qu  # noqa: E402
import sizes  # noqa: E402
import wide as wd  # noqa: E402

stored = pytest.mark.skipif(not mo.DATA.exists(), reason="needs the cache")
RNG = np.random.default_rng(0)


def test_windows_and_pieces_are_those_of_the_other_forecasters():
    x = RNG.normal(size=(60, 8, 5))
    x[RNG.random(x.shape) < .1] = np.nan
    a, b, on = [q[:30] for q in qu.atoms(x)], [q[30:] for q in qu.atoms(x)], RNG.random((30, 8, 5)) < .5
    assert np.array_equal(dt.build(a, b, on), qu.build(a, b, on), equal_nan=True)
    assert dt.PIECES == wd.PIECES


def test_both_methods_give_the_parts_of_a_linear_model_and_add_up():
    owner, played = np.array([0, 0, 1, 2]), [[0, 1], [2]]
    x, slopes = RNG.normal(size=(5, 8, 4)), RNG.normal(size=(8, 4))
    f = lambda z: (z * slopes).sum((1, 2))  # noqa: E731
    atoms = qu.atoms(x)
    far, near = [a[[0]] for a in atoms], [a[1:] for a in atoms]
    on, back, at = dt.sets(owner, played)
    r, u = 4, len(on)
    v = f(dt.build([np.repeat(a, u * r, 0) for a in far], [np.tile(a, (u, *[1] * (a.ndim - 1))) for a in near], np.repeat(on, r, 0))).reshape(u, r).mean(1)
    exact, path = dt.nested(v, back, at, 3), dt.along(f(dt.grid(near, far, owner, 3)), r, 3)
    assert np.allclose(exact, path) and np.isclose(exact.sum(), f(x[:1])[0] - f(x[1:]).mean())


def test_the_detour_is_zero_for_a_steady_path_and_counts_the_way_back():
    c = np.array([[[0., 1., 2.]], [[0., 3., 2.]]])
    assert dt.detour(c).tolist() == [0., 2.]


def test_a_run_with_values_that_are_not_finite_stops_and_stores_nothing(tmp_path):
    file = tmp_path / "1-0.npz"
    with pytest.raises(RuntimeError, match="not finite: path"):
        dt.keep(file, value=np.ones(2), path=np.array([1., np.nan]))
    assert not file.exists()
    dt.keep(file, value=np.ones(2), path=np.zeros(2))
    assert np.load(file)["value"].tolist() == [1., 1.]


@stored
def test_the_trial_explains_every_economy_of_the_quarter_from_known_origins():
    d = dt.data()
    names, _, cases = dt.plan(d)
    assert len(cases) == 28 and len(names) == 19
    for q, first, _ in cases.values():
        assert len(first) == 16 and d["end"][first].max() <= 4 * dt.YEAR - 2


def test_a_tree_counts_its_leaves_and_two_numbers_for_each_split():
    nodes = np.array([(0,), (1,), (0,), (1,), (1,)], dtype=[("is_leaf", "u1")])
    assert sizes.forest([SimpleNamespace(_predictors=[[SimpleNamespace(nodes=nodes)]])]) == {"trees": 1, "leaves": 3, "parameters": 7}


def test_the_stored_sizes_add_up():
    s = json.loads((HERE / "sizes.json").read_text())
    for k in ("PTAH", "PSANH", "TSMixer", "Pooled LSTNet"):
        assert s[k]["parameters"] == s[k]["networks"] * s[k]["one network"] + s[k].get("trees", {}).get("parameters", 0) + s[k].get("SARIMA", 0)
    assert s["PTAH"]["trees"]["leaves"] == s["PTAH"]["trees"]["trees"] * 8


@pytest.mark.skipif(not (HERE / "dlea_tabicl.json").exists(), reason="needs the results of the trial")
def test_the_exact_parts_of_every_forecaster_add_up_to_its_forecast():
    r = json.loads((HERE / "dlea_tabicl.json").read_text())
    for q in (r, *r["other horizons"].values()):
        assert q["cases"] == 28 and all(v["gap of the exact parts"] < 1e-6 for v in q["forecasters"].values())
        assert q["distance to the forecast of the accuracy table"]["largest"] < .05  # the forecaster explained is the one of the table
        assert q["smallest distance between two estimators"] > .01


def test_each_horizon_has_its_own_file_and_four_quarters_keeps_the_first_name():
    assert [dt.place(93, 1, h).name for h in range(4)] == ["93-1-h1.npz", "93-1-h2.npz", "93-1-h3.npz", "93-1.npz"]
