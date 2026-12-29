import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def wd():
    sys.path.insert(0, str(FOLDER))
    import wide
    yield wide
    sys.path.remove(str(FOLDER))


@pytest.fixture(scope="module")
def toy(wd):
    """Five series in four inputs and three groups; case 0 and past origins 1 to 3."""
    x = np.random.default_rng(0).normal(size=(4, 8, 5))
    d = {"x": x, "atoms": wd.qu.atoms(x), "names": ["A"], "regions": ["r"], "brk": np.zeros((4, 8)), "country": np.zeros(4, int), "region": np.zeros(4, int), "end": np.arange(4)}
    f = lambda z: np.stack([np.nan_to_num(z["x"][:, -1, 0] * z["x"][:, -1, 1] + z["x"][:, 3, 2] * z["x"][:, -1, 4] ** 2 + h * z["x"][:, 0, 3] * z["x"][:, -1, 1]) for h in range(4)], 1)  # noqa: E731
    owner, unions, back = np.array([0, 1, 1, 2, 3]), [[0], [1, 2], [3]], np.array([1, 2, 3])
    return d, f, owner, unions, lambda on: np.repeat(back[None], len(on), 0)


def test_the_parts_add_up_to_the_forecast(wd, toy):
    d, f, owner, unions, fill = toy
    phi, base, full = wd.parts(f, d, 0, fill, owner, unions)
    assert np.allclose(phi.sum((0, 1)) + base, full) and np.allclose(full, f({"x": d["x"][:1]})[0])


def test_the_inputs_of_a_group_add_up_to_its_shapley_value(wd, toy):
    d, f, owner, unions, fill = toy
    group = np.array([next(g for g, u in enumerate(unions) if k in u) for k in owner])
    v = {s: f({"x": np.where(np.array(s)[group], d["x"][:1], d["x"][1:])}).mean(0) for s in itertools.product((False, True), repeat=3)}
    want = np.zeros((3, 4))
    for g in range(3):
        for s in v:
            if not s[g]:
                want[g] += math.factorial(sum(s)) * math.factorial(2 - sum(s)) / 6 * (v[tuple(a or k == g for k, a in enumerate(s))] - v[s])
    phi = wd.parts(f, d, 0, fill, owner, unions)[0].sum(1)
    assert np.allclose(np.stack([phi[u].sum(0) for u in unions]), want)


def test_one_input_for_each_group_gives_the_values_of_the_text(wd, toy, monkeypatch):
    d, f, _, _, fill = toy
    owner = np.array([0, 1, 1, 2, 3])
    monkeypatch.setattr(wd.qu, "OWNER", owner), monkeypatch.setattr(wd.qu, "K", 4)
    monkeypatch.setattr(wd.qu, "OUTER", np.array([[o >> i & 1 for i in range(3)] for o in range(8)], bool))
    want = wd.qu.owen(f, d, np.array([0]), np.array([1, 2, 3]), wd.PIECES)[0]
    assert np.allclose(wd.parts(f, d, 0, fill, owner, [[0], [1], [2], [3]])[0], want)


def test_an_economy_without_flows_gets_no_part_from_them(wd, toy):
    d, f, owner, unions, fill = toy
    x = d["x"].copy()
    x[..., 4] = np.nan
    bare = d | {"x": x, "atoms": wd.qu.atoms(x)}
    phi, base, full = wd.parts(f, bare, 0, fill, owner, unions)
    short = wd.parts(f, bare, 0, fill, owner, unions[:2])
    assert not phi[3].any() and np.allclose(phi, short[0]) and np.allclose(base, short[1]) and np.allclose(full, short[2])


def test_the_layout_has_the_series_and_groups_of_psanh(wd):
    names, owner, unions, groups = wd.layout("D")
    assert len(owner) == 26 and len(names) == 19 and len(groups) == 8 and sorted(k for u in unions for k in u) == list(range(19))
    channels = [*wd.cm.CHANNELS, *wd.ip.ARMS["D"]]
    assert {c for c, k in zip(channels, owner) if names[k] == "job finding"} == {"p_UE", "p_IE"}
    assert len(wd.layout("B")[3]) == 6


def test_cases_with_flows_are_compared_with_origins_with_flows(wd):
    x = np.zeros((4, 8, 9))
    x[2:, :, 3:] = np.nan
    (full, i, pool), (bare, j, every) = wd.split({"x": x, "end": np.arange(4), "atoms": None}, np.array([0, 2]), 6)
    assert i.tolist() == [0] and pool.tolist() == [True, True, False, False] and j.tolist() == [2] and every.all()
    assert np.isnan(bare["x"][:, :, 3:]).all() and np.isfinite(bare["x"][:, :, :3]).all()
    assert len(wd.split({"x": x, "end": np.arange(4), "atoms": None}, np.array([0, 2]), 6, np.array([0, 1]))) == 1  # too few origins with flows: none is used


def test_the_six_inputs_are_read_as_in_the_text(wd):
    if not (wd.rb.STORE / "2025.npz").exists():
        pytest.skip("needs the stored parts")
    import triad as tr

    _, sure, kept = wd.marks(wd.six())
    import quarters_read as qr
    import robust_read as rr
    q, s = qr.load(), rr.load()
    want = tr.kept(qr.value(q), q["idx"], [(s[f"{n}_idx"], (s[f"{n}_trees_owen"] + s[f"{n}_timexer_owen"]) / 2) for n in tr.OTHERS])
    assert (kept == want).all()
    assert (sure == tr.confirmed(tr.readings(q), qr.value(q), ("trees exact", "trees path", "transformer exact", "transformer path"))).all()


def test_the_stored_reading_is_whole(wd):
    import json

    out = json.loads((FOLDER / "wide.json").read_text())
    for a in ("D",):
        # the trees fitted again for the explanation differ from the stored ones in Cyprus 2015 alone, by 0.02 points in the mean
        assert out[a]["largest residual of the sum"] < 1e-5 and out[a]["cases away from the stored forecasts"] <= 1 and out[a]["largest distance to the stored forecasts"] < 0.02
        weight = {n: v["weight"] for n, v in out[a]["by input"].items()}
        assert list(weight) == wd.layout(a)[0] and sum(weight.values()) == pytest.approx(1)
        assert sum(weight[n] for n in weight if n in wd.NEW) == pytest.approx(out[a]["weight of the new inputs"]["value"])
        # with 26 series the reasons of the first six inputs lose more stability than the 0.05 accepted beforehand; the paper says so
        assert list(out["rule"][a].values()) == [True, True, False]
