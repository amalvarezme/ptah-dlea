"""Shapley values by group of inputs of a multi-output forecaster."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture()
def sh(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    import shapley

    yield shapley
    for name in ("shapley", "common"):
        sys.modules.pop(name, None)


@pytest.fixture()
def data(sh):
    rng, n = np.random.default_rng(0), 12
    c = len(sh.cm.CHANNELS)
    return {"x": rng.normal(size=(n, sh.cm.L, c)), "brk": np.zeros((n, sh.cm.L), bool), "y": rng.normal(size=(n, sh.cm.H)), "country": np.arange(n), "region": np.arange(n) % 2,
            "end": np.full(n, 42), "future": rng.normal(size=(n, sh.cm.H, c)), "names": list("abcdefghijkl"), "regions": ["r", "s"]}


def test_values_of_a_linear_forecaster_are_its_terms(sh, data):
    idx, back = np.arange(4), np.arange(4, 12)
    w = np.random.default_rng(1).normal(size=(sh.cm.L, len(sh.cm.CHANNELS), sh.cm.H))
    own = 5. * data["country"][:, None]
    z = sh.mixtures(data, idx, back)
    phi, base = sh.values(np.einsum("ntc,tch->nh", z["x"], w) + 5. * z["country"][:, None], len(idx), len(back))
    term = np.einsum("ntc,tch->nch", data["x"], w)
    want = np.stack([(term[idx] - term[back].mean(0))[:, sh.OWNER == g].sum(1) for g in range(sh.K)], 1)
    assert np.allclose(phi, want)
    assert np.allclose(base, own[idx] + term[back].sum(1).mean(0))


def test_an_interaction_is_shared_and_the_values_add_up(sh, data):
    idx, back = np.arange(3), np.array([5])
    f = lambda x: np.repeat((x[:, -1, 0] * x[:, -1, 1])[:, None], sh.cm.H, 1)
    phi, base = sh.values(f(sh.mixtures(data, idx, back)["x"]), len(idx), 1)
    a, b, p, q = data["x"][idx, -1, 0], data["x"][idx, -1, 1], data["x"][5, -1, 0], data["x"][5, -1, 1]
    assert np.allclose(phi[:, 0, 0], ((a - p) * q + (a - p) * b) / 2)
    assert np.allclose(phi[:, 2:], 0)
    assert np.allclose(base + phi.sum(1), f(data["x"][idx]))


def test_background_holds_only_past_third_quarters(sh, data, monkeypatch):
    data["end"] = 4 * np.array([9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11]) + np.array([2, 1, 2, 2, 2, 2, 0, 1, 2, 2, 2, 2])
    back = sh.background(data, 11)
    assert set(back) == {0, 2, 3, 4, 5, 8, 9}
    assert (data["end"][back] + 1 < 44).all()


def test_a_profile_that_economies_keep_is_reported_as_stable(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    before = set(sys.modules)
    import explain

    n, years = 6, np.arange(2012, 2020)
    own = np.random.default_rng(0).dirichlet(np.ones(6), n)
    e = {"country": np.repeat(list("abcdef"), len(years)), "year": np.tile(years, n), "group": np.repeat(["r", "r", "r", "s", "s", "s"], len(years))}
    p = explain.profile(e, np.repeat(own, len(years), 0) * 2, years)
    for name in set(sys.modules) - before:
        if str(HERE.parent) in str(getattr(sys.modules[name], "__file__", "")):
            sys.modules.pop(name)
    assert p["group_test"]["same_economy_other_years"] == pytest.approx(1)
    assert np.allclose(p["economies"]["c"], own[2])
    assert np.allclose(p["regions"]["s"], own[3:].mean(0))
