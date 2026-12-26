import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
pytest.importorskip("torch")
import gate as g  # noqa: E402


def toy(n=600, seed=0):
    """Member 2 is exact where the first feature after the horizons is positive, member 0 where it is negative."""
    r = np.random.default_rng(seed)
    x = np.column_stack([np.eye(4)[r.integers(0, 4, n)], r.normal(size=(n, 2))])
    y = r.normal(size=n)
    f = np.column_stack([y + r.normal(size=n) * (x[:, 4] > 0) * 2, y + 1, y + r.normal(size=n) * (x[:, 4] < 0) * 2])
    return x, f, y


@pytest.mark.parametrize("hidden", (0, 8))
def test_the_gate_finds_the_member_that_fits_each_observation(hidden):
    x, f, y = toy()
    w = g.gate(x, f, y, .003, hidden)(x)
    assert np.allclose(w.sum(1), 1, atol=1e-5) and (w >= 0).all()
    up = x[:, 4] > .5
    assert w[up, 2].mean() > .6 and w[~up & (x[:, 4] < -.5), 0].mean() > .6
    assert np.abs((w * f).sum(1) - y).mean() < .8 * np.abs(f.mean(1) - y).mean()


def test_a_strong_penalty_gives_equal_weights():
    x, f, y = toy()
    assert np.abs(g.gate(x, f, y, 100.)(x) - 1 / 3).max() < .02


def test_strength_of_a_season():
    t = np.arange(60)
    r = np.random.default_rng(0).normal(size=60)
    assert g.strength(np.tile([0., 2., 1., 3.], 15) + .01 * r) > .95
    assert g.strength(np.cumsum(r)) < .4
    assert g.strength(t[:5].astype(float)) == 0


def small(seed=0):
    r = np.random.default_rng(seed)
    c, e = (a.ravel() for a in np.meshgrid(np.arange(6), np.arange(4 * 2012, 4 * 2026), indexing="ij"))
    n = len(c)
    y = r.normal(size=(n, 4))
    return {"f": y[:, None] + r.normal(size=(n, 3, 4)), "y": y, "s": np.ones(n), "end": e, "country": c, "strength": r.random(n), "move": r.random(n), "missing": r.random(n), "years": np.full(n, 10.)}


def test_nothing_dated_after_the_cut_changes_a_weight():
    a, year = small(), 2018
    b = {k: v.copy() for k, v in a.items()}
    due = b["end"][:, None] + np.arange(1, 5)
    b["y"][due >= 4 * year] = 50.
    for p in (a, b):
        p["recent"] = g.recent(p)
    first = a["end"] == 4 * year - 1
    assert np.allclose(a["recent"][first], b["recent"][first])
    for of in (g.learned, g.followed):
        assert np.allclose(of(a)[0][first], of(b)[0][first], atol=1e-6)


def test_the_views_of_a_comparison():
    p = small()
    err = {"C0": np.ones(p["y"].shape), "x": np.full(p["y"].shape, .75)}
    cells = np.ones(p["y"].shape, bool)
    cells[0, 3] = False
    out = g.compare(p, err, cells, ("C0",))["x"]
    assert out["error"] == .75 and all(abs(v["value"] + .25) < 1e-12 and np.allclose(v["both"], -.25) for v in out["minus"]["C0"].values())
