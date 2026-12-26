import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def un():
    sys.path.insert(0, str(FOLDER))
    import uncertainty
    yield uncertainty
    sys.path.remove(str(FOLDER))


@pytest.fixture
def toy(un):
    """Six economies of two groups in sixty quarters; errors twice as large in the second group."""
    r, end, co = np.random.default_rng(0), np.repeat(np.arange(60), 6), np.tile(np.arange(6), 60)
    y = r.normal(size=(360, 4)) * np.where(co < 3, 1, 2)[:, None]
    wide = np.where(co < 3, 1., 2.)[:, None] * np.ones(4)
    return {"point": np.zeros((360, 4)), "y": y, "s": np.where(co < 3, 1., 2.), "gap": np.abs(r.normal(size=(360, 4))), "end": end, "country": co, "group": (co >= 3).astype(int), "low": -wide, "high": wide}


def test_the_quantile_leaves_room_for_the_new_error(un):
    e = np.arange(1., 20.)
    assert un.rank(e) == 18 and un.rank(e[:8]) == np.inf and un.rank(e, 1) == np.inf
    assert un.rank(e, w=np.ones(19)) == un.rank(e)


def test_the_score_adds_the_penalty_only_outside(un):
    assert np.allclose(un.score(np.zeros(3), np.ones(3), np.array([.5, 1.1, -.2])), [1, 3, 5])


@pytest.mark.parametrize("kind", ["U1", "U2", "U3", "U4", "U5", "U6"])
def test_limits_use_only_outcomes_seen_by_the_origin(un, toy, kind):
    a = un.intervals(toy, kind)
    late = toy | {"y": np.where((toy["end"][:, None] + np.arange(1, 5)) > 40, 99., toy["y"])}
    b, seen = un.intervals(late, kind), toy["end"] <= 40
    assert all(np.array_equal(x[seen], z[seen]) for x, z in zip(a, b))
    assert not np.array_equal(a[0], b[0])


@pytest.mark.parametrize("kind", ["U1", "U2", "U6"])
def test_exchangeable_errors_are_covered_at_the_level(un, toy, kind):
    lo, hi = un.intervals(toy, kind)
    late = toy["end"] >= 20
    assert abs(((lo <= toy["y"]) & (toy["y"] <= hi))[late].mean() - .9) < .03


def test_the_band_uses_only_whole_paths_seen_by_the_origin(un, toy):
    a = un.band(toy, "U6")
    b = un.band(toy | {"y": np.where((toy["end"][:, None] + np.arange(1, 5)) > 40, 99., toy["y"])}, "U6")
    assert np.array_equal(a[:, toy["end"] <= 40], b[:, toy["end"] <= 40], equal_nan=True)
    late = toy["end"] >= 20
    assert abs(((a[0] <= toy["y"]) & (toy["y"] <= a[1])).all(1)[late].mean() - .9) < .06


def test_the_quantile_loss_is_lowest_at_the_quantile(un):
    y = np.random.default_rng(1).normal(size=4000)
    grid = np.linspace(-3, 3, 121)
    assert abs(grid[np.argmin([un.pinball(y - g, .05).mean() for g in grid])] + 1.645) < .12
