import json
import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def li():
    sys.path.insert(0, str(FOLDER))
    import limits
    yield limits
    sys.path.remove(str(FOLDER))


def test_chance_takes_the_second_member_from_other_economies_of_the_year(li):
    a = np.array([[1.], [1.], [-1.], [0.]])
    b = np.array([[1.], [-1.], [-1.], [0.]])
    out = li.by_chance(a, b, np.ones((4, 1), bool), np.array([1, 1, 1, 2]), np.arange(4))
    assert out["same economy"]["value"] == .5  # a sign on which the two methods differ is never confirmed
    assert out["another economy"]["value"] == pytest.approx((0 + .5 + .5 + 0) / 4)


def test_a_sign_that_every_draw_gives_never_flips(li):
    v = np.random.default_rng(0).normal(size=(30, 5))
    real = np.ones(v.shape, bool)
    assert li.redrawn([v, 2 * v, v, v], real) == {n: {"reasons": 0., "weight": 0.} for n in ("two draws of 16", "two halves of 32")}
    assert li.redrawn([v, -v, v, -v], real)["two draws of 16"]["reasons"] == pytest.approx(4 / 6)


def test_pairs_stay_inside_an_origin(li):
    out = li.pairs(np.array([0., 2., 0.]), np.array([0., 1., 5.]), np.array([True, True, False]), np.array([1, 1, 2]))
    assert out == {"pairs": 1, "bases differ more than the parts": 1., "a confirmed and documented reason on both sides": 1.}


def test_a_strong_relation_is_clear_at_once_and_noise_is_not(li, monkeypatch):
    monkeypatch.setattr(li.hy, "DRAWS", 300)
    rng = np.random.default_rng(1)
    co, year = np.repeat(np.arange(20), 15), np.tile(np.arange(15), 20)
    z = [rng.normal(size=(300, 2)) for _ in range(2)]
    p = [rng.normal(size=(300, 2, 2, 4)) * .1 for _ in range(2)]
    for q in p:
        q[:, 0, 0] += z[0][:, :1]
    s, bound = li.together(z, p, co, year)
    assert s[0, 0].tolist() == [1] * 4 and not s[1].any() and not s[0, 1].any() and 2 < bound < 6


def test_the_slopes_are_those_of_the_text(li, monkeypatch):
    monkeypatch.setattr(li.hy, "DRAWS", 20)
    rng = np.random.default_rng(2)
    co, year, z = np.repeat(np.arange(8), 5), np.tile(np.arange(5), 8), rng.normal(size=(40, 1))
    v = rng.normal(size=(40, 1, 2, 4)) + z[:, :, None, None]
    want = li.rr.slopes(z[:, 0], v[:, 0, 0], co, year)["value"]
    seen = []
    monkeypatch.setattr(li.np, "nanstd", lambda a, ax=None, _f=np.nanstd: seen.append(a) or _f(a, ax))
    li.together([z, z], [v], co, year)
    draws = seen[[np.ndim(a) for a in seen].index(5)]
    x = (z[:, 0] - z[:, 0].mean()) / z[:, 0].std()
    assert np.allclose(want, x @ v[:, 0, 0] / 40) and draws.shape == (20, 2, 1, 1, 4)


def test_the_stored_limits_match_the_reading(li):
    if not (FOLDER / "limits.json").exists():
        pytest.skip("needs the reading")
    out, full = (json.loads((FOLDER / f"{n}.json").read_text()) for n in ("limits", "full"))
    for p in ("level", "last year"):
        assert out[p]["confirmed"]["same economy"]["value"] == pytest.approx(full[p]["confirmed, four quarters"])
