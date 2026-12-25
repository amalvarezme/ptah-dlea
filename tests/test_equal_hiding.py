import sys
from pathlib import Path

import numpy as np
import pytest
import torch

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def wd():
    sys.path.insert(0, str(FOLDER))
    import wide
    yield wide
    sys.path.remove(str(FOLDER))


def test_every_series_is_hidden_alike(wd):
    torch.manual_seed(0)
    keep = wd.nets.shown(20000, 18)
    assert keep.shape == (20000, 1, 18) and set(keep.unique().tolist()) == {0., 1.}
    assert np.allclose(1 - keep.mean(0).numpy(), .15, atol=.012)  # the total rate, the first, too
    assert abs(np.corrcoef(keep[:, 0].numpy().T) - np.eye(18)).max() < .04


def test_the_earlier_training_can_be_repeated(wd, monkeypatch):
    monkeypatch.setattr(wd.nets, "SPARED", True)
    assert wd.nets.shown(500, 6)[..., 0].min() == 1
    monkeypatch.setattr(wd.nets, "HIDE", 0.)
    monkeypatch.setattr(wd.nets, "SPARED", False)
    assert wd.nets.shown(500, 6).min() == 1


def test_the_parts_are_the_mean_of_the_four_draws(wd):
    rng = np.random.default_rng(0)
    full, draws = rng.normal(size=(5, 4)), ("stored", *wd.rb.DRAWS)
    q = {k: rng.normal(size=(5, 11, 3, 4)) for k in (*draws, "near", "own")} | {"path": rng.normal(size=(5, 11, 3, 4)), "forecast": full}
    q |= {f"path|{k}": rng.normal(size=(5, 11, 3, 4)) for k in wd.rb.DRAWS}
    q["base"] = full - q["stored"].sum((1, 2))
    out = wd.pooled(q)
    assert np.allclose(out["stored"], np.mean([q[k] for k in draws], 0)) and out["draw0"] is q["stored"]
    assert np.allclose(out["path"], np.mean([q["path"], *(q[f"path|{k}"] for k in wd.rb.DRAWS)], 0))
    assert np.allclose(out["stored"].sum((1, 2)) + out["base"], full)
    alone = {"stored": q["stored"], "path": q["path"], "base": q["base"], "forecast": full}
    assert wd.pooled(alone) == alone  # one draw stays as it is


def test_a_sign_is_stable_only_if_each_draw_gives_it(wd):
    one = np.ones((1, 1, 3, 4))
    a = {m: {k: one for k in ("stored", "path", "draw0", *wd.rb.DRAWS, "near", "own")} for m in ("trees", "timexer")}
    assert wd.marks(a)[2].all()
    for k in ("draw0", "draw3", "near"):
        assert not wd.marks({m: q | {k: -one} for m, q in a.items()})[2].any()


def test_the_path_uses_the_origins_of_its_draw(wd):
    d = {"x": np.zeros((40, 8, 18)), "end": np.full(40, 2), "country": np.zeros(40, int)}
    seen = []
    path = lambda cases, first, data: seen.append(tuple(first)) or np.zeros((len(cases), 11, 8, 4))  # noqa: E731
    known = np.arange(30)
    take = lambda seed: tuple(np.random.default_rng(seed).choice(known, 16, replace=False))  # noqa: E731
    import unittest.mock as um
    with um.patch.object(wd.rb, "past", lambda *a: known):
        fill = wd.sources(d, 2024, 2, np.array([35]), np.ones(40, bool), wd.FILLINGS)[1]
        got = wd.paths(path, np.array([35]), fill, d, wd.PIECES)
    assert list(got) == ["path", *(f"path|{k}" for k in wd.rb.DRAWS)]
    assert seen == [take((2024, 2)), *(take((2024, 2, k)) for k in (1, 2, 3))]
