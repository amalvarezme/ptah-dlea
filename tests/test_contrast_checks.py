import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters")]
import contrast_checks as cc  # noqa: E402


def test_opposed_compares_each_level_with_the_moves_of_the_other_economies(monkeypatch):
    monkeypatch.setattr(cc, "ip_names", lambda: ["a"])
    level, move = np.array([[1.0], [1.0], [-1.0]]), np.array([[-1.0], [1.0], [1.0]])
    out = cc.opposed(level, move, np.arange(3), np.full(3, 2020))["all"]
    assert np.isclose(out["own"]["value"], 2 / 3)
    assert np.isclose(out["another economy"]["value"], (0 + .5 + .5) / 3)


def test_a_floor_of_zero_leaves_the_mark_as_it_is():
    rng = np.random.default_rng(0)
    value = rng.normal(size=(60, 2, 4))
    sure, stable = rng.random(value.shape) < .5, rng.random(value.shape) < .6
    out = cc.floored(value, sure, stable, np.abs(value), np.ones(value.shape, bool), np.arange(60) % 10, 2000 + np.arange(60) // 10)
    assert out["0"]["against all the others"] == out["0"]["among reasons of that size in both"]
    assert out["0"]["and one exact sign in both"] == out["0"]["against all the others"]
    assert out["0"]["share of the confirmed that keep the mark"] == 1
    assert out["0.02"]["share of the confirmed that keep the mark"] <= 1
