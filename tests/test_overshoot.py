"""A forecast that overshoots everywhere is told apart from one that overshoots on one input."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
import overshoot as ov


def data(slopes, n=8000):
    rng = np.random.default_rng(0)
    phi = rng.normal(size=(n, 2))
    return phi, np.full(n, 1.), 1.3 + phi @ np.array(slopes) + rng.normal(size=n) * .5, np.arange(n) % 20


def test_general_overshoot_leaves_no_excess():
    r = ov.study(*data([.6, .6]), 300)
    assert r["excess_of_the_others"][1] < 0 < r["excess_of_the_others"][2]
    assert abs(r["slope_total"][0] - .6) < .05 and abs(r["slope_others"][0] - .6) < .05


def test_overshoot_on_one_input_is_found_there():
    r = ov.study(*data([1., .1]), 300)
    assert r["excess_of_the_others"][2] < 0
    assert r["slope_others"][2] < .5 < r["slope_total"][1] and r["slope_difference"][2] < 0
