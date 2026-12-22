"""Direct tests of a group of inputs: its slope against one and the error it saves, with shocks shared by economy and year."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
import direct


def data(slope, shock=0.):
    rng = np.random.default_rng(0)
    unit, year = (q.ravel() for q in np.meshgrid(np.arange(25), np.arange(12), indexing="ij"))
    phi = rng.normal(size=(300, 3))
    y = 2 + phi[:, 0] + slope * phi[:, 1:].sum(1) + rng.normal(size=300) * .2 + shock * rng.normal(size=12)[year]
    return phi, np.full(300, 2.), y, unit, year


def test_a_calibrated_group_passes_and_a_harmful_one_fails():
    good, bad = (direct.study(*data(s), [0], [1, 2], 400) for s in (1., -.5))
    assert good["slope_rest"][1] < 1 < good["slope_rest"][2] and good["saved_rest"][1] > 0
    assert bad["slope_rest"][2] < 0 and bad["saved_rest"][2] < 0 and bad["slope_kept"][1] > .8


def test_shocks_shared_by_year_widen_the_interval_over_both():
    r = direct.study(*data(1., 2.), [0], [1, 2], 400)
    assert np.diff(r["saved_rest_two_way"][1:]) > np.diff(r["saved_rest"][1:])
    assert r["saved_rest_two_way"][0] == r["saved_rest"][0]
