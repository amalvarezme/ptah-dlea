"""Profiles that belong to an economy repeat; unrelated ones do not."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
import persistence as ps


def test_only_profiles_that_belong_to_the_economy_repeat():
    rng = np.random.default_rng(0)
    own = rng.dirichlet(np.ones(6), 28)
    kept = ps.persistence(own, own + rng.normal(size=own.shape) * .01, 499)
    other = ps.persistence(own, rng.dirichlet(np.ones(6), 28), 499)
    assert kept["corr_ci"][1] > .8 and kept["p"] <= .01 and kept["economies"] == 28
    assert abs(other["corr_ci"][0]) < .3 and other["p"] > .05
