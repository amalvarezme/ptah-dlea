"""The error saved by each input is a Shapley value and tells a used input from a useful one."""
import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
import value


def brute(phi, base, y):
    k = len(phi)
    gain = lambda s: (y - base) ** 2 - (y - base - sum(phi[j] for j in s)) ** 2
    return [sum(math.factorial(len(s)) * math.factorial(k - len(s) - 1) / math.factorial(k) * (gain((*s, j)) - gain(s)) for r in range(k) for s in itertools.combinations([i for i in range(k) if i != j], r)) for j in range(k)]


def test_saved_error_is_the_shapley_value_of_the_error_game():
    rng = np.random.default_rng(0)
    phi, base, y = rng.normal(size=(5, 4)), rng.normal(size=5), rng.normal(size=5)
    got = value.saved(phi, base, y)
    np.testing.assert_allclose(got, [brute(*q) for q in zip(phi, base, y)])
    np.testing.assert_allclose(got.sum(1), (y - base) ** 2 - (y - base - phi.sum(1)) ** 2)


def test_an_input_of_noise_moves_the_forecast_but_saves_no_error():
    rng = np.random.default_rng(1)
    phi = rng.normal(size=(4000, 2))
    y = phi[:, 0] + 2 + rng.normal(size=4000) * .1
    y[:7] = np.nan
    r = value.compare(phi, np.full(4000, 2.), y, np.arange(4000) % 20, 200)
    assert r["cases"] == 3993 and r["economies"] == 20
    assert abs(r["share_of_forecast"][1][0] - .5) < .05
    assert r["squared_error_saved"][1][0] < 0 < r["squared_error_saved"][0][0]
    assert r["difference"][1][2] < 0
    assert abs(sum(v[0] for v in r["difference"])) < 1e-9


def test_a_forecast_right_on_average_saves_what_it_promises():
    rng = np.random.default_rng(2)
    phi = rng.normal(size=(20000, 3)) * [1., .5, .3]
    y = phi.sum(1) + rng.normal(size=20000)
    r = value.compare(phi, np.zeros(20000), y, np.arange(20000) % 20, 200)
    assert r["share_of_forecast"][0][0] - r["share_promised"][0][0] < -.1  # absolute values and squares differ even here
    for promised, kept, short in zip(r["share_promised"], r["share_of_error_saved"], r["shortfall"]):
        assert abs(promised[0] - kept[0]) < .05 and abs(short[0]) < .06
    noise = value.compare(np.column_stack([phi, rng.normal(size=20000)]), np.zeros(20000), y, np.arange(20000) % 20, 200)
    assert noise["shortfall"][3][2] < 0
