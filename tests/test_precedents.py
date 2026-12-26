import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
pytest.importorskip("torch")
import trees_added as mb  # noqa: E402
import precedents as pr  # noqa: E402
import structures as st  # noqa: E402


def test_shares_add_up_and_join_the_series_of_an_input_without_the_total():
    owner = np.array([0, 1, 2, 2])
    v = pr.shares(np.array([[1., 2, 5], [3, 3, 6]]))
    assert np.allclose(v.sum(1), 1)
    assert np.allclose(pr.by_input(v, owner, range(1, 3)), [[.125, .875], [.25, .75]])


def test_a_case_with_larger_numbers_keeps_its_shares():
    v = np.random.default_rng(0).random((5, 17))
    assert np.allclose(pr.shares(v), pr.shares(v * np.arange(1, 6)[:, None]))


def test_without_shares_the_size_of_the_case_imitates_agreement():
    """Two unrelated scores seem to agree when each case multiplies all its series; as shares they do not."""
    r = np.random.default_rng(0)
    mean, size = r.random(17) + .1, r.lognormal(0, 1, (400, 1))
    a, b = (size * mean * r.lognormal(0, .2, (400, 17)) for _ in range(2))
    by = np.zeros(400)
    agree = lambda f: st.ranked(st.seasonless(f(a), by), st.seasonless(f(b), by)).mean()  # noqa: E731
    assert agree(lambda v: v) > .4 and abs(agree(pr.shares)) < .05


def test_every_transformer_is_compared_with_itself_plus_the_trees_and_the_trees_with_every_transformer():
    p = mb.pairs()
    assert len(p) == 8 and all(a == f"{r} and trees" for w, a, r in p if w == "trees added") and {r for w, _, r in p if w == "transformer added"} == {"trees"}


def test_quarters():
    assert pr.quarter(4 * 2024 + 2) == "2024Q3"
