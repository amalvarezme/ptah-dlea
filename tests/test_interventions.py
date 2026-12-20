import numpy as np
import pytest

from FG_TPL.interventions import (
    EditBudget, EditScales, HistoricalWindow, gaussian_source, historical_source, paired_contrast, run_assay,
)


def test_frozen_independent_interventions():
    x = np.array([2., 3, 2, 3, 2, 3, 2, 3])
    scales = EditScales(boundary=1, raw=1, shape=1, caliper=10)
    source_draws = []

    def source(start, length, rng):
        draw = rng.uniform(.8, 1.2)
        source_draws.append(draw)
        return x[start:start + length] + draw

    def assign(y):
        return int(y[1] > 3.5)

    outcome = run_assay(x, assign, source, seed=9, episode_key="fixture",
                        budget=EditBudget(2, 3), scales=scales,
                        surrogate=lambda y, label: -y[5])
    assert outcome.nominations["selected"] == (1, 2)
    assert outcome.nominations["surrogate"][0] == 5
    assert outcome.audit["selected"].ordered == 1
    assert outcome.gate["selected"].ordered == 1
    assert outcome.counterfactual.distance is not None
    assert source_draws[0] != source_draws[len(source_draws) // 3]
    assert outcome.phases["audit"].model_calls <= outcome.phases["discovery"].model_calls

    unavailable = run_assay(x[:4], assign, source, seed=9, episode_key="short",
                            length=2, paired_order=True)
    assert unavailable.reason == "ORDER_SUPPORT_UNAVAILABLE"
    assert unavailable.audit["selected"] is None
    assert unavailable.counterfactual.status == "unavailable"


def test_historical_availability_and_uniform_valid_orders():
    donors = [HistoricalWindow((2., 4., 6., 8., 10.), 10, 15),
              HistoricalWindow((5., 5., 5., 5., 5.), 10, 30),
              HistoricalWindow((1., 1., 1., 1., 1.), 10, 15, break_free=False)]
    src = historical_source(donors, query_last_quarter=22, query_start_quarter=19)
    np.testing.assert_array_equal(src(1, 1, np.random.default_rng(5)), [6.])
    # Same values, equal weighting, with the original order included in R.
    result = paired_contrast([[1, 0], [0, 1]], [[0, 0], [0, 0]], weights=[3, 1])
    assert result.ordered == pytest.approx(.75)
    assert result.reference == pytest.approx(.5)
    assert result.excess == pytest.approx(.25)
    assert src(1, 3, np.random.default_rng(5)) is None
    g = gaussian_source({1: (np.array([2.]), np.zeros((1, 1)))})
    np.testing.assert_array_equal(g(1, 1, np.random.default_rng(5)), [2.])


def test_paired_order_fixture_and_bounded_failed_search():
    x = np.array([5., 5, 6, 6, 5, 6, 6, 5])

    def source(start, length, rng):
        return [4.8, 6.2] if start in (2, 5) else None

    expected = run_assay(x, lambda y: int(y[2] > y[1]), source, seed=9,
                         episode_key="paired", length=2, paired_order=True,
                         budget=EditBudget(2, 4), scales=EditScales(caliper=2))
    assert expected.nominations["selected"] == (2, 5)
    assert expected.audit["selected"].ordered == 1
    assert expected.audit["selected"].reference == .5
    assert expected.audit["selected"].excess == .5
    assert expected.phases["audit"].attempted == 20
    assert expected.counterfactual.status == "found"
    no_flip = run_assay(x, lambda y: 1, source, seed=9, episode_key="paired",
                        length=2, paired_order=True, budget=EditBudget(2, 4),
                        scales=EditScales(caliper=2))
    assert no_flip.audit["selected"].excess == 0
    assert no_flip.counterfactual.distance is None
    assert no_flip.counterfactual.status == "search_failed"
    assert no_flip.counterfactual.checked == 8
