"""Frozen assignment, support and diagnostics; no medoid or encoder fit."""

import numpy as np
import pytest

from FG_TPL.prototypes import (
    align_labels,
    assign,
    cluster_support,
    raw_shape_distortion,
    restricted_dtw,
    score_representatives,
    select_candidate,
)


def test_nearest_margin_and_ties():
    labels, margins = assign([[0.], [1.], [2.5]], [[0.], [2.]])
    np.testing.assert_array_equal(labels, [0, 0, 1])
    np.testing.assert_allclose(margins, [1., 0., .8], atol=1e-10)
    with pytest.raises(ValueError, match="two"):
        assign([[0.]], [[0.]])


def test_cluster_support_by_country():
    labels = [0] * 5 + [1] * 6 + [2] * 4
    countries = ["A"] * 4 + ["B"] + ["C"] * 6 + ["A", "B", "A", "B"]
    support = cluster_support(labels, countries, 3)
    assert [(s.histories, s.countries, s.supported) for s in support] == [
        (5, 2, True), (6, 1, False), (4, 2, False)
    ]
    repeated = cluster_support([0] * 5, ["A"] * 4 + ["B"], 1,
                               episode_ids=["A-1"] * 4 + ["B-1"])[0]
    assert (repeated.histories, repeated.countries, repeated.supported) == (2, 2, False)


def test_training_alignment_and_selection():
    mapping = align_labels([2, 2, 0, 0, 1, 1], [0, 0, 1, 1, 2, 2], 3)
    np.testing.assert_array_equal(mapping, [1, 2, 0])
    chosen = select_candidate([(5, .80, .1), (4, .85, .3), (3, .85, .2), (2, .85, .2)])
    assert chosen == 2


def test_common_raw_shape_metrics():
    queries = [[1., 0.], [.8, .6], [0., 1.], [.6, .8]]
    representatives = [[1., 0.], [0., 1.]]
    labels = [0, 0, 1, 1]
    np.testing.assert_allclose(raw_shape_distortion(queries, representatives, labels), .2)
    report = score_representatives(
        queries, representatives, labels, [1., .05, 1., .2],
        one_medoid=[1., 0.], reference_labels=[1, 1, 0, 0],
    )
    assert report.distortion == pytest.approx(.2)
    assert report.boundary_rate == .25
    assert report.agreement == 1.
    assert report.gain == pytest.approx(.75)


def test_restricted_ordered_dtw():
    assert restricted_dtw([0, 1, 0, 0], [0, 0, 1, 0]) == 0.0
    assert restricted_dtw([1, 0, 0, 0], [0, 0, 1, 0]) > 0.0
    with pytest.raises(ValueError, match="radius"):
        restricted_dtw([0, 1, 0, 0], [0, 0, 1, 0], radius=2)
