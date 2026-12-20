"""Small arithmetic controls for the frozen v04 replay, without fitting."""

import numpy as np
import pytest

from FG_TPL_Benchmark.replay_v04 import changes, level_scores, panel_mean, threshold


def test_common_floor_reweights_residuals_not_predictions():
    # One window with two views. First: raw e=1, second: raw e=-2.
    error = np.array([[[1., 0.], [0., -2.]]])
    scores = level_scores(error, np.eye(2, dtype=bool), np.array([[.1, 2.]]), .5)
    np.testing.assert_allclose(scores, [[[100., 4., 1., 1.], [1., 1., 4., 2.]]])


def test_changes_use_only_affected_masks_and_same_view_for_both_endpoints():
    raw = np.array([[1., 4., 2., 2.]])
    hidden = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=bool)
    restored = np.array([[[2., 3., 2., 2.], [1., 1., 1., 2.], [1., 4., 3., 0.]]])
    rows = list(changes(raw, restored, hidden, 2.))
    # Actual +3: predictions +1, 0. Actual -2: predictions -1, 0, -1.
    assert len(rows) == 2
    assert rows[0] == pytest.approx((0, 1, 3., 2, 2.5, .5))
    assert rows[1] == pytest.approx((0, 2, -2., 3, 4 / 3, 2 / 3))
    assert len(list(changes(raw, restored, hidden, 0.))) == 2


def test_threshold_never_bridges_windows_or_repeats_a_transition():
    raw = np.array([[1., 2., 4.], [40., 42., 45.]])
    keys = [('A', 1, 0, 8000), ('A', 1, 0, 8003)]
    assert threshold(raw, keys) == pytest.approx(2.85)
    with pytest.raises(ValueError, match="duplicate"):
        threshold(raw, [keys[0], keys[0]])


def test_panel_mean_balances_families_and_ignores_absent_strata():
    keys = [('A', 1), ('A', 1), ('A', 2), ('B', 1)]
    # A: mean of (1, 5) is 3. B: 7. Do not pool the four transitions.
    assert panel_mean(keys, [0., 2., 5., 7.]) == 5.
    assert panel_mean([], []) is None
