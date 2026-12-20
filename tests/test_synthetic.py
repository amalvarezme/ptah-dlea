"""Generator checks on small panels; no fitting or experimental trial."""

import numpy as np
import pytest

from FG_TPL.simulation import simulate_panel


@pytest.mark.parametrize("kind", ("N0", "N1", "N2"))
def test_null_panels_never_fabricate_classes(kind):
    panel = simulate_panel(kind, seed=2711, countries=8, quarters=24)
    assert panel.values.shape == (8, 24)
    assert panel.labels is None
    assert not panel.segments.any()
    assert panel.breaks.shape == panel.values.shape
    assert np.array_equal(np.isnan(panel.values), ~panel.observed)
    assert len(panel.quarters) == 24 and np.all(np.diff(panel.quarters) == 1)
    initial = panel.common_factor
    assert bool(np.any(initial)) is (kind == "N2")


def test_independent_panels_and_fixed_observation_schedule():
    present = np.ones((8, 24), dtype=bool)
    present[3, 7] = False
    marked = np.zeros_like(present)
    marked[0, 11] = True
    config = dict(seed=2711, countries=8, quarters=24, observed=present, breaks=marked)
    a = simulate_panel("discrete", **config)
    b = simulate_panel("discrete", **config)
    c = simulate_panel("discrete", **config, replicate=1)
    np.testing.assert_array_equal(a.values, b.values)
    assert not np.array_equal(a.shape_signal, c.shape_signal)
    np.testing.assert_array_equal(a.observed, present)
    np.testing.assert_array_equal(a.breaks, marked)
    assert a.segments.sum() > 0
    assert np.all(np.isin(a.labels, (0, 1, 2, 3)))


def test_held_out_shift_preserves_classes_and_changes_nuisance():
    kwargs = dict(seed=2711, countries=16, quarters=32)
    with pytest.raises(ValueError, match="held-out"):
        simulate_panel("shift", role="development", **kwargs)
    p = simulate_panel("shift", **kwargs)
    d = simulate_panel("discrete", **kwargs)
    assert p.role == "heldout" and d.role == "development"
    assert np.unique(p.labels).size == 4
    assert len(p.shock_quarters) == 2
    assert p.shock_quarters[0] < p.regime_boundary <= p.shock_quarters[1]
    end = p.quarters >= p.regime_boundary
    np.testing.assert_allclose(p.loadings[:, end].mean(axis=1), -p.loadings[:, ~end].mean(axis=1))
    for label in range(4):
        idx = int(np.flatnonzero(p.labels == label)[0])
        shape = p.shape_signal[idx]
        onset = int(np.flatnonzero(shape > 0)[0])
        if label == 0:
            assert shape[onset + 2] < 0.25 * shape[onset]
        elif label == 1:
            assert 0.50 * shape[onset] < shape[onset + 2] < shape[onset]
        elif label == 2:
            assert shape[onset + 2] == pytest.approx(shape[onset])
        else:
            assert shape[onset + 6] > shape[onset + 3]


def test_hybrid_marks_continuum_units_without_class_truth():
    panel = simulate_panel("hybrid", countries=20, quarters=24)
    assert -1 in panel.labels
    assert np.any(panel.labels >= 0)
    assert not panel.segments[panel.labels < 0].any()
