import numpy as np
import pytest

from FG_TPL.geometry import boundary_projections, paired_starts, restricted_radius, smallest_radius


def test_strict_support_and_radius():
    medoids = np.array([[0, 1, 0, -1], [1, 0, 0, -1]]) / np.sqrt(2)
    x = np.array([5, 6, 6, 5])
    assert paired_starts(4) == ()
    assert (1, 3) in paired_starts(8)
    assert restricted_radius(x, medoids, 1, 2) == pytest.approx(1)
    assert restricted_radius(x + 20, medoids, 1, 2) == pytest.approx(1)
    assert restricted_radius(x, medoids, 2, 2) == np.inf
    assert restricted_radius([5, 5, 6, 5], medoids, 1, 2) is None
    assert smallest_radius(x, medoids, (), 2) is None
    projections = boundary_projections(x, medoids, [[0, -1, 1, 0], [0, 1, -1, 0]])
    np.testing.assert_allclose(projections[:, 0], [-1 / np.sqrt(2), 1 / np.sqrt(2)])
    with pytest.raises(ValueError, match="centered unit"):
        restricted_radius(x, medoids + 1, 1, 2)
