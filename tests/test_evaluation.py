import numpy as np
import pytest

from FG_TPL.evaluation import mismatch, panel_evaluation, pre_gate_audit


def test_pre_gate_audit_weighted_strata():
    result = pre_gate_audit([.5, -.25, .75, None], [0, .25, 0, -.5],
                            [True, False, True, False], groups=["A", "A", "B", "B"])
    assert result.support == 3
    assert result.excluded_by_group == {"B": 1}
    assert result.mean == pytest.approx(1 / 3)
    assert result.vs_placebo == pytest.approx(.25)
    assert result.accepted == .625
    assert result.rejected == -.25
    assert result.coverage == pytest.approx(2 / 3)


def test_whole_panel_matching_and_separate_order_support():
    labels = mismatch([0, 0, 1, 1, 0, 1], [0, 1, 0, 1, 0, 1], [0, 1],
                      data_kind="synthetic")
    good = np.array([2, 0, 0, 2, 2, 2.])
    bad = -good
    scores = {"B7": good, "B4": bad, "B5": bad, "placebo": bad}
    h1c = panel_evaluation(scores, labels, ["a"] * 3 + ["b"] * 3, family="H1c",
                           data_kind="synthetic", seed=1, reps=4)
    assert h1c.primary.support == 6
    assert len(h1c.primary.points) == 7
    assert h1c.primary.mean_gains["B4"] > 0
    assert h1c.primary.uncertainty["B4"].valid_draws == 4
    scores = {"B7_matched": bad, "B8": bad, "B9": bad, "B10": [0, 0, 0, 0, np.nan, np.nan],
              "B11": good}
    h1f = panel_evaluation(scores, labels, ["a"] * 3 + ["b"] * 3, family="H1f",
                           data_kind="synthetic", seed=1, reps=4)
    assert h1f.primary.support == 4
    assert h1f.pair.support == 6
    assert len(h1f.primary.points) < len(h1f.pair.points)
    with pytest.raises(ValueError, match="synthetic"):
        panel_evaluation(scores, labels, list(range(6)), family="H1f",
                         data_kind="real", seed=1, reps=0)


def test_holm_keeps_untestable_slots_and_retains_insufficient_support():
    from FG_TPL.evaluation import holm_adjust, interval

    adjusted = holm_adjust({"one": .01, "two": .02, "missing": None, "four": .2})
    assert adjusted == {"one": .04, "two": .06, "missing": None, "four": .4}
    scarce = interval(.1, [.2] * 18, 20)
    assert scarce.valid_draws == 18
    assert scarce.lower95 is None and scarce.p is None
    supported = interval(.5, [.4, .5, .6, .7], 4)
    assert supported.lower95 > 0
    assert supported.p == .2
