import numpy as np

from FG_TPL.policies import EpisodeSignals, Thresholds, quota_from_raw, quota_weights, score_episode


def test_native_gates_signed_rank_and_missing_order_support():
    thresholds = Thresholds(margin=.2, stability=.8, faithfulness=.1, order=.1)
    signals = EpisodeSignals(distance=.1, margin=.5, stability=.9, faithfulness=-.2,
                             placebo=.3, general_flip=.4, ordered=.25, order=.05,
                             radius=np.inf, surrogate=.25, counterfactual=None, random_score=.25)
    arms = score_episode(signals, thresholds)
    assert set(arms) == {*(f"B{i}" for i in range(12)), "B7_matched", "placebo"}
    assert arms["B7"].score == -2
    assert not arms["B7"].accepted and "UNFAITHFUL_EXPLANATION" in arms["B7"].reasons
    assert arms["B7_matched"].accepted and not arms["B11"].accepted
    assert arms["B5"].score == .6 and arms["B8"].score == np.inf
    assert arms["B10"].score is None and not arms["B10"].accepted
    absent = score_episode(EpisodeSignals(distance=.1, margin=.5, stability=.9,
                                         faithfulness=.25), thresholds)
    assert absent["B7"].accepted and absent["B7_matched"].score is None
    assert "ORDER_CONTRAST_UNAVAILABLE" in absent["B11"].reasons


def test_raw_round_half_up_and_fractional_ties():
    assert quota_from_raw(.5, 5) == 3
    np.testing.assert_array_equal(quota_weights([2, 1, 1, np.nan], 2), [1, .5, .5, 0])
    assert quota_weights([2, np.nan], 2) is None
