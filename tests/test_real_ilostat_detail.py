"""Checks for the per-economy forecast detail and the local biplot."""

import numpy as np
import pytest

from FG_TPL_Benchmark import real_ilostat_embedding as emb
from FG_TPL_Benchmark import real_ilostat_forecast_detail as det


def _toy(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(90, 10))
    c = np.repeat(["A", "B", "C"], 30)
    y = x[:, :4] * 0.5 + rng.normal(scale=0.1, size=(90, 4))
    return x, y, c


def test_unseen_regime_ignores_the_target_economy():
    x, y, c = _toy()
    before, _ = det.ridge_regimes(x, y, c, x[:5], c[:5], 0.01)
    y2 = y.copy()
    y2[c == "A"] += 100.0
    after, _ = det.ridge_regimes(x, y2, c, x[:5], c[:5], 0.01)
    np.testing.assert_allclose(before["pooled_unseen"], after["pooled_unseen"])
    assert not np.allclose(before["pooled"], after["pooled"])


def test_local_regime_ignores_other_economies():
    x, y, c = _toy()
    before, _ = det.ridge_regimes(x, y, c, x[:5], c[:5], 0.01)
    y2 = y.copy()
    y2[c != "A"] += 100.0
    after, _ = det.ridge_regimes(x, y2, c, x[:5], c[:5], 0.01)
    np.testing.assert_allclose(before["local"], after["local"])


def test_metrics_are_balanced_by_economy():
    y = np.zeros((4, 4))
    p = np.vstack([np.ones((3, 4)), np.full((1, 4), 3.0)])
    m = det.metrics(y, p, np.array(["A", "A", "A", "B"]), {"A": 1.0, "B": 2.0})
    assert m["path_mae"] == 2.0
    assert m["path_mase"] == 1.25
    np.testing.assert_allclose(m["path_rmse"], np.sqrt(5.0))
    assert m["change_mae"] == 0.0


def test_holm_is_monotone_and_capped():
    out = det.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert out == {"a": 0.03, "b": 0.08, "c": 0.5}


def test_local_biplot_recovers_an_affine_layout():
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(60, 2)) * [3.0, 1.0]
    x = np.hstack([scores, np.zeros((60, 6))])
    z = scores @ np.array([[1.0, 2.0], [-1.0, 0.5]]) + 4.0
    bp = emb.local_biplot(x, z)
    assert bp["layout_r2"] > 1 - 1e-9
    assert set(np.argsort(-bp["relevance"])[:2]) == {0, 1}
    np.testing.assert_allclose(bp["centre"], z.mean(0))


def test_neural_seed_does_not_depend_on_earlier_work():
    import torch

    x, y, c = _toy()
    task = dict(name="mlp", seed=1701, x_tr=x, y_tr=y, w_tr=np.full(90, 1 / 90), x_rp=x[:5])
    first = det.neural_seed(task)["pred"]
    torch.rand(1000)
    np.testing.assert_array_equal(first, det.neural_seed(task)["pred"])


def test_calendar_prefix_keeps_missing_quarters_and_stops_at_the_origin():
    import pandas as pd

    df = pd.DataFrame({"country": "A", "quarter": [8000, 8001, 8004, 8005, 8006], "une15": [1.0, 2.0, 5.0, 6.0, 9.0]})
    np.testing.assert_array_equal(
        det.calendar_prefixes(df, [{"country": "A", "origin_q": 8005}])[0], [1.0, 2.0, np.nan, np.nan, 5.0, 6.0])


def test_grouped_penalty_grid_is_wider_than_the_pooled_one():
    x, y, c = _toy()
    alpha, scores = det.grouped_alpha(x, y, c)
    assert alpha in scores and min(scores) < 0.001 and max(scores) >= 100
    assert scores[alpha] == min(scores.values())


def test_group_summary_counts_shares_and_decisive_blocks_per_group():
    rows = [
        {"group": "Europe", "cluster": 0, "end": 8092, "margin": 0.4, "stability": 1.0, "flip": 0.0, "margin_drop": 0.02, "decisive_start": 1},
        {"group": "Europe", "cluster": 2, "end": 8096, "margin": 0.2, "stability": 0.9, "flip": 0.1, "margin_drop": None, "decisive_start": None},
        {"group": "Balkans", "cluster": 0, "end": 8100, "margin": 0.6, "stability": 0.8, "flip": 0.0, "margin_drop": 0.05, "decisive_start": 3},
    ]
    s = emb.group_summary(rows, k=3, blocks=[1, 2, 3])
    eu, ba = s["Europe"], s["Balkans"]
    assert eu["n"] == 2 and ba["n"] == 1
    assert eu["prototype_share"] == [0.5, 0.0, 0.5]
    assert eu["year_counts"] == {"2023": 1, "2024": 1}
    assert eu["median_margin"] == pytest.approx(0.3) and eu["median_margin_drop"] == 0.02
    assert eu["zero_flip_share"] == 0.5
    assert eu["decisive_share"] == [1.0, 0.0, 0.0]
    assert ba["decisive_share"] == [0.0, 0.0, 1.0]


def test_train_metadata_keeps_economy_group_and_end_quarter():
    tr = [{"country": "AUT", "group": "Europe", "end": 8052, "shape": None}, {"country": "CHL", "group": "Pacific Alliance", "end": 8060}]
    assert emb.train_metadata(tr) == [
        {"country": "AUT", "group": "Europe", "end": 8052, "quarter": "2013Q1"},
        {"country": "CHL", "group": "Pacific Alliance", "end": 8060, "quarter": "2015Q1"},
    ]
