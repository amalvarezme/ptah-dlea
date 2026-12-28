"""The compiled trees repeat scikit-learn bit for bit, missing values and ties with a threshold included."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
import fast_trees as ft  # noqa: E402


@pytest.mark.parametrize("leaves, missing", [(8, .2), (8, 0), (31, .1), (2, .3)])
def test_the_compiled_trees_repeat_every_forecast(leaves, missing):
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(leaves)
    x = rng.normal(size=(900, 12)).round(1)
    x[rng.random(x.shape) < missing] = np.nan
    y = np.nan_to_num(x[:, 0]) * (np.nan_to_num(x[:, 1]) > 0) + np.isnan(x[:, 2]) + rng.normal(size=900)
    model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=60, max_leaf_nodes=leaves, min_samples_leaf=20, random_state=0).fit(x, y)
    if ft.library() is None:
        pytest.skip("no C compiler")
    new = rng.normal(size=(1301, 12)).round(1)
    new[rng.random(new.shape) < .25] = np.nan
    cuts = np.concatenate([t.nodes["num_threshold"][t.nodes["is_leaf"] == 0] for (t,) in model._predictors])
    new[:len(cuts[:300]), 0] = cuts[:300]
    f = ft.fast(model)
    for block in (new, new[:1], new[:0], x):
        assert np.array_equal(f(block), model.predict(block) if len(block) else np.empty(0))


def test_without_a_compiler_the_model_answers(monkeypatch):
    class Model:
        predict = "its own"
    monkeypatch.setattr(ft, "library", lambda: None)
    assert ft.fast(Model) == "its own"
