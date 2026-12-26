"""Time-series cross-validation: nothing that is fitted or chosen is dated after an origin that it serves."""
import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def cm():
    sys.path.insert(0, str(FOLDER))
    import common
    yield common
    sys.path.remove(str(FOLDER))


@pytest.fixture(scope="module")
def d():
    """Three economies with every quarter from 2000 to 2025; the target of each cell is its own date."""
    end = np.tile(np.arange(4 * 2002, 4 * 2026), 3)
    return {"end": end, "y": end[:, None] + np.arange(1., 5.), "country": np.repeat([0, 1, 2], len(end) // 3)}


def latest(part):
    return np.nanmax(part[1][part[0]])


@pytest.mark.parametrize("year", range(2008, 2026))
def test_no_model_is_fitted_or_chosen_with_targets_after_an_origin_it_serves(cm, d, year):
    p = cm.fold(d, year)
    assert latest(p["train"]) <= d["end"][p["test"][0]].min()
    assert latest(p["inner"]) <= d["end"][p["valid"][0]].min()


@pytest.mark.parametrize("year", (2012, 2025))
def test_the_inner_validation_is_that_of_the_sister_paper(cm, d, year):
    idx, y = cm.fold(d, year)["valid"]
    first = d["end"][idx] + 1
    assert first.min() == 4 * (year - 1) and first.max() == 4 * year - 1  # first targets in the year before
    assert np.nanmax(y[idx]) == 4 * year - 1  # and no target of the year that is forecast
    assert np.isfinite(y[idx]).sum() == 3 * (4 + 3 + 2 + 1)


def noisy_after(d, cut):
    """The same samples with every value dated `cut` or later replaced by noise."""
    rng, due = np.random.default_rng(0), d["end"][:, None] + np.arange(1, 5)
    date = d["end"][:, None] - np.arange(7, -1, -1)
    return d | {"y": np.where(due >= cut, 50 * rng.normal(size=d["y"].shape), d["y"]), "x": np.where(date[..., None] >= cut, 50 * rng.normal(size=d["x"].shape), d["x"])}


@pytest.mark.parametrize("kind, year", [("ridge", 2012), ("ridge", 2024), ("trees", 2024), ("timexer", 2012)])
def test_forecasts_of_a_year_ignore_everything_dated_in_it(cm, kind, year):
    """The panel after the cut is replaced by noise; the first origin of the fold is forecast alike, choices included."""
    if not (cm.CACHE / "ilostat/panel.csv").exists():
        pytest.skip("the panel is not stored here")
    import nets
    import tables

    def forecast(d):
        p = cm.fold(d, year)
        if kind == "timexer":
            chosen = nets.train(d, kind, "x", 0, p["inner"], p["valid"], 12)[1]
            net, _, stats, s = nets.train(d, kind, "x", 0, p["train"], None, chosen)
            with nets.torch.no_grad():
                return chosen, net.eval()(*nets.tensors(d, first, stats, True)[0])[:, 0].numpy() * s[d["country"][first]][:, None]
        lam = None
        if kind == "ridge":
            va, yv = p["valid"]
            lam = min(tables.PENALTIES, key=lambda q: np.nanmean(np.abs(tables.fit_predict(kind, True, d, p["inner"], va, q) - yv[va])))
        return lam, tables.fit_predict(kind, True, d, p["train"], first, lam)

    d = cm.load()
    first = np.flatnonzero(d["end"] == 4 * year - 1)
    (a, x), (b, y) = forecast(d), forecast(noisy_after(d, 4 * year))
    assert a == b
    np.testing.assert_array_equal(x, y)
