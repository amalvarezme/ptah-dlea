import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def ad():
    sys.path.insert(0, str(FOLDER))
    import adopted
    yield adopted
    sys.path.remove(str(FOLDER))


@pytest.fixture(scope="module")
def fold(ad):
    if not (ad.STORE / "model-2024.npz").exists():
        pytest.skip("needs the exported fold")
    d, m = ad.samples(), ad.model(2024)
    row = ad.tables(d, m)[0]
    i = np.flatnonzero(row[d["country"], d["end"]] >= 0)
    return d, m, i, row[d["country"][i], d["end"][i]]


def test_both_halves_repeat_the_forecasts_of_the_sister_paper(ad, fold):
    d, m, i, r = fold
    z = {k: d[k][i] for k in ("x", "country", "end")}
    assert np.abs(ad.network(d, m, 801)[0](z) - m["forecast|801"][r]).max() < 1e-5
    has = np.isfinite(m["sarima"]).all(1)[r]
    assert has.any() and np.abs(ad.sarima(d, m)(z) - m["sarima"][r])[has].max() < 1e-8


def test_the_path_adds_up_to_the_change_of_the_network(ad, fold):
    d, m, i, _ = fold
    f, path = ad.network(d, m, 802)
    flows = np.isfinite(d["x"][:, :, -6:]).any((1, 2))
    case, back = i[flows[i]][:1], np.flatnonzero(flows & (d["end"] == 4 * 2015 + 2))[:4]
    here = {"country": np.repeat(d["country"][case], 4), "end": np.repeat(d["end"][case], 4)}
    want = f({"x": d["x"][case], "country": here["country"][:1], "end": here["end"][:1]})[0] - f({"x": d["x"][back]} | here).mean(0)
    assert np.allclose(path(case, back, d).sum((1, 2))[0], want, atol=.02)


def test_sarima_is_linear_in_the_windows(ad, fold):
    d, m, i, _ = fold
    a, b = i[:3], np.flatnonzero(d["end"] == 4 * 2015 + 2)[:3]
    here = {"country": d["country"][a], "end": d["end"][a]}
    x, y = np.nan_to_num(d["x"][a]), np.nan_to_num(d["x"][b])
    f = ad.sarima(d, m)
    assert np.allclose(f({"x": .3 * x + .7 * y} | here), .3 * f({"x": x} | here) + .7 * f({"x": y} | here))


def test_the_network_stands_alone_without_sarima(ad):
    net, line = np.ones((2, 3, 4)), 3 * np.ones((2, 3, 4))
    out = ad.whole(net, line, np.array([True, False]))
    assert (out[0] == 2).all() and (out[1] == 1).all()


def test_a_half_that_does_not_read_an_input_cannot_deny_it(ad):
    one = np.ones((1, 2, 3, 4))
    fill = {k: one for k in ("stored", "path", "draw1", "draw2", "draw3", "near", "own")}
    p = {"has": np.array([True]), "mean": fill, "network": fill, "sarima": {"stored": np.concatenate([-one[:, :1], 0 * one[:, :1]], 1)}}
    _, two, each, kept = ad.marks(p, ["total", "youth"])
    assert two.all() and kept.all() and not each[:, 0].any() and each[:, 1].all()


def test_closer_favours_the_replacement_that_repeats_the_parts(ad):
    rng = np.random.default_rng(0)
    ours = rng.normal(size=(60, 2, 4))
    out = ad.closer(ours, ours, rng.normal(size=(60, 2, 4)), np.repeat(np.arange(20), 3), np.tile(np.arange(3), 20), 3)
    assert out["same replacement"]["value"] == pytest.approx(1) and out["difference"]["both"][0] > 0


def test_the_stored_reading_follows_the_rule(ad):
    import json

    file = FOLDER / "adopted.json"
    if not file.exists():
        pytest.skip("needs the reading")
    out = json.loads(file.read_text())
    assert out["refits, largest distance between the two forward passes"] < .01 and out["largest residual of the sum"] < 1e-5
    holes = out["windows with a quarter without survey, where both read GDP and prices"]
    assert 0 < holes["cases"] < 40 and max(holes["largest distance by year"].values()) < 1e-4
    for who in ("PSANH", "this forecaster"):
        assert sum(v[who] for v in out["weight by input, four quarters"].values()) == pytest.approx(1)
    assert out["rule"]["same replacement brings the explanations closer"] == (out["traceability"]["four quarters"]["difference"]["both"][0] > 0)
