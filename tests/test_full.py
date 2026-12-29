import json
import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def fu():
    sys.path.insert(0, str(FOLDER))
    import full
    yield full
    sys.path.remove(str(FOLDER))


def slopes(fu, side, members=("trees", "timexer")):
    """Relations whose interval has the given sign [pieces, inputs, horizons]; 0 leaves zero inside."""
    q = lambda i, j: {"value": [0] * 4, "both": [[.1, .2] if s > 0 else [-.2, -.1] if s < 0 else [-.1, .1] for s in side[i, j]]}  # noqa: E731
    return {"relations": {p: {v: {m: q(i, j) for m in members} for j, v in enumerate(fu.NAMES)} for i, p in enumerate(fu.P)}}


def test_the_first_series_gives_the_movement_of_each_input(fu):
    channels = [*fu.cm.CHANNELS, *fu.ip.ARMS["D"]]
    assert dict(zip(fu.NAMES, (channels[k] for k in fu.FIRST))) == {"total": "une15", "youth": "une1524", "education": "une_bas", "participation": "part15", "employment": "emp15", "long_term": "ltu12", "adult": "une25",
                                                                   "composition": "share_adv", "output": "gdp", "prices": "cpi", "expected growth": "growth_ahead", "sentiment": "sentiment",
                                                                   "vacancies": "vacancies", "protection": "protection", "union density": "union", "self-employment": "self_employed", "job loss": "p_EU", "job finding": "p_UE", "inactivity": "p_UI"}


def test_a_relation_is_firm_only_if_every_reading_keeps_it(fu):
    side = np.zeros((2, len(fu.NAMES), 4))
    side[0, 0], side[1, 3, 2] = -1, 1
    res = {n: slopes(fu, side) for n in fu.READINGS}
    assert (fu.firm(res) == side).all()
    other = side.copy()
    other[0, 0, 1] = 0
    assert fu.firm(res | {"near": slopes(fu, other)})[0, 0].tolist() == [-1, 0, -1, -1]
    assert (fu.firm(res | {"own": slopes(fu, other)}) == side).all()  # the own past describes and does not decide


def test_members_must_share_the_sign(fu):
    side = np.ones((2, len(fu.NAMES), 4))
    t = slopes(fu, side)
    t["relations"]["level"]["youth"]["trees"] = {"value": [0] * 4, "both": [[-.2, -.1]] * 4}
    assert (fu.clear(t)[0, 1] == 0).all() and fu.clear(t).sum() == (2 * len(fu.NAMES) - 1) * 4


def test_the_grades_split_the_weight_of_the_reasons(fu):
    rng = np.random.default_rng(0)
    value, flag = rng.normal(size=(50, len(fu.NAMES))), lambda: rng.random((50, len(fu.NAMES))) > .5  # noqa: E731
    out = fu.grades(value, flag(), flag(), flag())
    assert sum(v["reasons"] for v in out.values()) == 50 * len(fu.NAMES) and sum(v["weight"] for v in out.values()) == pytest.approx(1)


def test_the_stored_reading_is_whole(fu):
    file = FOLDER / "full.json"
    if not file.exists():
        pytest.skip("needs the reading")
    out = json.loads(file.read_text())
    assert out["cases"] == 480 and out["largest residual of the sum"] < 1e-5
    assert sum(v["weight"] for v in out["grades"].values()) == pytest.approx(1)
    assert sum(v["reasons"] for v in out["grades"].values()) == out["last year"]["reasons, four quarters"] - out["inputs not read"]["reasons, four quarters"]
    r = out["firm relations"]
    for k in ("PSANH", "SARIMA", "LSTNet", "ridge"):
        assert all(r[k]["also firm here, same sign"][p] + r[k]["opposite signs"][p] <= min(r["firm"][p], r[k]["firm"][p]) for p in fu.P)
        assert all(r["firm in every forecaster that reads the input"][p] <= r["firm"][p] for p in fu.P)


def test_agreement_counts_only_forecasters_that_read_the_input(fu, monkeypatch):
    monkeypatch.setattr(fu.hy, "interval", lambda f, co, year: {"value": float(f(np.ones(len(co))))})
    monkeypatch.setattr(fu.hy, "matched", lambda *a: {"difference_at_equal_size": None})
    value = np.array([[1., 1.], [1., -1.], [-1., 1.], [1., 1.]])
    others = {"a": np.array([[1., -1.], [1., -1.], [-1., 1.], [-1., 1.]]), "b": np.array([[0., 1.], [0., -1.], [0., 1.], [0., 1.]])}
    said = np.array([[1, 0], [1, 1], [0, 1], [0, 1]], bool)
    out = fu.consensus(value, others, said, np.arange(4), np.arange(4))
    assert out["all agree"] == 6 / 8 and out["documented, all agree"] == 5 / 6 and out["documented, some do not"] == 0
    assert out["equal sign with each"] == {"a": .75, "b": 1.}


def test_the_firm_relations_of_all_leave_out_what_sarima_does_not_read(fu):
    side = np.zeros((2, len(fu.NAMES), 4))
    side[0, 0], side[0, 1] = -1, 1
    line = np.zeros((2, len(fu.NAMES), 4))
    line[0, 0] = -1
    res = {"this forecaster": {n: slopes(fu, side) for n in fu.READINGS}, "SARIMA": {n: slopes(fu, line, ("whole",)) for n in fu.READINGS}}
    out = fu.compared(res)
    assert out["firm in every forecaster that reads the input"]["level"] == 8 and out["SARIMA"]["also firm here, same sign"]["level"] == 4


def test_parts_that_cancel_inside_the_tied_inputs_vanish_when_joined(fu):
    v = np.zeros((2, len(fu.NAMES), 3, 4))
    at = [fu.NAMES.index(n) for n in ("total", "participation", "employment", "youth")]
    v[:, at, 0, fu.H4] = [5.0, -2.0, -2.5, 0.25]
    got = fu.offset(v)
    assert np.isclose(got["size"], 9.75) and np.isclose(got["net"], 0.75) and np.isclose(got["size with the tied inputs joined"], 0.75)


def test_the_block_of_the_tied_inputs_adds_their_pieces_for_each_case(fu):
    parts = np.random.default_rng(0).normal(size=(5, len(fu.NAMES), 3, 4))
    tied = [fu.NAMES.index(v) for v in ("total", "participation", "employment")]
    assert np.allclose(fu.block(parts), [sum(parts[i, j, k, 3] for j in tied for k in range(3)) for i in range(5)])


def test_the_modules_come_from_the_folder_of_the_forecaster(fu):
    assert Path(fu.ot.__file__).parent == Path(fu.ad.__file__).parent == FOLDER
