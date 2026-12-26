import json
import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def re():
    sys.path.insert(0, str(FOLDER))
    import relevance
    yield relevance
    sys.path.remove(str(FOLDER))


def test_relevance_can_only_make_the_mark_stricter(re):
    value, lrp = np.array([1., -1., 2., 3.]), np.array([.5, 1., -1., 2.])
    assert re.with_relevance(np.array([True, True, True, False]), lrp, value).tolist() == [True, False, False, False]


def test_a_firm_relation_is_kept_only_with_its_sign(re):
    slope = lambda s: {"value": [s] * 4, "both": [[s - .1, s + .1]] * 4}  # noqa: E731
    pooled = {"relations": {p: {v: {m: slope(1.) for m in ("trees", "timexer")} for v in re.fu.NAMES} for p in re.fu.P}}
    now = np.ones((2, len(re.fu.NAMES), 4))
    now[0, 0, 0], now[1, 1, 3] = 0, -1
    firm = {"level": {re.fu.NAMES[0]: [1, 2]}, "last year": {re.fu.NAMES[1]: [4]}}
    assert re.kept(now, pooled, firm) == {"firm": 3, "kept": 1, "lost": [f"level, {re.fu.NAMES[0]}, 1", f"last year, {re.fu.NAMES[1]}, 4"]}


def test_past_mean_uses_no_quarter_of_the_year_of_the_origin(re, monkeypatch):
    end = np.arange(4 * 2000, 4 * 2005)
    level = np.where(end < 4 * 2004, 5., 99.)
    monkeypatch.setattr(re.fu, "moves", lambda d, i: (level[i][:, None], None))
    out = re.past_mean({"end": end, "country": np.zeros(len(end), int)}, np.array([4, 18]))
    assert np.isnan(out[0]) and out[1] == 5


def test_stored_reading(re):
    out = json.loads((FOLDER / "relevance.json").read_text())
    kept = out["inside economies"]["firm relations kept"]
    assert (kept["firm"], kept["kept"], kept["lost"]) == (29, 28, ["level, youth, 2"])
    adds = out["third method"]["last year"]["what relevance adds among the confirmed"]["four quarters"]["difference_at_equal_size"]
    assert adds["both"][0] < 0 < adds["both"][1]  # why relevance stays out of the mark


def test_weight_of_the_reports_repeats_the_reading_of_six_inputs(re):
    import quarters_read as qr
    if not (re.cm.CACHE / "multi-output-quarters").exists():
        pytest.skip("stored parts not at hand")
    q = qr.load()
    now, old = re.weighted(qr.value(q)[:, :, 1, 3], re.ip.data("D"), q["idx"]), json.loads((FOLDER / "observed.json").read_text())["gains"]
    # here a neighbor without data does not count as a statement, which moves the fifth decimal
    assert now["observed"]["difference"]["value"] == pytest.approx(old["forecaster minus no forecaster"]["value"], abs=1e-4)
    assert now["wide"]["difference"]["value"] == pytest.approx(old["forecaster minus no forecaster, wider rule"]["value"], abs=1e-4)


def test_years_and_economies_leave_no_mean(re):
    co, year = (a.ravel() for a in np.meshgrid(np.arange(4), np.arange(5)))
    x = re.without_years(np.random.default_rng(0).normal(size=20) + co + 3 * year, co, year)
    assert max(abs(x[co == k].mean()) for k in range(4)) < 1e-9 and max(abs(x[year == k].mean()) for k in range(5)) < 1e-9
