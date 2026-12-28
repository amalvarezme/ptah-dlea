import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"
sys.path.insert(0, str(HERE))
pytest.importorskip("torch")
import common as cm  # noqa: E402
import modern as mo  # noqa: E402

stored = pytest.mark.skipif(not mo.DATA.exists(), reason="needs the cache")


def test_the_past_given_to_chronos_ends_at_the_origin_and_keeps_only_series_with_values():
    table = np.arange(24.).reshape(8, 3)
    table[:, 2] = np.nan
    one = mo.task(table, first=100, origin=104, every=True)
    assert one["target"].tolist() == table[:5, 0].tolist()
    assert list(one["past_covariates"]) == ["s1"] and one["past_covariates"]["s1"].tolist() == table[:5, 1].tolist()
    assert "past_covariates" not in mo.task(table, first=100, origin=104, every=False)


def test_the_past_starts_at_the_first_known_rate():
    table = np.arange(12.).reshape(6, 2)
    table[:2, 0] = np.nan
    assert mo.task(table, first=0, origin=4, every=True)["target"].tolist() == table[2:5, 0].tolist()


def test_tasks_are_grouped_by_the_series_that_they_have():
    a, b = {"target": 1, "past_covariates": {"s1": 0, "s2": 0}}, {"target": 1, "past_covariates": {"s1": 0}}
    assert mo.alike([a, b, a]) == [[0, 2], [1]] and mo.alike([{"target": 1}] * 2) == [[0, 1]]


@stored
def test_each_origin_is_served_once_by_a_model_fitted_before_its_first_target():
    d = mo.samples()
    idx = np.concatenate([mo.served(d, y) for y in mo.YEARS])
    assert len(idx) == len(set(idx)) and set(d["end"][idx]) == set(range(4 * 2012 - 1, 4 * 2025 + 3))
    for y in mo.YEARS:
        assert (d["end"][mo.served(d, y)] + 1).min() >= 4 * y
        tr, t = cm.fold(d, y)["train"]
        due = d["end"][tr][:, None] + np.arange(1, cm.H + 1)
        assert due[np.isfinite(t[tr])].max() < 4 * y


@stored
def test_later_data_do_not_change_a_forecast_of_tsmixer(monkeypatch):
    monkeypatch.setattr(mo, "EPOCHS", 3)
    d = mo.samples()
    late = d["end"] >= 4 * 2016 + 3
    e = d | {"x": d["x"].copy(), "y": d["y"].copy()}
    rng = np.random.default_rng(0)
    e["x"][late] += rng.normal(size=e["x"][late].shape)
    due = d["end"][:, None] + np.arange(1, cm.H + 1)
    e["y"][due >= 4 * 2016] += 5
    a, b = (mo.mixer(q, 2016, 0, True)[1] for q in (d, e))
    assert np.isfinite(a).all() and np.array_equal(a, b)


@pytest.mark.skipif(not (HERE / "modern.json").exists(), reason="not computed")
def test_the_stored_reading_keeps_the_errors_of_the_earlier_table():
    new, old = json.loads((HERE / "modern.json").read_text()), json.loads((HERE / "full_psanh.json").read_text())["same cut"]
    for v in ("one quarter", "path"):
        t = new["held out"][v]
        assert set(mo.NAMES) <= set(t["mae"]) and len(t["mae"]) == 12
        for m, e in old[v]["mae"].items():
            assert np.isclose(t["mae"]["PTAH" if m == mo.ps.OURS else m], e, atol=1e-9)
        for m, r in old[v]["against " + mo.ps.OURS].items():
            assert np.isclose(new["family of eight"][v][m]["wilcoxon holm"], r["wilcoxon holm"], atol=1e-9)
