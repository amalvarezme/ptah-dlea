"""Checks for the joint local biplot of SHAP values, forecast and reports."""
import numpy as np
import pytest

from FG_TPL_Benchmark import evidence_biplot as eb
from FG_TPL_Benchmark import evidence_rag as er

K = len(er.VARIABLES)


def rows(n=60, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        x = rng.normal(size=len(er.LABELS))
        first = [er.LABELS.index(v) for v in er.VARIABLES]
        out.append({"country": f"C{i % 6}", "group": "g", "end": 100 + i // 6, "x": x, "y": float(x[0] + rng.normal() * 0.1), "change": x[first].tolist()})
    return out


def test_what_reports_state_becomes_the_mean_contribution_of_known_origins_with_that_direction():
    r = rows()
    now = 109
    known = [q for q in r if q["end"] + er.LEAD <= now]
    phi = er.forecast(r, known, now)[2]
    ch = np.array([q["change"] for q in known])
    t = eb.stated_effects(r, now)
    assert t["total"]["rise"] == pytest.approx(phi[ch[:, 0] >= er.TOL, 0].mean())
    assert t["total"]["fall"] == pytest.approx(phi[ch[:, 0] <= -er.TOL, 0].mean())
    later = [{**q, "y": 99.0, "change": [9.0] * K} if q["end"] + er.LEAD > now else q for q in r]
    assert eb.stated_effects(later, now) == t  # nothing after the date of the forecast enters


def test_an_input_that_reports_do_not_state_contributes_nothing():
    t = {v: {"rise": 1.0, "fall": -1.0, "stable": 0.1} for v in er.VARIABLES}
    got = eb.report_vector(["rise", "not_stated", "stable", "fall", "not_stated", "not_stated"], t)
    assert got.tolist() == [1.0, 0.0, 0.1, -1.0, 0.0, 0.0]


def test_forecast_axis_is_the_sum_of_the_input_axes_and_lies_on_the_horizontal():
    phi = np.random.default_rng(1).normal(size=(30, K)) * [3, 2, 1, 1, .5, .5]
    b = eb.fit(phi)
    assert np.allclose(b["axes"].sum(0), b["forecast_axis"]) and b["forecast_axis"][0] > 0 and abs(b["forecast_axis"][1]) < 1e-12
    assert np.allclose(b["plane"] @ b["plane"].T, np.eye(2))


def test_rank_two_contributions_and_forecast_are_read_without_error():
    rng = np.random.default_rng(2)
    phi = rng.normal(size=(20, 2)) @ rng.normal(size=(2, K)) + 0.3
    b = eb.fit(phi)
    z = eb.place(b, phi)
    assert np.allclose(eb.recover(b, z), phi)
    assert np.allclose(eb.read_forecast(b, z), phi.sum(1))
    assert eb.fidelity(b, phi)["contributions"] == pytest.approx(1) and eb.fidelity(b, phi)["forecast"] == pytest.approx(1)


def test_joint_plane_reads_every_forecast_exactly_for_both_vectors_of_an_economy():
    phi, doc = np.random.default_rng(5).normal(size=(2, 25, K))
    b = eb.fit(phi, doc)
    assert np.allclose(b["axes"].sum(0), b["forecast_axis"]) and b["forecast_axis"][0] == pytest.approx(K ** .5) and abs(b["forecast_axis"][1]) < 1e-12
    assert np.allclose(eb.read_forecast(b, eb.place(b, phi)), phi.sum(1)) and np.allclose(eb.read_forecast(b, eb.place(b, doc)), doc.sum(1))
    assert np.allclose(b["centre"], phi.mean(0))  # the reports turn the plane, they do not move its origin
    x = np.vstack([phi, doc])
    miss = lambda h: ((x - h) ** 2).sum()  # noqa: E731
    got = miss(eb.recover(b, eb.place(b, x)))
    c = x - b["centre"]
    assert got <= miss(b["centre"] + c @ b["plane"].T @ b["plane"]) + 1e-9  # calibrated axes read no worse than a perpendicular projection
    for w in np.random.default_rng(6).normal(size=(200, K)):  # no other vertical, read with its own best axes, keeps more
        d = np.column_stack([np.ones(len(x)), x.sum(1), x @ w])
        assert got <= miss(d @ np.linalg.lstsq(d, x, rcond=None)[0]) + 1e-9


def test_contrast_of_two_economies_adds_up_to_the_difference_of_their_forecasts():
    phi, doc = np.random.default_rng(3).normal(size=(2, 5, K))
    c = eb.contrast(phi, doc, 1, 4)
    assert sum(c["shap"]) == pytest.approx(phi[1].sum() - phi[4].sum()) and c["forecast"] == pytest.approx(sum(c["shap"]))
    assert sum(c["reports"]) == pytest.approx(c["forecast_from_reports"]) == pytest.approx(doc[1].sum() - doc[4].sum())


def test_held_out_economies_do_not_shape_the_plane_that_describes_them():
    rng = np.random.default_rng(4)
    phi, co = rng.normal(size=(40, K)), np.repeat(np.arange(8).astype(str), 5)
    a = eb.held_out(phi, co, 1)
    assert eb.held_out(phi, co, 1, phi) <= a + .1
    phi2 = np.column_stack([rng.normal(size=(40, 2)), np.zeros((40, K - 2))])
    assert 0 < a < 1 and eb.held_out(phi2, co, 1) == pytest.approx(1)
