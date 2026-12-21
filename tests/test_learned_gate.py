"""Tests for the learned reliability gate (cross-fitted logistic scores over the xai_baselines assay rows)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from FG_TPL_Benchmark import learned_gate as lg

TOY_FOLDS = {"A": (1, 2), "B": (3, 4)}


def _row(seed, set_name, loss, rng, informative="md"):
    r = {"seed": seed, "set": set_name, "encoder": "identity", "loss": float(loss)}
    for f in lg.FEATURES:
        r[f] = float(rng.normal())
    if informative:
        r[informative] = float(2.0 * (1 - loss) - 1.0)  # perfectly separates loss
    r["b4"] = float(rng.normal())
    r["fgtpl"] = float(rng.normal())
    return r


def _toy_rows(n_per=40, informative="md", seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in (1, 2, 3, 4):
        for st in ("calibration", "shift"):
            for _ in range(n_per):
                rows.append(_row(s, st, rng.random() < 0.4, rng, informative))
    return rows


def test_cross_fitting_never_fits_on_a_seed_it_scores(monkeypatch):
    rows = _toy_rows()
    cal = [r for r in rows if r["set"] == "calibration"]
    sh = [r for r in rows if r["set"] == "shift"]
    seen = []
    orig = lg.fit_logistic

    def spy(X, y):
        seen.append(len(y))
        return orig(X, y)

    monkeypatch.setattr(lg, "fit_logistic", spy)
    scores, info = lg.cross_fit(cal, sh, TOY_FOLDS)
    for name, d in info.items():
        assert set(d["fit_seeds"]).isdisjoint(d["scored_seeds"])
    assert set(info["A"]["fit_seeds"]) == {3, 4} and set(info["A"]["scored_seeds"]) == {1, 2}
    assert len(seen) == 2 * len(lg.LEARNED_ARMS)
    assert all(not np.isnan(v).any() for v in scores.values())
    # scores of fold-A rows equal those of a model fitted on fold-B calibration rows only
    fit = [r for r in cal if r["seed"] in (3, 4)]
    m = orig(lg._matrix(fit, lg.LEARNED_ARMS["L2"]), 1 - np.array([r["loss"] for r in fit]))
    ia = [i for i, r in enumerate(sh) if r["seed"] in (1, 2)]
    exp = lg.predict_logistic(m, lg._matrix([sh[i] for i in ia], lg.LEARNED_ARMS["L2"]))
    assert np.allclose(scores["L2"][ia], exp)


def test_standardization_uses_fitting_rows_only():
    rng = np.random.default_rng(1)
    X = rng.normal(5.0, 3.0, size=(60, 2))
    y = (X[:, 0] > 5).astype(float)
    m = lg.fit_logistic(X, y)
    assert np.allclose(m["mean"], X.mean(axis=0)) and np.allclose(m["sd"], X.std(axis=0))
    # scoring rows from a shifted distribution must not change the stored standardization
    before = (m["mean"].copy(), m["sd"].copy())
    lg.predict_logistic(m, X + 100.0)
    assert np.allclose(m["mean"], before[0]) and np.allclose(m["sd"], before[1])
    # constant feature: SD replaced by 1, no NaN
    Xc = np.column_stack([X[:, 0], np.full(60, 2.0)])
    mc = lg.fit_logistic(Xc, y)
    assert mc["sd"][1] == 1.0 and np.isfinite(lg.predict_logistic(mc, Xc)).all()


def test_common_row_filtering_drops_any_missing_feature_for_all_arms():
    rng = np.random.default_rng(2)
    rows = [_row(1, "shift", 0, rng) for _ in range(6)]
    rows[0]["sh"] = None
    rows[1]["stability"] = float("nan")
    rows[2]["fgtpl"] = None
    keep, dropped = lg.common_rows(rows)
    assert dropped == 3 and len(keep) == 3
    assert all(r["sh"] is not None and np.isfinite(r["stability"]) for r in keep)


def test_informative_feature_beats_noise_arm():
    rows = _toy_rows(n_per=60, informative="md")
    res = lg.evaluate_encoder(rows, TOY_FOLDS)
    risk = {a: res["mean_risk"][a]["mean"] for a in lg.ALL_ARMS}
    assert risk["L2+MD"] < risk["L2"] - 0.05
    assert risk["L2+MD"] < risk["L2+SH"] and risk["L2+MD"] < risk["B4"]
    assert res["rows_dropped"] == {"calibration": 0, "shift": 0}
    assert set(res["mean_risk_by_coverage"]) == {f"{c:.1f}" for c in lg.COVERAGES}
    assert res["folds"]["A"]["models"]["L2+MD"]["features"] == ["margin", "stability", "md", "resistance"]


def test_statistics_primary_holm_and_secondary_keys():
    rows = _toy_rows(n_per=30, informative="md")
    # need >=5 seeds for paired stats: replicate toy seeds into 6 seeds with 3+3 folds
    rng = np.random.default_rng(5)
    rows = [_row(s, st, rng.random() < 0.4, rng, "md") for s in range(1, 7) for st in ("calibration", "shift") for _ in range(30)]
    folds = {"A": (1, 2, 3), "B": (4, 5, 6)}
    summ = lg.aggregate({"identity": rows, "transformer": rows}, folds)
    prim = summ["statistics"]["primary_risk_L2_minus_L2+MD"]
    assert set(prim) == {"identity", "transformer"}
    for st in prim.values():
        assert st["mean"] > 0 and isinstance(st["adds_value"], bool)
        assert {"ci95_lo", "ci95_hi", "p_wilcoxon_greater", "p_holm_greater", "rank_biserial"} <= set(st)
    sec = summ["statistics"]["secondary_risk_a_minus_b_two_sided"]["identity"]
    assert set(sec) == {"L2+SH_minus_L2+MD", "L2+IG_minus_L2+MD", "B4_minus_L2+MD", "FGTPL_margin_drop_minus_L2+MD"}
    assert all("p_holm_two_sided" in s for s in sec.values())


def test_declaration_only_does_not_compute(tmp_path: Path):
    decl = lg.run_benchmark(output_dir=tmp_path, execute=False)
    assert (tmp_path / "declaration.json").exists()
    assert not (tmp_path / "summary.json").exists() and not (tmp_path / "rows.json").exists()
    d = json.loads((tmp_path / "declaration.json").read_text())
    assert d == decl
    assert d["folds"]["A"][0] == 1701 and d["folds"]["A"][-1] == 1712 and d["folds"]["B"][0] == 1713 and d["folds"]["B"][-1] == 1725
    assert set(d["arms"]) >= {"L2", "L2+MD", "L2+SH", "L2+IG", "B4", "FGTPL_margin_drop"}
    assert "Holm p < 0.05" in d["hypothesis_decision_rule"]


def test_benchmark_entry_point_runs_on_tiny_config(tmp_path: Path):
    out = lg.run_benchmark(
        output_dir=tmp_path, seeds=(1701, 1702), representations=("identity",), n_refits=2, valid_draws=8,
        max_attempts=96, max_episodes=8, ig_steps=16, workers=1, folds={"A": (1701,), "B": (1702,)}, execute=True,
    )
    rows = json.loads((tmp_path / "rows.json").read_text())["identity"]
    assert {r["set"] for r in rows} == {"calibration", "shift"} and {r["seed"] for r in rows} == {1701, 1702}
    assert set(lg.FEATURES) <= set(rows[0]) and "loss" in rows[0] and "b4" in rows[0] and "fgtpl" in rows[0]
    summ = json.loads((tmp_path / "summary.json").read_text())["summary"]
    enc = summ["encoders"]["identity"]
    assert set(enc["mean_risk"]) == set(lg.ALL_ARMS)
    assert "primary_risk_L2_minus_L2+MD" in summ["statistics"]
    assert out["summary"]["encoders"]["identity"]["rows_kept"]["shift"] >= 0
