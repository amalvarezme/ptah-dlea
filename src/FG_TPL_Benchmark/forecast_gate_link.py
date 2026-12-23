"""FG-TPL as a forecaster-agnostic confidence layer, and the forecast correction applied to SARIMA.

Pre-declared before running, nothing tuned on these results:

(A) The FG-TPL gate of the pre-pandemic forecast-correction analysis (identity representation, calibration
    2017Q1-2019Q4, rule `B7_margin_dev+B5_M`) is reused unchanged through `real_ilostat_prepand_b9_b10._run_rep`. Every
    replay origin whose episode has a gate decision is split into accepted and refused. For each forecaster stored in
    `real-ilostat-forecast-detail/forecasts.csv`, the path MAE is averaged within economies first, and the accepted minus
    refused difference is bootstrapped over economies (seed 1701). A risk-coverage curve orders the episodes by the margin
    M_i, and separately by the margin drop Delta M_i, at the coverage grid of `FG_TPL.evaluation.GRID`.
(B) The correction rule of `real_ilostat_prepand_b9_b10` (k = 5 development windows of other economies, inverse distance
    weights, factor 1/4, accepted analogies only) is applied to SARIMA, with the errors SARIMA makes on the
    pre-pandemic development windows. It is compared with plain SARIMA by the paired bootstrap of
    `real_ilostat_forecast_detail.paired`.
(C) Three illustrative accepted episodes, one per prototype, are the ones with the largest margin drop; ties are broken by
    the earlier end quarter, then by economy code. The nearest analog is the medoid episode of the assigned prototype.

`--rule margin_stability` repeats (A) and (B) with the margin + stability rule (B4) in place of the conjunctive rule. Episodes,
thresholds of the two shared conditions, forecasts and bootstrap are the same; it also orders episodes by the B4 score.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from FG_TPL import comparators, forecasting
from FG_TPL.evaluation import GRID
from FG_TPL.policies import quota_from_raw
from FG_TPL_Benchmark import real_ilostat_forecast_detail as det
from FG_TPL_Benchmark import real_ilostat_prepand_b9_b10 as prepand
from FG_TPL_Benchmark.e3_campaign import _set_single_thread
from FG_TPL_Benchmark.real_ilostat_poc import (
    EXPECTED_SHA256, HORIZON, MIN_INTENSITY, Q_REPLAY_END, Q_REPLAY_START, _country_balanced_weights, _extract_e5_origins,
    _extract_w8_episodes,
)

N_BOOT = 4999
SEED = 1701
FORECASTERS = ("sarima_local", "ridge_pooled", "elastic_net", "gaussian_process", "mlp", "nhits", "tft", "seasonal_naive",
               "itransformer")
LAM = 0.25
RULES = {"conjunctive": ("key_acc_margin", "B7_margin_dev+B5_M"), "margin_stability": ("key_acc_b4", "B4")}
K_DONORS = 5


def _economy_mean(values: np.ndarray, countries: np.ndarray) -> float:
    return float(np.mean([values[countries == c].mean() for c in np.unique(countries)]))


def accepted_minus_refused(path_err: np.ndarray, accepted: np.ndarray, countries: np.ndarray, *, n_boot: int = N_BOOT,
                           seed: int = SEED) -> dict[str, Any]:
    """Accepted minus refused path error, averaged within economy first, bootstrap over economies having both arms."""
    err, acc, c = np.asarray(path_err, float), np.asarray(accepted, bool), np.asarray(countries)
    per = {str(k): float(err[(c == k) & acc].mean() - err[(c == k) & ~acc].mean())
           for k in np.unique(c) if ((c == k) & acc).any() and ((c == k) & ~acc).any()}
    d = np.array(list(per.values()))
    out: dict[str, Any] = {"n_accepted": int(acc.sum()), "n_refused": int((~acc).sum()), "n_economies_both": int(len(d)),
                           "per_economy": per}
    if len(d) < 2:
        return {**out, "diff": None, "ci95": None, "p": None}
    b = d[np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    p = 2 * min((1 + (b <= 0).sum()) / (n_boot + 1), (1 + (b >= 0).sum()) / (n_boot + 1))
    return {**out, "diff": float(d.mean()), "ci95": [float(q) for q in np.quantile(b, [0.025, 0.975])], "p": float(min(p, 1.0)),
            "mean_accepted": _economy_mean(err[acc], c[acc]), "mean_refused": _economy_mean(err[~acc], c[~acc])}


def risk_coverage(score: np.ndarray, path_err: np.ndarray, countries: np.ndarray, *, grid=GRID) -> list[dict[str, Any]]:
    """Path error of the episodes kept at each coverage when the highest scores are kept first (stable order)."""
    s, e, c = np.asarray(score, float), np.asarray(path_err, float), np.asarray(countries)
    ok = np.isfinite(s) & np.isfinite(e)
    s, e, c = s[ok], e[ok], c[ok]
    order = np.argsort(-s, kind="stable")
    out = []
    for cov in grid:
        q = quota_from_raw(cov, len(s))
        kept = order[:q]
        out.append({"coverage": float(cov), "n_kept": int(q), "n_economies": int(len(np.unique(c[kept]))) if q else 0,
                    "path_mae": _economy_mean(e[kept], c[kept]) if q else None})
    return out


def window_shape(hist: np.ndarray) -> np.ndarray:
    z = np.asarray(hist, float) - np.mean(hist)
    return z / max(float(np.linalg.norm(z)), MIN_INTENSITY)


def sarima_correction(base: np.ndarray, accepted: np.ndarray, rep_shapes: np.ndarray, rep_countries: np.ndarray,
                      dev_shapes: np.ndarray, dev_countries: np.ndarray, dev_errors: np.ndarray, *, k: int = K_DONORS,
                      lam: float = LAM) -> np.ndarray:
    """The correction rule of `real_ilostat_prepand_b9_b10`, for any baseline forecaster and its development errors."""
    out = np.array(base, dtype=float, copy=True)
    shrink = np.full(out.shape[1], lam)
    for i in np.flatnonzero(accepted):
        elig = np.flatnonzero(dev_countries != rep_countries[i])
        dist = np.linalg.norm(dev_shapes[elig] - rep_shapes[i][None, :], axis=1)
        top = np.argsort(dist)[:k]
        w = 1.0 / np.maximum(dist[top], 1e-3)
        out[i] = forecasting.donor_correction(out[i], dev_errors[elig[top]], w / w.sum(), shrink, True)
    return out


def pick_illustrations(g: pd.DataFrame, n: int = 3) -> list[tuple[str, int]]:
    """Per prototype, the accepted episode with the largest margin drop (ties: earlier end, then economy code)."""
    picks = []
    acc = g[g["accepted"] & np.isfinite(g["margin_drop"].astype(float))]
    for proto in sorted(acc["prototype"].unique()):
        s = acc[acc["prototype"] == proto].sort_values(["margin_drop", "end", "country"], ascending=[False, True, True])
        picks.append((str(s.iloc[0]["country"]), int(s.iloc[0]["end"])))
    return picks[:n]


def decisions(gate_res: dict[str, Any], rule: str) -> dict[str, bool]:
    return gate_res[RULES[rule][0]]


def analyse(rows: pd.DataFrame, y: np.ndarray, preds: dict[str, np.ndarray], *, n_boot: int = N_BOOT,
            seed: int = SEED) -> dict[str, Any]:
    """Accepted-minus-refused path MAE and risk-coverage curves of every forecaster. `rows` has one row per origin."""
    acc, c = rows["accepted"].to_numpy(bool), rows["country"].to_numpy()
    out: dict[str, Any] = {"counts": {"accepted": int(acc.sum()), "refused": int((~acc).sum())},
                           "accepted_minus_refused": {}, "risk_coverage": {}}
    scores = [s for s in ("margin", "margin_drop", "gate_score") if s in rows]
    out["risk_coverage"] = {s: {} for s in scores}
    if "group" in rows:
        grp = rows.assign(accepted=acc).groupby("group")["accepted"].agg(["sum", "count"])
        out["counts_by_group"] = {str(g): {"accepted": int(r["sum"]), "refused": int(r["count"] - r["sum"]),
                                           "n_economies": int(rows.loc[rows["group"] == g, "country"].nunique())}
                                  for g, r in grp.iterrows()}
        out["counts_by_economy"] = {str(k): {"accepted": int(acc[c == k].sum()), "refused": int((~acc[c == k]).sum())}
                                    for k in np.unique(c)}
    for name, p in preds.items():
        err = np.abs(p - y).mean(1)
        ok = np.isfinite(err)
        out["accepted_minus_refused"][name] = accepted_minus_refused(err[ok], acc[ok], c[ok], n_boot=n_boot, seed=seed)
        for score in scores:
            out["risk_coverage"][score][name] = risk_coverage(rows[score].to_numpy(float)[ok], err[ok], c[ok])
    p = {k: v["p"] for k, v in out["accepted_minus_refused"].items() if v["p"] is not None}
    for k, v in det.holm(p).items():
        out["accepted_minus_refused"][k]["p_holm"] = float(v)
    return out


def capture_gate(df: pd.DataFrame, n_refits: int = 30) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list, list]:
    """Run the existing identity-representation gate, and record margin, margin drop and prototype of each episode."""
    dev_s2 = _extract_w8_episodes(df, stride=2)
    tr_eps = [e for e in dev_s2 if e["end"] <= prepand.Q_TR_END_PP]
    ca_eps = [e for e in dev_s2 if prepand.Q_CA_START_PP <= e["end"] <= prepand.Q_CA_END_PP]
    rep_eps = [e for e in _extract_w8_episodes(df, stride=1) if Q_REPLAY_START <= e["end"] <= Q_REPLAY_END]
    seen: dict[str, dict[str, Any]] = {}
    original = prepand.assay_episode_with_b9_b10

    def recording(ep, **kw):
        res = original(ep, **kw)
        seen[ep["key"]] = {"margin": float(kw["orig_margin"]), "margin_drop": res["fid_mdrop"],
                           "prototype": int(kw["incumbent"]), "medoid": np.asarray(kw["med_vectors"][kw["incumbent"]])}
        return res

    prepand.assay_episode_with_b9_b10 = recording
    try:
        res = prepand._run_rep({"rep": "identity", "seed": SEED, "tr_eps": tr_eps, "ca_eps": ca_eps, "rep_eps": rep_eps,
                                "n_refits": n_refits})
    finally:
        prepand.assay_episode_with_b9_b10 = original
    return res, seen, tr_eps, rep_eps


def sarima_development_errors(df: pd.DataFrame, dev_pp: list[dict[str, Any]], cache: Path | None) -> np.ndarray:
    """SARIMA forecast errors (target minus prediction) on the pre-pandemic development windows, calendar-aligned."""
    if cache is not None and cache.exists():
        return np.load(cache)
    pred = comparators.predict_local_sarima_changes(det.calendar_prefixes(df, dev_pp), horizon=HORIZON)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, pred)
    return pred


def _following_changes(df: pd.DataFrame, country: str, end_q: int) -> list[float | None]:
    s = df[df["country"] == country].set_index("quarter")["une15"]
    base = s.get(end_q)
    return [None if base is None or (end_q + k) not in s.index or not np.isfinite(s[end_q + k]) else float(s[end_q + k] - base)
            for k in range(1, HORIZON + 1)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, default=Path("../../.papersmith/cache/oe1-r05/ilostat/panel.csv"))
    ap.add_argument("--forecasts", type=Path, default=Path("FG-TPL/Benchmarks/real-ilostat-forecast-detail/forecasts.csv"))
    ap.add_argument("--prepand-summary", type=Path, default=Path("FG-TPL/Benchmarks/real-ilostat-prepand-b9-b10/summary.json"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=None, help="where the SARIMA development forecasts are cached")
    ap.add_argument("--n-refits", type=int, default=30)
    ap.add_argument("--rule", choices=sorted(RULES), default="conjunctive")
    a = ap.parse_args(argv)
    _set_single_thread()
    t0 = time.perf_counter()
    import hashlib

    sha = hashlib.sha256(a.panel.resolve().read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise ValueError(f"SHA mismatch: {sha}")
    df = pd.read_csv(a.panel)
    gate_res, seen, tr_eps, rep_eps = capture_gate(df, a.n_refits)
    acc_key = decisions(gate_res, a.rule)

    dev_o, rep_o = _extract_e5_origins(df)
    dev_pp = [o for o in dev_o if o["target_end_q"] <= prepand.Q_CA_END_PP]
    fc = pd.read_csv(a.forecasts)
    n = len(rep_o)
    first = fc[fc["lead"] == 1].reset_index(drop=True)
    assert len(first) == n and (first["country"].to_numpy() == [o["country"] for o in rep_o]).all() \
        and (first["origin_q"].to_numpy() == [o["origin_q"] for o in rep_o]).all(), "forecast table and replay origins differ"
    fc = fc.sort_values(["country", "origin_q", "lead"]).reset_index(drop=True)
    y = fc["actual_change"].to_numpy().reshape(n, HORIZON)
    preds = {k: fc[k].to_numpy().reshape(n, HORIZON) for k in FORECASTERS}
    c_rp = np.array([o["country"] for o in rep_o])
    keys = [f"{o['country']}:{o['origin_q']}" for o in rep_o]
    has = np.array([k in acc_key for k in keys])
    accepted_all = np.array([bool(acc_key.get(k, False)) for k in keys])

    rows = pd.DataFrame({"country": c_rp, "group": [o["group"] for o in rep_o], "origin_q": [o["origin_q"] for o in rep_o],
                         "accepted": accepted_all,
                         "margin": [seen[k]["margin"] if k in seen else np.nan for k in keys],
                         "margin_drop": [np.nan if k not in seen or seen[k]["margin_drop"] is None else seen[k]["margin_drop"]
                                         for k in keys]})
    if a.rule == "margin_stability":
        rows["gate_score"] = [np.nan if gate_res["key_score_b4"].get(k) is None else gate_res["key_score_b4"][k] for k in keys]
    link = analyse(rows[has].reset_index(drop=True), y[has], {k: v[has] for k, v in preds.items()})
    link["n_origins_total"], link["n_origins_with_gate_decision"] = int(n), int(has.sum())

    # SARIMA with the existing correction rule
    dev_sh = np.stack([window_shape(o["hist"]) for o in dev_pp])
    rep_sh = np.stack([window_shape(o["hist"]) for o in rep_o])
    c_dev = np.array([o["country"] for o in dev_pp])
    y_dev = np.stack([o["target"] for o in dev_pp])
    cache = None if a.cache_dir is None else a.cache_dir / "sarima_dev_pp.npy"
    err_sarima = y_dev - sarima_development_errors(df, dev_pp, cache)
    corr = sarima_correction(preds["sarima_local"], accepted_all, rep_sh, c_rp, dev_sh, c_dev, err_sarima)
    # sanity: the same function reproduces the stored ridge correction analysis
    x_tr = np.stack([o["feat"] for o in dev_pp])
    fit = forecasting.fit_f0_direct_ridge(x_tr, y_dev, _country_balanced_weights(c_dev), alpha_rid=0.001)
    pr = forecasting.predict_ridge(fit, np.stack([o["feat"] for o in rep_o]))
    ridge_corr = sarima_correction(pr, accepted_all, rep_sh, c_rp, dev_sh, c_dev, y_dev - forecasting.predict_ridge(fit, x_tr))
    stored = json.loads(a.prepand_summary.read_text())["f5_margin_prepand_replay"]
    ridge = {"n_forecasts_changed": int((np.abs(ridge_corr - pr).max(1) > 0).sum()),
             "corrected_minus_plain": det.paired(y, ridge_corr, pr, c_rp),
             "h1_as_in_prepand": prepand._paired_bootstrap_ci(np.abs(y[:, 0] - ridge_corr[:, 0]) - np.abs(y[:, 0] - pr[:, 0]), c_rp, n_boot=N_BOOT)}
    ridge_check = {"n_used_here": int(accepted_all.sum()), "n_used_stored": stored["n_used"],
                   "f5_path_mae_micro_here": float(np.mean(np.abs(y - ridge_corr))), "f5_path_mae_micro_stored": stored["f5_margin_metrics"]["path_mae_micro"]}

    ok = np.isfinite(preds["sarima_local"]).all(1)
    plain_m = det.metrics(y[ok], preds["sarima_local"][ok], c_rp[ok], det.seasonal_scale(df))
    corr_m = det.metrics(y[ok], corr[ok], c_rp[ok], det.seasonal_scale(df))
    changed = int((np.abs(corr - preds["sarima_local"]).max(1) > 0).sum())
    sarima = {"n_forecasts": int(ok.sum()), "n_accepted_corrected": int(accepted_all.sum()), "n_forecasts_changed": changed,
              "plain": {"path_mae": plain_m["path_mae"], "mae_h": plain_m["mae_h"]},
              "corrected": {"path_mae": corr_m["path_mae"], "mae_h": corr_m["mae_h"]},
              "corrected_minus_plain": det.paired(y[ok], corr[ok], preds["sarima_local"][ok], c_rp[ok]),
              "ridge_reproduction_check": ridge_check,
              "settings": {"k": K_DONORS, "factor": LAM, "weights": "inverse distance, floor 1e-3", "development": "2017Q1-2019Q4 targets"}}

    # illustrative episodes
    g = pd.DataFrame([{"country": k.split(":")[0], "end": int(k.split(":")[1]), "prototype": v["prototype"],
                       "accepted": bool(acc_key[k]), "margin_drop": v["margin_drop"] if v["margin_drop"] is not None else np.nan}
                      for k, v in seen.items() if k in acc_key and k in set(keys)])
    ep_by_key = {e["key"]: e for e in rep_eps}
    illustrations = []
    for country, end in pick_illustrations(g):
        key, i = f"{country}:{end}", keys.index(f"{country}:{end}")
        v, ep = seen[key], ep_by_key[key]
        d = [float(np.linalg.norm(t["shape"] - v["medoid"])) for t in tr_eps]
        an = tr_eps[int(np.argmin(d))]
        illustrations.append({
            "rule": "accepted episode with the largest margin drop within its prototype", "country": country, "group": ep["group"],
            "end_quarter": end, "period_end": ep["period_end"], "prototype": v["prototype"], "margin": v["margin"],
            "margin_drop": v["margin_drop"], "history_8q_rates": ep["raw_unadj"].tolist(), "origin_rate": rep_o[i]["origin_rate"],
            "actual_next_four_changes": y[i].tolist(), "forecasts": {k: p[i].tolist() for k, p in preds.items()},
            "sarima_corrected": corr[i].tolist(),
            "analog": {"country": an["country"], "end_quarter": an["end"], "period_end": an["period_end"],
                       "shape_distance_to_prototype_medoid": float(min(d)), "history_8q_rates": an["raw_unadj"].tolist(),
                       "next_four_realised_changes": _following_changes(df, an["country"], an["end"])},
        })

    out = {"context": __doc__.strip().split("\n\n")[0], "panel_sha256": sha, "seed": SEED, "n_boot": N_BOOT, "coverage_grid": list(GRID),
           "gate": {"rule": f"{RULES[a.rule][1]}, identity representation, calibration 2017Q1-2019Q4",
                    "native_coverage": gate_res["native_coverage"][RULES[a.rule][1]], "thresholds_b4": gate_res["thresholds_b4"]},
           "forecaster_link": link, "sarima_correction": sarima, "ridge_correction": ridge, "illustrations": illustrations,
           "elapsed_seconds": round(time.perf_counter() - t0, 1)}
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("gate", "elapsed_seconds")}, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
