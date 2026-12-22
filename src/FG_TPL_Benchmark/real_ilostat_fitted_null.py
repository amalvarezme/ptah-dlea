"""Selectivity of margin drop on the real panel against nulls fitted to that panel.

Null: a linear model without episode classes.  For each economy the quarterly change of the rate follows an autoregression of
order four with quarter-of-year effects, fitted on its own contiguous changes.  Null panels resample the residuals by calendar
quarter, jointly for all economies, so shared shocks (2020 included) stay shared; a quarter without a residual for an economy takes
one of that economy's own residuals.  Missing quarters and break flags of the panel are kept.  Every null panel goes through the
whole pipeline: episodes, encoder training, choice of K, prototypes and margin-drop assay.

Statistic: selectivity over placebo of margin drop on the audit draws, mean over evaluation episodes (Equation eq:xai).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from FG_TPL import interventions, prototypes
from FG_TPL_Benchmark.e3_campaign import _fit_transformer_es, _set_single_thread
from FG_TPL_Benchmark.e3_concept import _encode_batch, _inner_select_k, _make_edit_scales
from FG_TPL_Benchmark.e3_shift_25_b9_b10 import _holm, assay_episode_with_b9_b10, fit_surrogate
from FG_TPL_Benchmark.real_ilostat_poc import EXPECTED_SHA256, Q_REPLAY_END, Q_REPLAY_START
from FG_TPL_Benchmark.real_ilostat_prepand_b9_b10 import Q_TR_END_PP
from FG_TPL_Benchmark.real_ilostat_subpops_e3 import _extract_col_w8

LAGS = 4
B = 199
REPS = ("identity", "transformer")


def fit_null(df: pd.DataFrame, col: str) -> dict[str, dict[str, Any]]:
    """Per economy: AR(4) with quarter-of-year effects on quarterly changes, and centered residuals by calendar quarter."""
    out = {}
    for c, g in df.groupby("country", sort=True):
        s = g.set_index("quarter")[col].astype(float)
        s = s.reindex(range(int(s.index.min()), int(s.index.max()) + 1))
        d = s.diff()
        lag = np.column_stack([d.shift(k).to_numpy() for k in range(1, LAGS + 1)])
        season = np.eye(4)[np.asarray(s.index) % 4]
        x, y = np.hstack([season, lag]), d.to_numpy()
        ok = np.isfinite(y) & np.isfinite(lag).all(1)
        beta = np.linalg.lstsq(x[ok], y[ok], rcond=None)[0]
        res = y[ok] - x[ok] @ beta
        out[str(c)] = {"index": s.index.to_numpy(), "season": beta[:4], "phi": stable(beta[4:]),
                       "residuals": dict(zip(s.index.to_numpy()[ok].tolist(), (res - res.mean()).tolist())),
                       "level": float(np.nanmean(s)), "n": int(ok.sum())}
    return out


def stable(phi: np.ndarray, limit: float = 0.98) -> np.ndarray:
    """Shrink the coefficients until the largest root is inside `limit`."""
    comp = np.vstack([phi, np.eye(len(phi))[:-1]])
    r = float(np.abs(np.linalg.eigvals(comp)).max())
    return phi if r < limit else phi * (limit / r) ** np.arange(1, len(phi) + 1)


def simulate(df: pd.DataFrame, col: str, fit: dict[str, dict[str, Any]], rng: np.random.Generator, burn: int = 40) -> pd.DataFrame:
    """One null panel with the calendar, gaps and break flags of `df`."""
    lo, hi = min(int(f["index"][0]) for f in fit.values()), max(int(f["index"][-1]) for f in fit.values())
    pool = np.arange(lo, hi + 1)
    draw = {q: int(rng.choice(pool)) for q in range(lo - burn, hi + 1)}  # one source quarter for all economies
    parts = []
    for c, g in df.groupby("country", sort=True):
        f = fit[str(c)]
        own = np.array(list(f["residuals"].values()))
        hist = [0.0] * LAGS
        d = {}
        for q in range(lo - burn, hi + 1):
            e = f["residuals"].get(draw[q])
            e = float(rng.choice(own)) if e is None else e
            v = float(f["season"][q % 4] + np.dot(f["phi"], hist) + e)
            hist = [v, *hist[:-1]]
            d[q] = v
        qs = g["quarter"].to_numpy()
        level = np.cumsum([d[q] for q in range(lo, hi + 1)])
        sim = level[qs - lo]
        h = g.copy()
        h[col] = np.where(np.isfinite(g[col].to_numpy(float)), sim - sim.mean() + f["level"], np.nan)
        parts.append(h)
    return pd.concat(parts, ignore_index=True)


def selectivity(df: pd.DataFrame, col: str, rep: str, seed: int = 1701) -> dict[str, float]:
    """Selectivity of margin drop on evaluation episodes, as in `real_ilostat_subpops_e3` without the gate and its refits."""
    tr = [e for e in _extract_col_w8(df, col, stride=2) if e["end"] <= Q_TR_END_PP]
    ev = [e for e in _extract_col_w8(df, col, stride=1) if Q_REPLAY_START <= e["end"] <= Q_REPLAY_END]
    tr_s, ev_s = (np.stack([e["shape"] for e in s]) for s in (tr, ev))
    tr_c = np.array([e["country"] for e in tr])
    donors = [interventions.HistoricalWindow(values=tuple(float(v) for v in e["raw"]), start_quarter=e["start"], available_at=e["end"],
                                             break_free=True) for e in tr]
    scales, budget = _make_edit_scales(tr, caliper=0.50), interventions.EditBudget(valid=64, attempts=512)
    enc = None if rep == "identity" else _fit_transformer_es(tr_s, seed=seed, max_epochs=80, patience=8)[0]
    tr_f, ev_f = _encode_batch(enc, tr_s, kind=rep), _encode_batch(enc, ev_s, kind=rep)
    k, _ = _inner_select_k(tr, tr_f, tr_s, tr_c, n_refits=3, seed=seed + 3000)
    med = prototypes.fit_observed(tr_f, tr_c, k, seed=seed, starts=10)
    sc, clf = fit_surrogate(tr_s, prototypes.assign(tr_f, med)[0], seed=seed)
    labs, mars = prototypes.assign(ev_f, med)
    rows = [assay_episode_with_b9_b10(ep, encoder_model=enc, kind=rep, med_vectors=med.vectors, incumbent=int(labs[i]),
                                      orig_margin=float(mars[i]), surr_scaler=sc, surr_clf=clf, donors=donors, scales=scales,
                                      budget=budget, edit_seed=3721 + seed) for i, ep in enumerate(ev)]
    a, p, f = (np.array([np.nan if r[n] is None else float(r[n]) for r in rows]) for n in ("aud_mdrop", "aud_plc_mdrop", "fid_mdrop"))
    ok = np.isfinite(a) & np.isfinite(p)
    return {"delta_xai": float((a[ok] - p[ok]).mean()), "share_positive": float((f[np.isfinite(f)] > 0).mean()),
            "k": int(k), "n_train": len(tr), "n_eval": len(ev), "n_auditable": int(ok.sum())}


def _null_task(t: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread()
    df = pd.read_csv(t["panel"])
    try:
        sim = simulate(df, t["col"], fit_null(df, t["col"]), np.random.default_rng(np.random.SeedSequence((9907, t["b"]))))
        return {"b": t["b"], "rep": t["rep"], **selectivity(sim, t["col"], t["rep"])}
    except (ValueError, RuntimeError) as exc:
        return {"b": t["b"], "rep": t["rep"], "error": str(exc)[:200]}


def p_upper(obs: float, null: np.ndarray) -> float:
    return float((1 + np.sum(np.asarray(null) >= obs)) / (len(null) + 1))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, default=Path("../../.papersmith/cache/oe1-r05/ilostat/panel.csv"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--col", default="une15")
    ap.add_argument("--n-null", type=int, default=B)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    panel = a.panel.resolve()
    if hashlib.sha256(panel.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError("SHA mismatch")
    t0 = time.perf_counter()
    df = pd.read_csv(panel)
    obs = {r: selectivity(df, a.col, r) for r in REPS}
    tasks = [{"panel": str(panel), "col": a.col, "rep": r, "b": b} for b in range(a.n_null) for r in REPS]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(_null_task, tasks))
    res: dict[str, Any] = {}
    for r in REPS:
        ok = [x for x in rows if x["rep"] == r and "error" not in x]
        d, s = np.array([x["delta_xai"] for x in ok]), np.array([x["share_positive"] for x in ok])
        res[r] = {"observed": obs[r], "n_null": len(ok), "n_failed": a.n_null - len(ok), "null_mean": float(d.mean()),
                  "null_q05_q50_q95": [float(q) for q in np.quantile(d, [0.05, 0.5, 0.95])], "p_upper": p_upper(obs[r]["delta_xai"], d),
                  "share_positive_null_mean": float(s.mean()), "p_upper_share_positive": p_upper(obs[r]["share_positive"], s)}
    for r, h in zip(REPS, _holm([res[r]["p_upper"] for r in REPS])):
        res[r]["p_holm"] = float(h)
        res[r]["exceeds_null"] = bool(h < 0.05)
    out = {"context": __doc__.split("\n\n")[0], "col": a.col, "elapsed_seconds": round(time.perf_counter() - t0, 1), "results": res, "null_rows": rows}
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "summary.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
