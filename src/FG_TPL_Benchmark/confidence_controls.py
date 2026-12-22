"""Does the confidence layer of margin + stability survive controls for economy, calendar quarter and recent volatility?

Same origins, forecasts and decisions as `forecast_gate_link --rule margin_stability`.  For each forecaster the path error of an origin
is regressed on the reporting flag with economy and origin-quarter effects; the interval resamples economies.  A second model adds the
recent volatility of the economy (log standard deviation of the seven quarterly changes in the forecast history).  A volatility rule
that reports the same number of origins, those with the lowest volatility, serves as a trivial baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from FG_TPL_Benchmark import forecast_gate_link as fgl
from FG_TPL_Benchmark import real_ilostat_forecast_detail as det
from FG_TPL_Benchmark.real_ilostat_poc import HORIZON, _extract_e5_origins

N_BOOT, SEED = 4999, 1701


def volatility(hist: np.ndarray) -> float:
    return float(np.log(max(np.std(np.diff(np.asarray(hist, float)), ddof=1), 1e-3)))


def flag_effect(err, flag, country, quarter, extra=None) -> float | None:
    """Coefficient of `flag` with economy and quarter effects (least squares); None when it is not identified."""
    c, q = pd.get_dummies(pd.Series(country)).to_numpy(float), pd.get_dummies(pd.Series(quarter)).to_numpy(float)[:, 1:]
    z = np.hstack([c, q] + ([] if extra is None else [np.asarray(extra, float)[:, None]]))
    f = np.asarray(flag, float)
    r = f - z @ np.linalg.lstsq(z, f, rcond=None)[0]
    return None if float(r @ r) < 1e-9 else float(r @ np.asarray(err, float) / (r @ r))


def clustered(err, flag, country, quarter, extra=None, *, n_boot=N_BOOT, seed=SEED) -> dict[str, Any]:
    est = flag_effect(err, flag, country, quarter, extra)
    if est is None:
        return {"estimate": None, "ci95": None, "p": None}
    u = np.unique(country)
    idx = {k: np.flatnonzero(country == k) for k in u}
    rng, draws = np.random.default_rng(seed), []
    for _ in range(n_boot):
        pick = rng.choice(u, len(u))
        ix = np.concatenate([idx[k] for k in pick])
        lab = np.concatenate([np.full(len(idx[k]), j) for j, k in enumerate(pick)])  # a repeated economy keeps its own effect
        b = flag_effect(err[ix], flag[ix], lab, quarter[ix], None if extra is None else extra[ix])
        if b is not None:
            draws.append(b)
    d = np.array(draws)
    p = 2 * min((1 + (d <= 0).sum()) / (len(d) + 1), (1 + (d >= 0).sum()) / (len(d) + 1))
    return {"estimate": est, "ci95": [float(v) for v in np.quantile(d, [0.025, 0.975])], "p": float(min(p, 1.0)), "n_boot": len(d)}


def lowest(vol: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(len(vol), bool)
    out[np.argsort(vol, kind="stable")[:n]] = True
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, default=Path("../../.papersmith/cache/oe1-r05/ilostat/panel.csv"))
    ap.add_argument("--forecasts", type=Path, default=Path("FG-TPL/Benchmarks/real-ilostat-forecast-detail/forecasts.csv"))
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    df = pd.read_csv(a.panel)
    gate, _, _, _ = fgl.capture_gate(df)
    acc = fgl.decisions(gate, "margin_stability")
    _, rep = _extract_e5_origins(df)
    rows = pd.DataFrame([{"country": o["country"], "quarter": o["origin_q"], "volatility": volatility(o["hist"]),
                          "key": f"{o['country']}:{o['origin_q']}"} for o in rep])
    fc = pd.read_csv(a.forecasts).sort_values(["country", "origin_q", "lead"])
    err = pd.DataFrame({k: np.abs(fc[k] - fc["actual_change"]).to_numpy().reshape(-1, HORIZON).mean(1) for k in fgl.FORECASTERS})
    first = fc[fc["lead"] == 1]
    rows = rows.sort_values(["country", "quarter"]).reset_index(drop=True)
    assert (first["country"].to_numpy() == rows["country"]).all() and (first["origin_q"].to_numpy() == rows["quarter"]).all()
    keep = rows["key"].isin(acc).to_numpy()
    rows, err = rows[keep].reset_index(drop=True), err[keep].reset_index(drop=True)
    flag = rows["key"].map(acc).to_numpy(bool)
    c, q, v = rows["country"].to_numpy(), rows["quarter"].to_numpy(), rows["volatility"].to_numpy()
    out: dict[str, Any] = {"n_origins": len(rows), "n_reported": int(flag.sum()),
                           "reported_by_quarter": {str(k): [int(flag[q == k].sum()), int((q == k).sum())] for k in np.unique(q)},
                           "overlap_with_low_volatility": int((flag & lowest(v, int(flag.sum()))).sum()), "forecasters": {}}
    for k in fgl.FORECASTERS:
        e = err[k].to_numpy()
        ok = np.isfinite(e)
        low = lowest(v[ok], int(flag[ok].sum()))
        kept = {"margin_stability": fgl._economy_mean(e[ok][flag[ok]], c[ok][flag[ok]]), "low_volatility": fgl._economy_mean(e[ok][low], c[ok][low])}
        out["forecasters"][k] = {
            "flag_economy_quarter": clustered(e[ok], flag[ok], c[ok], q[ok]),
            "flag_economy_quarter_volatility": clustered(e[ok], flag[ok], c[ok], q[ok], v[ok]),
            "low_volatility_economy_quarter": clustered(e[ok], low, c[ok], q[ok]),
            "low_volatility_accepted_minus_refused": {n: x for n, x in fgl.accepted_minus_refused(e[ok], low, c[ok]).items() if n != "per_economy"},
            "path_mae_reported": kept}
    for name in ("flag_economy_quarter", "flag_economy_quarter_volatility", "low_volatility_economy_quarter"):
        for k, h in det.holm({k: r[name]["p"] for k, r in out["forecasters"].items() if r[name]["p"] is not None}).items():
            out["forecasters"][k][name]["p_holm"] = float(h)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "summary.json").write_text(json.dumps({"context": __doc__.split("\n\n")[0], **out}, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
