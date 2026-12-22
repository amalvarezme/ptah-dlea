"""One local biplot for the SHAP values of a forecast, the forecast itself and what dated reports state.

A case is a vector of contributions by input, in points of the forecast change.  SHAP gives one vector; the reports give a second one, the
forecaster evaluated on the directions that they state.  The plane is fitted on the SHAP vectors of a neighbourhood of similar forecasts, so
the axis of the forecast is the sum of the axes of the inputs, and both vectors of an economy are placed on it in the same units.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from FG_TPL_Benchmark import evidence_rag as er


def direction(change: float) -> str:
    """The word that a report would need to use to agree with the data."""
    return "not_stated" if np.isnan(change) else "stable" if abs(change) < er.TOL else "rise" if change > 0 else "fall"


def stated_effects(rows: list[dict[str, Any]], now: int) -> dict[str, dict[str, float]]:
    """Mean contribution of each input over the origins known at `now` whose input moved in each direction; no report enters."""
    known = [r for r in rows if r["end"] + er.LEAD <= now]
    phi = er.forecast(rows, known, now)[2]
    word = np.array([[direction(c) for c in r["change"]] for r in known])
    return {v: {d: float(phi[word[:, k] == d, k].mean()) if (word[:, k] == d).any() else 0.0 for d in ("rise", "fall", "stable")} for k, v in enumerate(er.VARIABLES)}


def report_vector(said: list[str], effects: dict[str, dict[str, float]]) -> np.ndarray:
    """Contributions of an economy known only through its reports; an input that they do not state stays at its mean, zero."""
    return np.array([effects[v].get(s, 0.0) for v, s in zip(er.VARIABLES, said)])


def fit(phi: np.ndarray, doc: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Plane of the contributions, turned so that the forecast grows to the right.

    Without `doc`, the best plane of the SHAP vectors.  With it, the joint plane: the horizontal is the forecast itself, so it is read without
    error for both vectors of a case, and the vertical keeps most of what the forecast leaves unexplained in SHAP and reports together.  The
    axes are calibrated: the least-squares reading of each input from the two coordinates, which still add up to the axis of the forecast."""
    centre = phi.mean(0)
    if doc is None:
        v = np.linalg.svd(phi - centre, full_matrices=False)[2][:2]
        a, b = v.sum(1) / np.linalg.norm(v.sum(1))
        v = np.array([[a, b], [-b, a]]) @ v
    else:
        x = np.vstack([phi, doc])
        c = x - x.mean(0)
        f = c.sum(1)
        v = np.vstack([np.full(phi.shape[1], phi.shape[1] ** -.5), np.linalg.svd(c - np.outer(f, f @ c / (f @ f)), full_matrices=False)[2][0]])
    v[1] *= np.sign(v[1][np.abs(v[1]).argmax()])
    if doc is None:
        return {"centre": centre, "plane": v, "origin": centre, "axes": v.T, "forecast_axis": v.sum(1)}
    fitted = np.linalg.lstsq(np.column_stack([np.ones(len(x)), (x - centre) @ v.T]), x, rcond=None)[0]
    return {"centre": centre, "plane": v, "origin": fitted[0], "axes": fitted[1:].T, "forecast_axis": fitted[1:].sum(1)}


def place(b: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    return (x - b["centre"]) @ b["plane"].T


def recover(b: dict[str, np.ndarray], z: np.ndarray) -> np.ndarray:
    """Contributions that a reader takes from the position on the plane."""
    return b["origin"] + z @ b["axes"].T


def read_forecast(b: dict[str, np.ndarray], z: np.ndarray) -> np.ndarray:
    """Forecast, without its base value, that a reader takes from the position on the plane."""
    return z @ b["forecast_axis"] + b["origin"].sum()


def fidelity(b: dict[str, np.ndarray], x: np.ndarray) -> dict[str, float]:
    """Share of the variance of the contributions, and of their sum, that is read from the plane."""
    z, c = place(b, x), x - x.mean(0)
    return {"contributions": float(1 - ((x - recover(b, z)) ** 2).sum() / (c ** 2).sum()),
            "forecast": float(1 - ((x.sum(1) - read_forecast(b, z)) ** 2).sum() / (c.sum(1) ** 2).sum())}


def contrast(phi: np.ndarray, doc: np.ndarray, i: int, j: int) -> dict[str, Any]:
    """Difference between two cases of one origin, by input, according to the data and according to the reports."""
    a, d = phi[i] - phi[j], doc[i] - doc[j]
    return {"shap": a.tolist(), "reports": d.tolist(), "forecast": float(a.sum()), "forecast_from_reports": float(d.sum())}


def neighbourhoods(phi: np.ndarray, k: int) -> Any:
    from sklearn.cluster import KMeans

    return KMeans(k, n_init=20, random_state=0).fit(phi)


def held_out(phi: np.ndarray, country: np.ndarray, k: int, doc: np.ndarray | None = None) -> float:
    """Share of the variance kept for economies that took no part in the neighbourhoods nor in the planes; small ones use the global plane."""
    lost = 0.0
    for c in np.unique(country):
        tr, te = phi[country != c], phi[country == c]
        km, text = neighbourhoods(tr, k), None if doc is None else doc[country != c]
        whole = fit(tr, text)
        near = km.predict(te)
        for g in set(near):
            m = tr[km.labels_ == g]
            b = fit(m, None if text is None else text[km.labels_ == g]) if len(m) > 5 else {**whole, "centre": m.mean(0), "origin": m.mean(0)}
            x = te[near == g]
            lost += ((x - recover(b, place(b, x))) ** 2).sum()
    return float(1 - lost / ((phi - phi.mean(0)) ** 2).sum())
