"""What a reader recovers from two coordinates: joint plane, best plane of SHAP and multiple factor analysis (MFA).  Exploratory.

Each source is regressed on the two coordinates of its own points, so MFA is not penalised for its units; the figure itself has one set of
axes for both sources, so its fidelity is the one in summary.json.  PYTHONPATH=src python baselines.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study as st  # noqa: E402

from FG_TPL_Benchmark import evidence_biplot as eb  # noqa: E402


def mfa(phi, doc):
    """Partial points of each table: both are centred and divided by their first singular value, then share one PCA."""
    t = [(x - x.mean(0)) / np.linalg.svd(x - x.mean(0), compute_uv=False)[0] for x in (phi, doc)]
    v = np.linalg.svd(np.hstack(t), full_matrices=False)[2][:2].T
    return 2 * t[0] @ v[:6], 2 * t[1] @ v[6:]


def r2(z, x):
    x = x.reshape(len(x), -1) - x.reshape(len(x), -1).mean(0)
    z = np.column_stack([np.ones(len(z)), z])
    return float(1 - ((x - z @ np.linalg.lstsq(z, x, rcond=None)[0]) ** 2).sum() / (x ** 2).sum())


def one_scale(za, zb, a, b):
    """Forecast read from both kinds of points with a single axis, as a figure needs."""
    return r2(np.vstack([za, zb]), np.concatenate([a, b]))


if __name__ == "__main__":
    out = {}
    for name, reader in (("recent", "both"), ("historical", "claude-opus-5-6")):
        P, _, doc, _ = st.load(name, reader)
        phi, group = np.array([c["shap"] for c in P]), np.array([c["group"] for c in P])
        near = eb.neighbourhoods(phi, 3).labels_
        for label, m in [("all", near >= 0), *((f"neighbourhood {g}", near == g) for g in range(3)), *((g, group == g) for g in np.unique(group))]:
            if m.sum() < 6:
                continue
            a, b = phi[m], doc[m]
            pts = {"mfa": mfa(a, b), **{n: (eb.place(q, a), eb.place(q, b)) for n, q in (("best_shap_plane", eb.fit(a)), ("joint", eb.fit(a, b)))}}
            out[f"{name} / {label}"] = {"n": int(m.sum()), **{n: {"shap": r2(za, a), "reports": r2(zb, b), "forecast": r2(za, a.sum(1)), "forecast_from_reports": r2(zb, b.sum(1)), "both_forecasts_one_axis": one_scale(za, zb, a.sum(1), b.sum(1))} for n, (za, zb) in pts.items()}}
    Path(__file__).with_name("baselines.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, v["n"], *(f"\n   {n:16}" + "  ".join(f"{a} {b:.2f}" for a, b in q.items()) for n, q in v.items() if n != "n"))
