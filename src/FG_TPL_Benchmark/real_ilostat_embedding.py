"""UMAP layout with local biplots of the real-panel episodes, next to the per-episode margin-drop audit.

Descriptive view of the identity-representation audit of `real_ilostat_subpops_e3` for headline unemployment: same
splits, prototypes, edits and seeds. The layout is fitted on the training episodes only. Each prototype cluster gets the
PCA biplot of its training episodes, mapped to the layout by least squares (Perez-Rosero et al., Computation 2025).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import umap
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_mutual_info_score, silhouette_score

from FG_TPL import interventions, prototypes
from FG_TPL_Benchmark.e3_campaign import _full_refit_b, _set_single_thread
from FG_TPL_Benchmark.e3_concept import BLOCK_LENGTH, _inner_select_k, _make_edit_scales
from FG_TPL_Benchmark.e3_shift_25_b9_b10 import (
    _caliper_pairs, _draw_phase_edits, _eval_block_outcomes, assay_episode_with_b9_b10, fit_surrogate, interior_starts,
)
from FG_TPL_Benchmark.real_ilostat_poc import EXPECTED_SHA256, Q_REPLAY_END, Q_REPLAY_START
from FG_TPL_Benchmark.real_ilostat_prepand_b9_b10 import Q_CA_END_PP, Q_CA_START_PP, Q_TR_END_PP
from FG_TPL_Benchmark.real_ilostat_subpops_e3 import _extract_col_w8

UMAP_SEEDS = (0, 1, 2, 3, 4)
RELABELLINGS = 1999


def local_biplot(x: np.ndarray, z: np.ndarray) -> dict[str, np.ndarray]:
    """Two-component PCA of one cluster and the affine map from its scaled scores to its layout coordinates."""
    c = x - x.mean(0)
    u, s, vt = np.linalg.svd(c, full_matrices=False)
    t = u[:, :2] * s[:2]
    lo, span = t.min(0), np.ptp(t, axis=0)
    src = 2 * (t - lo) / span - 1
    coef = np.linalg.lstsq(np.hstack([src, np.ones((len(src), 1))]), z, rcond=None)[0]
    fitted = np.hstack([src, np.ones((len(src), 1))]) @ coef
    ev = s ** 2 / (s ** 2).sum()
    rel = np.abs(vt[:2].T * ev[:2]).sum(1)
    return {"centre": z.mean(0), "arrows": vt[:2].T @ coef[:2], "relevance": rel / rel.sum(), "explained": ev[:2],
            "layout_r2": 1 - ((z - fitted) ** 2).sum() / ((z - z.mean(0)) ** 2).sum()}


def discovery_drops(ep, med, incumbent, margin, donors, scales, budget, edit_seed) -> dict[int, float]:
    """Mean margin drop of every eligible block on the discovery draws, with the audit's own random stream."""
    starts = tuple(interior_starts(len(ep["raw"]), BLOCK_LENGTH))
    rng = interventions.phase_rng(edit_seed, f"identity:{ep['key']}", "discovery")
    rows = _draw_phase_edits(ep["raw"], ep["shape"], starts, donors, scales, budget, rng)
    out, cache = {}, {}
    for a in starts:
        for b in starts:
            if a == b:
                continue
            idx = _caliper_pairs(rows, min(a, b), max(a, b), budget=budget, caliper=scales.caliper)
            if len(idx) == budget.valid:
                _, md = _eval_block_outcomes(rows, a, idx, encoder_model=None, kind="identity", med_vectors=med,
                                             incumbent=incumbent, orig_margin=margin, cache=cache)
                out[int(a)] = float(md.mean())
                break
    return out


def relabel_test(labels: np.ndarray, countries: np.ndarray, attribute: dict[str, str], seed: int = 0) -> dict[str, float]:
    """AMI between clusters and an attribute of the economy, against relabellings that move economies whole."""
    names = np.array(sorted(attribute))
    pos = np.searchsorted(names, countries)
    vals = np.array([attribute[n] for n in names])
    obs = adjusted_mutual_info_score(labels, vals[pos])
    rng = np.random.default_rng(seed)
    null = np.array([adjusted_mutual_info_score(labels, rng.permutation(vals)[pos]) for _ in range(RELABELLINGS)])
    return {"ami": float(obs), "p": float((1 + (null >= obs - 1e-12).sum()) / (1 + RELABELLINGS))}


def quarter_label(q: int) -> str:
    return f"{q // 4}Q{q % 4 + 1}"


def train_metadata(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Economy, regional group and end quarter of each training episode, in layout order."""
    return [{"country": e["country"], "group": e["group"], "end": int(e["end"]), "quarter": quarter_label(int(e["end"]))}
            for e in episodes]


def group_summary(rows: list[dict[str, Any]], *, k: int, blocks: list[int]) -> dict[str, dict[str, Any]]:
    """Descriptive explanation profile of evaluation episodes by regional group."""
    out: dict[str, dict[str, Any]] = {}
    for g in sorted({r["group"] for r in rows}):
        sub = [r for r in rows if r["group"] == g]
        n = len(sub)
        flips = [r["flip"] for r in sub if r["flip"] is not None]
        drops = [r["margin_drop"] for r in sub if r["margin_drop"] is not None]
        dec = [r["decisive_start"] for r in sub if r["decisive_start"] is not None]
        years: dict[str, int] = {}
        for r in sub:
            years[str(r["end"] // 4)] = years.get(str(r["end"] // 4), 0) + 1
        out[g] = {
            "n": n, "n_economies": len({r["country"] for r in sub if "country" in r}) or None,
            "prototype_share": [float(np.mean([r["cluster"] == d for r in sub])) for d in range(k)],
            "year_counts": dict(sorted(years.items())),
            "median_margin": float(np.median([r["margin"] for r in sub])),
            "median_stability": float(np.median([r["stability"] for r in sub])),
            "median_margin_drop": float(np.median(drops)) if drops else None,
            "zero_flip_share": float(np.mean([f == 0 for f in flips])) if flips else None,
            "decisive_share": [float(np.mean([d == b for d in dec])) if dec else 0.0 for b in blocks],
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, default=Path("../../.papersmith/cache/oe1-r05/ilostat/panel.csv"))
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    _set_single_thread()
    t0, path, seed = time.perf_counter(), a.panel.resolve(), 1701
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError("SHA mismatch")
    df = pd.read_csv(path)
    dev = _extract_col_w8(df, "une15", stride=2)
    tr = [e for e in dev if e["end"] <= Q_TR_END_PP]
    ca = [e for e in dev if Q_CA_START_PP <= e["end"] <= Q_CA_END_PP]
    ev = [e for e in _extract_col_w8(df, "une15", stride=1) if Q_REPLAY_START <= e["end"] <= Q_REPLAY_END]
    ts, es = np.stack([e["shape"] for e in tr]), np.stack([e["shape"] for e in ev])
    tc, ec = np.array([e["country"] for e in tr]), np.array([e["country"] for e in ev])
    k, _ = _inner_select_k(tr, ts, ts, tc, n_refits=3, seed=seed + 3000)
    med = prototypes.fit_observed(ts, tc, k, seed=seed, starts=10)
    tl, _ = prototypes.assign(ts, med)
    el, em = prototypes.assign(es, med)
    stab, _, _ = _full_refit_b(ts, tc, None, med, es, kind="identity", n_refits=30, max_epochs=80, patience=8, seed=4712 + seed)
    donors = [interventions.HistoricalWindow(values=tuple(map(float, e["raw"])), start_quarter=e["start"],
                                             available_at=e["end"], break_free=True) for e in tr]
    scales, budget = _make_edit_scales(tr, caliper=0.50), interventions.EditBudget(valid=64, attempts=512)
    ssc, sclf = fit_surrogate(ts, tl, seed=seed)
    rows = []
    for i, e in enumerate(ev):
        r = assay_episode_with_b9_b10(e, encoder_model=None, kind="identity", med_vectors=med.vectors, incumbent=int(el[i]),
                                      orig_margin=float(em[i]), surr_scaler=ssc, surr_clf=sclf, donors=donors, scales=scales,
                                      budget=budget, edit_seed=3721 + seed)
        drops = discovery_drops(e, med.vectors, int(el[i]), float(em[i]), donors, scales, budget, 3721 + seed)
        rows.append({"country": e["country"], "group": e["group"], "end": e["end"], "cluster": int(el[i]),
                     "margin": float(em[i]), "stability": float(stab[i]), "flip": r["fid_flip"], "margin_drop": r["fid_mdrop"],
                     "placebo_drop": r["plc_mdrop"], "decisive_start": max(drops, key=drops.get) if drops else None,
                     "block_drops": drops, "shape": e["shape"].tolist(), "raw": e["raw"].tolist()})

    neigh = max(2, round(0.5 * np.sqrt(len(ts))))
    layouts, quality = [], []
    for s in UMAP_SEEDS:
        m = umap.UMAP(n_components=2, n_neighbors=neigh, min_dist=0.75, metric="euclidean", random_state=s, n_jobs=1).fit(ts)
        z, ze = np.asarray(m.embedding_, float), np.asarray(m.transform(es), float)
        layouts.append((z, ze))
        quality.append({"seed": s, "trustworthiness_train": float(trustworthiness(ts, z, n_neighbors=neigh)),
                        "trustworthiness_eval": float(trustworthiness(es, ze, n_neighbors=neigh)),
                        "silhouette_layout_eval": float(silhouette_score(ze, el))})
    z, ze = layouts[0]
    blocks = sorted({b for r in rows for b in r["block_drops"]})
    clusters = []
    for d in range(k):
        bp = local_biplot(ts[tl == d], z[tl == d])
        sub = [r for r in rows if r["cluster"] == d and r["block_drops"]]
        mean_drop = [float(np.mean([r["block_drops"][b] for r in sub if b in r["block_drops"]])) for b in blocks]
        block_rel = [float(bp["relevance"][b] + bp["relevance"][b + 1]) for b in blocks]
        clusters.append({"cluster": d, "n_train": int((tl == d).sum()), "n_eval": int((el == d).sum()),
                         "medoid": med.vectors[d].tolist(), "medoid_country": tr[int(med.indices[d])]["country"],
                         "medoid_end": tr[int(med.indices[d])]["end"], **{q: np.asarray(v).tolist() for q, v in bp.items()},
                         "mean_shape_eval": es[el == d].mean(0).tolist() if (el == d).any() else None,
                         "block_mean_drop": mean_drop, "block_relevance": block_rel,
                         "decisive_share": [float(np.mean([r["decisive_start"] == b for r in sub])) for b in blocks]})
    pd_, pr_ = np.concatenate([c["block_mean_drop"] for c in clusters]), np.concatenate([c["block_relevance"] for c in clusters])
    strata = {e["country"]: e["group"] for e in ev}
    flips = np.array([np.nan if r["flip"] is None else r["flip"] for r in rows])
    drop = np.array([np.nan if r["margin_drop"] is None else r["margin_drop"] for r in rows])
    zero = flips == 0
    summary: dict[str, Any] = {
        "context": "Descriptive layout and local biplots, headline 15+, identity representation",
        "n_train": len(tr), "n_calibration": len(ca), "n_eval": len(ev), "k": int(k), "umap_neighbors": int(neigh),
        "layout_quality": quality, "clusters": clusters, "blocks": blocks,
        "relevance_vs_drop_spearman": [float(spearmanr(c["block_mean_drop"], c["block_relevance"]).statistic) for c in clusters],
        "relevance_vs_drop_spearman_all": float(spearmanr(pd_, pr_).statistic),
        "cluster_vs_stratum": relabel_test(el, ec, strata),
        "cluster_vs_year_ami": float(adjusted_mutual_info_score(el, [e["end"] // 4 for e in ev])),
        "stratum_by_cluster": pd.crosstab([strata[c] for c in ec], el).to_dict(),
        "year_by_cluster": pd.crosstab([e["end"] // 4 for e in ev], el).to_dict(),
        "frac_zero_flip": float(np.mean(zero[np.isfinite(flips)])),
        "zero_flip_margin_drop_quantiles": np.nanquantile(drop[zero], [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
        "zero_flip_positive_share": float(np.mean(drop[zero] > 0)),
        "group_summary": group_summary(rows, k=int(k), blocks=blocks), "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=int) + "\n")
    (out / "embedding.json").write_text(json.dumps({
        "train_xy": z.tolist(), "train_cluster": tl.tolist(), "train_meta": train_metadata(tr), "eval_xy": ze.tolist(), "episodes": rows}, default=int) + "\n")
    print(json.dumps({q: v for q, v in summary.items() if q != "clusters"}, indent=1, default=int))
    for c in clusters:
        print({q: (np.round(v, 3).tolist() if isinstance(v, list) else v) for q, v in c.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
