"""Unit tests for Phase 5.7 independent comparator implementations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from FG_TPL import comparators
from FG_TPL_Benchmark import phase57_comparators


def test_e2_comparators_map_to_observed_medoids():
    rng = np.random.default_rng(1701)
    tr = np.vstack([
        rng.normal(loc=0.0, scale=0.2, size=(15, 8)),
        rng.normal(loc=2.0, scale=0.2, size=(15, 8)),
        rng.normal(loc=-2.0, scale=0.2, size=(15, 8)),
    ])
    ev = tr[:9] + rng.normal(scale=0.05, size=(9, 8))
    ks = comparators.fit_kshape_comparator(tr, ev, k=3, seed=1701, max_iter=5)
    assert len(ks.medoid_indices) == 3 and np.isfinite(ks.distortion_eval)

    um = comparators.fit_umap_kmeans_comparator(tr, ev, k=3, seed=1701, n_neighbors=5)
    assert len(um.medoid_indices) == 3 and np.isfinite(um.distortion_eval)

    bp = comparators.fit_local_biplot_comparator(tr, ev, n_components=2)
    assert bp["eval_scores_shape"] == [9, 2]


def test_neural_comparator_architecture_contracts():
    x2 = torch.randn(6, 10)
    mlp = comparators.ShallowMLP(10, hidden=16, out_dim=4)
    nhits = comparators.CompactNHiTS(10, out_dim=4, hidden=16, pools=(4, 2, 1))
    tft = comparators.CompactTFT(10, d_model=16, out_dim=4, n_heads=2)
    assert mlp(x2).shape == (6, 4)
    assert nhits(x2).shape == (6, 4) and nhits.pools == (4, 2, 1)
    assert tft(x2).shape == (6, 4) and tft.n_heads == 2

    x3 = torch.randn(6, 3, 8)
    itf = comparators.CompactITransformer(n_vars=3, window=8, out_dim=4, d_model=16, n_heads=2, n_layers=2)
    assert itf(x3).shape == (6, 4)
    with pytest.raises(ValueError, match="Expected"):
        itf(torch.randn(6, 4, 8))


def test_phase57_smoke_end_to_end(tmp_path: Path):
    out = phase57_comparators.run_phase57(output_dir=tmp_path, seed=1701, epochs=3, execute=True)
    assert (tmp_path / "summary.json").exists()
    assert set(out["e2_comparators"]) == {"k-Shape", "UMAP+KMeans", "Local-Biplot(PCA)"}
    assert len(out["e5_comparators"]) == 10
    for name, row in out["e5_comparators"].items():
        assert row["status"] == "ok" and row["finite"], name
