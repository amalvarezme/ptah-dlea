"""Unit tests for the paired flip vs continuous margin-drop faithfulness benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from FG_TPL import prototypes
from FG_TPL_Benchmark import e3_margin_drop


def test_incumbent_margin_matches_assign_and_turns_negative_on_flip():
    medoids = np.array([[0.0, 0.0], [2.0, 0.0]])
    feats = np.array([[0.2, 0.0], [1.0, 0.0], [1.8, 0.0]])
    labels, rel_m = prototypes.assign(feats, medoids)
    inc0 = e3_margin_drop.incumbent_margin(feats, medoids, 0)
    assert labels[0] == 0
    assert np.isclose(inc0[0], rel_m[0], atol=1e-12)
    assert np.isclose(inc0[1], 0.0, atol=1e-12)
    assert inc0[2] < 0.0
    assert inc0[0] > inc0[1] > inc0[2]


def test_refuses_sealed_shift_family(tmp_path: Path):
    with pytest.raises(ValueError, match="sealed"):
        e3_margin_drop.run_benchmark(output_dir=tmp_path, families=("shift",), execute=False)


def test_tiny_paired_smoke_run(tmp_path: Path):
    out = e3_margin_drop.run_benchmark(
        output_dir=tmp_path,
        families=("discrete", "N0"),
        seeds=(1701,),
        representations=("identity",),
        n_refits=3,
        valid_draws=4,
        max_attempts=32,
        caliper=0.75,
        workers=1,
        execute=True,
    )
    assert out["n_shards"] == 2
    assert (tmp_path / "summary.json").exists()
    disc = out["summary"]["discrete"]["identity"]
    assert "matched_curve" in disc
    assert "B7_margin" in disc["native_coverage"]
    assert "B7_flip" in disc["native_coverage"]
    assert "spearman_mdrop_vs_margin" in disc["diagnostics"]
