"""Unit tests for the B7_margin_null Pareto ablation benchmark."""

from __future__ import annotations

from pathlib import Path

import pytest

from FG_TPL_Benchmark import e3_margin_null_pareto


def test_refuses_sealed_shift_family(tmp_path: Path):
    with pytest.raises(ValueError, match="sealed"):
        e3_margin_null_pareto.run_pareto(output_dir=tmp_path, families=("shift",), execute=False)


def test_tiny_pareto_smoke(tmp_path: Path):
    out = e3_margin_null_pareto.run_pareto(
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
    id_sum = out["summary"]["identity"]
    assert "B7_margin_dev+B5_M" in id_sum
    assert "null_N0_a0.05+B5_M" in id_sum
    assert "null_placebo_disc_a0.05+B5_M" in id_sum
