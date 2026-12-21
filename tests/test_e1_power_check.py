"""Unit tests for the E1 size & power verification harness."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from FG_TPL_Benchmark import e1_power_check


def test_clopper_pearson_and_mc_pvalue():
    # For k=10, n=200 (rate=0.05), upper one-sided 95% bound must be < 0.10
    ub = e1_power_check.cp_upper_one_sided(10, 200)
    assert 0.05 < ub < 0.10
    # For k=180, n=200 (power=0.90), lower one-sided 95% bound must be >= 0.80
    lb = e1_power_check.cp_lower_one_sided(180, 200)
    assert 0.80 <= lb < 0.90
    assert e1_power_check.cp_upper_one_sided(200, 200) == 1.0
    assert e1_power_check.cp_lower_one_sided(0, 200) == 0.0
    pv = e1_power_check.mc_pvalue_upper(10.0, np.array([1.0, 2.0, 3.0, 4.0]))
    assert np.isclose(pv, 1.0 / 5.0, atol=1e-12)


def test_tiny_e1_smoke(tmp_path: Path):
    out = e1_power_check.run_e1_check(
        output_dir=tmp_path,
        representations=("identity",),
        n_lib=5,
        n_test=5,
        n_ari_refits=2,
        workers=1,
        execute=True,
    )
    assert (tmp_path / "summary.json").exists()
    assert "G_K" in out["calibration"]["identity"]
    assert "discrete" in out["calibration"]["identity"]["G_K"]
