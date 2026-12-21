"""Tests for the bounded synthetic E3 concept pilot v2."""

from pathlib import Path

import pytest

from FG_TPL_Benchmark.e3_concept import run_pilot


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_default_is_plan_only():
    plan = run_pilot(repo_root=REPO_ROOT, execute=False)
    assert plan["mode"] == "plan"
    assert "results" not in plan
    assert plan["k_policy"] == "train_only_select_k_2_to_6"
    assert "transformer_frozen" in plan["representations"]
    assert "conv_frozen_norm" in plan["representations"]
    assert "B_i^cond" in plan["stability_type"]


def test_refuses_sealed_shift_family():
    with pytest.raises(ValueError, match="shift"):
        run_pilot(repo_root=REPO_ROOT, families=("shift",), execute=False)


def test_bounded_synthetic_e3_v3_smoke():
    out = run_pilot(
        repo_root=REPO_ROOT,
        families=("discrete", "N1"),
        representations=("identity", "conv_frozen_norm", "transformer_frozen_norm"),
        k=None,
        valid_draws=8,
        max_attempts=64,
        n_resamples=4,
        execute=True,
    )
    assert out["mode"] == "execute"
    assert out["verdict_scope"] == "concept_pilot_only_no_confirmatory_verdict"
    disc = out["results"]["discrete"]["representations"]
    for rep in ("identity", "conv_frozen_norm", "transformer_frozen_norm"):
        assert disc[rep]["stability_type"] == "conditional_frozen_encoder"
        assert 2 <= disc[rep]["selected_k"] <= 6
        assert len(disc[rep]["k_selection_table"]) == 5
        assert disc[rep]["h1b_pre_gate_audit"]["n_auditable"] > 0
        assert "B7_and_B5" in disc[rep]["native_coverage"]
        assert 0.0 <= disc[rep]["h1c_full_coverage_mismatch_rate"] <= 1.0
    n1 = out["results"]["N1"]["representations"]
    assert "h1c_native_mismatch_risk" not in n1["identity"]
