"""Tests for bounded synthetic E3 full-refit B_i vs B_i^cond pilot."""

import pytest

from FG_TPL_Benchmark.e3_full_refit import run_full_refit_pilot


def test_default_is_plan_only():
    plan = run_full_refit_pilot(execute=False)
    assert plan["mode"] == "plan"
    assert "results" not in plan


def test_refuses_shift_family():
    with pytest.raises(ValueError, match="shift"):
        run_full_refit_pilot(families=("shift",), execute=False)


def test_full_refit_smoke():
    out = run_full_refit_pilot(
        families=("discrete", "N0"),
        n_refits=2,
        max_epochs=4,
        valid_draws=6,
        max_attempts=48,
        execute=True,
    )
    assert out["mode"] == "execute"
    for fam in ("discrete", "N0"):
        r = out["results"][fam]
        assert "conditional_B_cond" in r["modes"]
        assert "full_refit_B_full" in r["modes"]
        assert r["stability_stats"]["cond_vs_full"]["n"] > 0
        assert "B7_and_B5" in r["modes"]["full_refit_B_full"]["native_coverage"]
