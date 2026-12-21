"""Tests for the resumable local CPU E3 R=200 campaign runner."""

import pytest

from FG_TPL_Benchmark.e3_campaign import run_campaign


def test_campaign_default_is_plan_only(tmp_path):
    plan = run_campaign(output_dir=tmp_path / "out", execute=False)
    assert plan["mode"] == "plan"
    assert plan["total_units"] == 40
    assert plan["axis"] == "(family, seed)"
    assert not (tmp_path / "out").exists()


def test_campaign_refuses_shift_family(tmp_path):
    with pytest.raises(ValueError, match="shift"):
        run_campaign(output_dir=tmp_path / "out", families=("shift",), execute=False)


def test_campaign_smoke_and_resume(tmp_path):
    out_dir = tmp_path / "smoke"
    res1 = run_campaign(
        output_dir=out_dir,
        families=("discrete", "N0"),
        seeds=(1701,),
        representations=("identity", "transformer"),
        n_refits=2,
        max_epochs=4,
        patience=2,
        valid_draws=6,
        max_attempts=48,
        workers=1,
        execute=True,
    )
    assert res1["n_shards"] == 2
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "shards" / "discrete_s1701.json").exists()
    # Second call resumes existing shards without recomputing
    res2 = run_campaign(output_dir=out_dir, families=("discrete", "N0"), seeds=(1701,), execute=False)
    assert res2["existing_shards"] == 2
