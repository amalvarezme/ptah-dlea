"""Integration checks on fixed examples. No estimator is fitted here."""
import json
import subprocess
import sys

import numpy as np
import pytest

from FG_TPL.encoders import build_encoder
from FG_TPL.interventions import EditBudget, EditScales
from FG_TPL.policies import Thresholds
from FG_TPL_Benchmark import benchmark, verdict
from FG_TPL_Benchmark.wiring import FrozenAssignment, assess, fit_fold, fit_surrogate


def test_pilot_contract(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan = benchmark.run()
    assert plan["mode"] == "plan" and not plan["training"]
    assert plan["proposal"].endswith("r05.md")
    assert plan["experiments"] == (
        "experiments-reliable-unemployment-analogies-and-four-quarter-corrections-v02.md"
    )
    assert plan["sha256"]["experiments"] == (
        "b8aadd1b082bad4f517e9acd230f86e6d523e151c13481f20e64f16a698050f7"
    )
    assert plan["encoders"] == ["identity", "esn", "conv", "transformer"]
    assert sum(plan["caps_minutes"].values()) == 11
    assert plan["seeds"] == dict(fit=1701, simulation=2711, edits=3711, inference=4711)
    assert verdict.conclusion(plan) == "not_evaluated"
    cli = [sys.executable, "-B", "-m", "FG_TPL_Benchmark"]
    result = subprocess.run(cli, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == plan and not result.stderr
    refused = subprocess.run(cli + ["--train"], capture_output=True, text=True)
    assert refused.returncode == 2 and "--train" in refused.stderr
    assert not list(tmp_path.iterdir())


def test_no_implicit_execution(tmp_path):
    for call in (benchmark.fixture, fit_fold, fit_surrogate):
        with pytest.raises(PermissionError):
            call()
    record = {"mode": "fixture", "training": False}
    with pytest.raises(PermissionError):
        benchmark.save_fixture(tmp_path, record)
    with pytest.raises(FileExistsError):
        benchmark.save_fixture(tmp_path, record, execute=True)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("kind", ["identity", "esn", "conv", "transformer"])
def test_original_model_query(kind, width):
    x = np.arange(width, dtype=float)
    frozen = FrozenAssignment(build_encoder(kind, width).eval(), [x, -x])
    assert frozen(x) == 0 and frozen(-x) == 1
    assert frozen(np.ones(width)) is None
    result = assess(frozen, x, lambda start, length, rng: None,
                    key="fixed:1", stability=.8, thresholds=Thresholds(),
                    scales=EditScales(), budget=EditBudget(1, 2))
    assert result.label == 0
    assert set(result.decisions) == set(benchmark.run()["arms"])
    assert not result.decisions["B7"].accepted
    assert not result.decisions["B11"].accepted
    assert (result.signals.radius is not None) == (kind == "identity")
    if width == 4:
        assert result.paired.reason == "ORDER_SUPPORT_UNAVAILABLE"


def test_gate_not_audit(monkeypatch):
    from types import SimpleNamespace
    from FG_TPL_Benchmark import wiring

    def stub(*args, paired_order=False, **kwargs):
        selected = SimpleNamespace(ordered=.4 if paired_order else .2, excess=.15)
        gate = dict(selected=selected, placebo=None, surrogate=None)
        return SimpleNamespace(gate=gate, audit=dict(selected=None), general_flip=.3,
                               counterfactual=SimpleNamespace(distance=None))

    monkeypatch.setattr(wiring, "run_assay", stub)
    x = np.arange(8, dtype=float)
    frozen = FrozenAssignment(build_encoder("identity", 8).eval(), [x, -x])
    result = assess(frozen, x, None, key="fixed:2", stability=.8,
                    thresholds=Thresholds(), scales=EditScales())
    assert result.signals.faithfulness == .2
    assert result.signals.ordered == .4 and result.signals.order == .15
    assert result.decisions["B7"].accepted and result.decisions["B11"].accepted
    assert not result.decisions["B9"].accepted


def test_audit_projection_uses_raw_denominator(monkeypatch):
    from types import SimpleNamespace
    from FG_TPL_Benchmark.wiring import audit_summary

    def row(value, accepted):
        assay = SimpleNamespace(audit={"selected": value, "placebo": SimpleNamespace(ordered=.1)})
        return SimpleNamespace(native=assay, decisions={"B7": SimpleNamespace(accepted=accepted)})

    summary = audit_summary([row(SimpleNamespace(ordered=.4), False), row(None, True)])
    assert summary.raw == 2 and summary.support == 1
    assert summary.mean == pytest.approx(.4) and summary.vs_placebo == pytest.approx(.3)
    assert summary.coverage == 0
