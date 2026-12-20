"""Test probe plumbing without running an optimizer or reading a dataset."""

import json
from types import SimpleNamespace

import pytest
import torch

from FG_TPL_Benchmark import synthetic_timing as probe


CPU = dict(device="cpu", candidate="local-cpu-1", processes=1)
SETTINGS = dict(CPU, threads=1, batchSize=32, numWorkers=0, dtype="float32",
                pinMemory=False, dataSource="cached")


def test_timing_requires_explicit_local_synthetic_scope(monkeypatch):
    monkeypatch.delenv("FG_TPL_TIMING_ARM", raising=False)
    with pytest.raises(PermissionError):
        probe.setup(CPU)
    monkeypatch.setenv("FG_TPL_TIMING_ARM", "conv-w8")
    with pytest.raises(PermissionError):
        probe.setup(dict(CPU, device="cuda"))
    probe.setup(CPU)
    with pytest.raises(PermissionError):
        probe.epoch(dict(SETTINGS, dataSource="real"), iter)
    with pytest.raises(PermissionError):
        probe.epoch(SETTINGS, iter)


def test_timing_wrapper_never_authorizes_an_ordinary_fit():
    with pytest.raises(PermissionError, match="authorize"):
        probe.fit_masked(None, None, None, wrap_batches=iter, max_epochs=1)


@pytest.mark.parametrize("width", [4, 8])
def test_timing_panels_are_independent_and_reproducible(monkeypatch, width):
    streams = []
    simulate = probe.simulate_panel

    def record(*args, **kwargs):
        panel = simulate(*args, **kwargs)
        streams.append(panel.stream_key)
        assert panel.role == "development" and panel.kind != "shift"
        return panel

    monkeypatch.setattr(probe, "simulate_panel", record)
    train, valid = probe.synthetic_split(width)
    assert len(set(streams)) == len(streams) == 10
    assert train.shape[1] == valid.shape[1] == width
    assert train.shape[0] > 32 and valid.shape[0] > 0
    assert train.data_ptr() != valid.data_ptr()
    for actual, repeated in zip((train, valid), probe.synthetic_split(width)):
        assert torch.isfinite(actual).all()
        assert torch.equal(actual, repeated)


@pytest.mark.parametrize("arm", ["conv-w8", "transformer-w4"])
def test_single_epoch_entry_is_one_shot(monkeypatch, capsys, arm):
    monkeypatch.setenv("FG_TPL_TIMING_ARM", arm)
    calls = []

    def fit(model, train, validation, **kwargs):
        calls.append(kwargs)
        assert model.window == train.shape[1] == validation.shape[1] == int(arm[-1])
        return SimpleNamespace(training_loss=(1.0,), validation_loss=(2.0,))

    monkeypatch.setattr(probe, "fit_masked", fit)
    probe.setup(CPU)
    probe.epoch(SETTINGS, iter)
    assert calls == [dict(authorize=True, seed=1701, max_epochs=1, wrap_batches=iter)]
    stamp = json.loads(capsys.readouterr().err)
    assert stamp["arm"] == arm and stamp["epochs"] == 1
    assert stamp["train_rows"] > 0 and stamp["validation_rows"] > 0
    with pytest.raises(PermissionError):
        probe.epoch(SETTINGS, iter)
    assert len(calls) == 1
