"""One local synthetic epoch for Smith's timing probe, never a study run."""

import hashlib
import json
import os
import sys

import numpy as np
import torch

from FG_TPL.encoders import build_encoder, fit_masked
from FG_TPL.panel import Observation, Panel
from FG_TPL.simulation import simulate_panel
from FG_TPL.windows import regular_starts, screen_history


FAMILIES = ("N0", "N1", "N2", "discrete", "hybrid")
ARMS = {f"{kind}-w{w}": (kind, w) for kind in ("conv", "transformer") for w in (8, 4)}
_CPU = {"device": "cpu", "candidate": "local-cpu-1", "processes": 1}
_BATCH = {"batchSize": 32, "numWorkers": 0, "dtype": "float32",
          "pinMemory": False, "dataSource": "cached"}
_pending = None


def _windows(kind, width, replica):
    # Never read planted labels, the shift family or a real panel. Reserve
    # engineering replicas outside the inferential and smoke streams.
    sim = simulate_panel(kind, seed=2711, role="development", replicate=replica,
                         countries=8, quarters=48)
    quarters = tuple(map(int, sim.quarters))
    strata = {f"S{i}": group for i, group in enumerate(sim.strata)}
    rows, flags = {}, set()
    for i, country in enumerate(strata):
        for j, t in enumerate(quarters):
            rate = float(sim.values[i, j]) if sim.observed[i, j] else None
            rows[country, t] = Observation(country, strata[country], t, "synthetic", rate)
            if sim.breaks[i, j]:
                flags.add((country, t))
    folds = {country: i for i, country in enumerate(strata)}
    panel = Panel(rows, folds, strata, frozenset(flags), "", "synthetic")
    for country in panel.countries:
        for start in regular_starts(quarters[0], quarters[-1], width):
            read = screen_history(panel, country, start, width)
            if read.episode is not None:
                yield read.episode.values


def synthetic_split(width):
    """Hold out entire independently generated development panels."""
    def partition(replica):
        windows = [x for kind in FAMILIES for x in _windows(kind, width, replica)]
        if not windows:
            raise ValueError("No supported synthetic histories")
        return torch.tensor(np.stack(windows), dtype=torch.float32)

    return partition(2**31 + 1), partition(2**31 + 2)


def _arm(settings):
    arm = os.environ.get("FG_TPL_TIMING_ARM")
    if arm not in ARMS or any(settings.get(k) != v for k, v in _CPU.items()):
        raise PermissionError("Select one FG_TPL_TIMING_ARM on local-cpu-1 only")
    return arm


def setup(settings):
    """Smith times preprocessing and cold optimizer initialization separately."""
    global _pending
    _pending = None
    arm = _arm(settings)
    kind, width = ARMS[arm]
    train, valid = synthetic_split(width)
    model = build_encoder(kind, width, seed=1701)
    # Load Adam's lazy dependencies without stepping or initializing weights again.
    torch.optim.Adam(model.parameters(), lr=0.001)
    _pending = (arm, model, train, valid)


def epoch(settings, wrap):
    """Consume a fresh synthetic setup once. No input paths or checkpoint writes."""
    global _pending
    pending, _pending = _pending, None
    arm = _arm(settings)
    if (pending is None or pending[0] != arm or settings.get("threads") not in (1, 4)
            or any(settings.get(k) != v for k, v in _BATCH.items())):
        raise PermissionError("A fresh synthetic setup and the fixed CPU profile are required")
    _, model, train, valid = pending
    history = fit_masked(model, train, valid, authorize=True, seed=1701, max_epochs=1,
                         wrap_batches=wrap)
    print(json.dumps({
        "arm": arm, "epochs": len(history.training_loss), "threads": settings["threads"],
        "train_rows": len(train), "validation_rows": len(valid),
        "train_sha256": hashlib.sha256(train.numpy().tobytes()).hexdigest(),
        "validation_sha256": hashlib.sha256(valid.numpy().tobytes()).hexdigest(),
        "train_loss": history.training_loss[0], "validation_loss": history.validation_loss[0],
    }, allow_nan=False), file=sys.stderr)
