"""Prepare the E2 synthetic R0–R5 design. No fit, test-panel read or file writes."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np
import torch
from torch import nn

from FG_TPL.encoders import (
    MaskedConvAE, MaskedTransformer, VISIBLE_EPS, _draw_masks,
    hidden_reconstruction_loss, visible_normalize,
)
from .synthetic_timing import FAMILIES, _windows


@dataclass(frozen=True)
class Variant:
    adaptive: bool = False
    huber: bool = False
    decay: float = 0.
    dropout: float = 0.

    def scale_floor(self, training_floor):
        if not self.adaptive:
            return VISIBLE_EPS
        if not np.isfinite(training_floor) or training_floor < VISIBLE_EPS:
            raise ValueError("Expected a finite floor calibrated on training windows")
        return training_floor


VARIANTS = {
    "R0": Variant(),
    "R1": Variant(adaptive=True),
    "R2": Variant(huber=True),
    "R3": Variant(adaptive=True, huber=True),
    "R4": Variant(adaptive=True, huber=True, decay=.01),
    "R5": Variant(adaptive=True, huber=True, decay=.01, dropout=.1),
    "R5b": Variant(adaptive=True, huber=True, decay=.01, dropout=.2),
}
SEEDS = range(1701, 1711)
OFFSET = 2**31
TRAIN = range(OFFSET + 100, OFFSET + 120)
VALIDATION = range(OFFSET + 120, OFFSET + 125)
RESERVED = range(OFFSET + 125, OFFSET + 145)


def masks(x):
    """Enumerate every contiguous legal hole, including either endpoint."""
    if x.ndim != 2 or x.shape[1] not in (4, 8) or len(x) == 0:
        raise ValueError("Expected nonempty W4 or W8 histories")
    width = x.shape[1]
    for start in range(width - width // 4 + 1):
        visible = torch.ones_like(x, dtype=torch.bool)
        visible[:, start:start + width // 4] = False
        yield visible


def floor_from_training(train):
    """Pool all training views for one width; never inspect validation here."""
    if not torch.isfinite(train).all():
        raise ValueError("Only complete screened training windows are eligible")
    scales = torch.cat([visible_normalize(train, v, eps=torch.finfo(train.dtype).tiny)[2]
                        for v in masks(train)])
    return max(VISIBLE_EPS, torch.quantile(scales, .05, interpolation="linear").item())


def paired_batches(train, seed):
    """One iterator per arm. Match the v02 permutation and mask RNG calls."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(80):
        order = torch.randperm(len(train), generator=rng)
        yield [(train[ix], _draw_masks(len(ix), train.shape[1], rng))
               for ix in order.split(32)]


def validation_mask(validation, seed):
    rng = torch.Generator(device="cpu").manual_seed(seed + 1)
    return _draw_masks(len(validation), validation.shape[1], rng)


class _VisibleFloor:
    """Local input policy: leave the registered encoder implementation intact."""
    def _inputs(self, x, visible):
        if visible is None:
            visible = torch.ones_like(x, dtype=torch.bool)
        z, _, _ = visible_normalize(x, visible, eps=self.floor)
        return torch.stack((z, visible.to(z.dtype)), dim=-1)


class _Conv(_VisibleFloor, MaskedConvAE):
    pass


class _Transformer(_VisibleFloor, MaskedTransformer):
    pass


def components(kind, width, seed, arm, training_floor):
    """Construct a fresh, unfitted model and its optimizer, without stepping it."""
    if seed not in SEEDS:
        raise ValueError("Use a paired seed from 1701 through 1710")
    spec = VARIANTS[arm]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = {"conv": _Conv, "transformer": _Transformer}[kind](width)
    model.floor = spec.scale_floor(training_floor)
    if spec.dropout:
        field = "synthesis" if kind == "conv" else "decoder"
        setattr(model, field, nn.Sequential(nn.Dropout(spec.dropout), getattr(model, field)))
    optimizer = torch.optim.AdamW if spec.decay else torch.optim.Adam
    return model, optimizer(model.parameters(), lr=.001, weight_decay=spec.decay)


def objective(arm, prediction, x, visible, training_floor):
    """Arm-native training loss, never the cross-arm comparison."""
    spec = VARIANTS[arm]
    floor = spec.scale_floor(training_floor)
    if not spec.huber:
        return hidden_reconstruction_loss(prediction, x, visible, eps=floor)
    if prediction.shape != x.shape or not (~visible).any(dim=1).all():
        raise ValueError("Each matching prediction needs hidden targets")
    _, mean, scale = visible_normalize(x, visible, eps=floor)
    target = ((x - mean) / scale)[~visible]
    return nn.functional.huber_loss(prediction[~visible], target, delta=1.)


def common_scores(arm, prediction, x, visible, training_floor):
    """Return per-window errors. Zero normalized output is the visible-mean control."""
    if prediction.shape != x.shape or not (~visible).any(dim=1).all():
        raise ValueError("Each matching prediction needs hidden targets")
    _, mean, base = visible_normalize(x, visible)
    scale = base.clamp_min(VARIANTS[arm].scale_floor(training_floor))
    error = (prediction * scale - (x - mean)).masked_fill(visible, 0.)
    if not torch.isfinite(error).all():
        raise ValueError("Nonfinite hidden residual")
    count = (~visible).sum(dim=1)
    return {"mse": (error / base).square().sum(dim=1) / count,
            "raw_mse": error.square().sum(dim=1) / count,
            "raw_mae": error.abs().sum(dim=1) / count}


def development(width, split):
    """Preserve panel boundaries (including empty panels) for paired aggregation."""
    replicas = {"train": TRAIN, "validation": VALIDATION}[split]
    spans, rows = [], []
    for family in FAMILIES:
        for replica in replicas:
            start = len(rows)
            rows.extend(_windows(family, width, replica))
            spans.append((family, replica, start, len(rows)))
    if not rows:
        raise ValueError("Unsupported development split")
    return torch.tensor(np.stack(rows), dtype=torch.float32), spans


def _identity(x, spans):
    return {"windows": len(x), "panels": len(spans),
            "empty_panels": [f"{k}:{r}" for k, r, start, end in spans if start == end],
            "sha256": hashlib.sha256(x.numpy().tobytes()).hexdigest(),
            "spans_sha256": hashlib.sha256(json.dumps(spans).encode()).hexdigest()}


def prepare():
    """Resolve the shared inputs once per scale without instantiating any fit."""
    inputs, primary, sensitivity = {}, [], []
    for width in (8, 4):
        train, train_spans = development(width, "train")
        floor = floor_from_training(train)
        valid, valid_spans = development(width, "validation")
        inputs[f"W{width}"] = {"train": _identity(train, train_spans),
                               "validation": _identity(valid, valid_spans), "floor": floor}
        for kind in ("conv", "transformer"):
            for seed in SEEDS:
                for name in VARIANTS:
                    group = sensitivity if name == "R5b" else primary
                    group.append(f"{kind}-w{width}-s{seed}-{name}")
    return {
        "schema": 1, "status": "design_only", "base_protocol": "v02",
        "training_authorized": False, "evaluation_opened": False,
        "generator_seed": 2711, "families": list(FAMILIES),
        "replicas": {"train": list(TRAIN), "validation": list(VALIDATION),
                     "reserved_evaluation": list(RESERVED)},
        "inputs": inputs, "variants": {k: asdict(v) for k, v in VARIANTS.items()},
        "paired_seeds": list(SEEDS), "max_epochs": 80, "patience": 8, "batch_size": 32,
        "learning_rate": .001, "huber_delta": 1., "train_floor_quantile": .05,
        "selection": "fixed mask, minimum common MSE among trained epochs",
        "evaluation": "all legal masks per window, paired by panel, never pooled as replicates",
        "primary": primary, "sensitivity": sensitivity,
    }


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, allow_abbrev=False).parse_args()
    print(json.dumps(prepare(), indent=2, allow_nan=False))
