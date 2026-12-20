"""v05 synthetic D0–D5 development cells. The CLI only prints a no-fit plan."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
from math import isfinite

import torch
from torch.nn import functional as F

from FG_TPL.encoders import VISIBLE_EPS, hidden_reconstruction_loss, visible_normalize
from . import regularization as reg
from .replay_v04 import PRODUCT, ROOT, context, sha, threshold


PROTOCOL = "experiments-reliable-unemployment-analogies-and-four-quarter-corrections-v05.md"
PROTOCOL_SHA = "1eeed49c8899d0f07192159faed3c91842decbcb637de00a236dad505be7af29"
DESIGN_SHA = "4b75ff3f7b758fe541363cf8b67c63b041bb2e90245c5ecebea611d1a4b3bdec"
ARMS = {
    "D0": (0, 0), "D1": (1, 0), "D2": (0, 1),
    "D3": (1, 1), "D4": (1, 1), "D5": (1, 1),
}
ENCODERS = ("conv", "transformer")
ETA = .01


@dataclass(frozen=True)
class Windows:
    x: torch.Tensor  # seasonally adjusted
    season: torch.Tensor  # prior-only seasonal profile at each position
    keys: tuple = ()  # (family, replica, economy, start); never encoder inputs


@dataclass(frozen=True)
class Batch:
    ids: torch.Tensor
    data: Windows
    visible: torch.Tensor
    reflected: torch.Tensor


@dataclass(frozen=True)
class Loss:
    reconstruction: torch.Tensor
    magnitude: torch.Tensor
    direction: torch.Tensor
    total: torch.Tensor


def _scale(q):
    if not isfinite(q) or q <= 0:
        raise ValueError("Unsupported training change scale")
    return q


def development(width):
    """Use the verified v03 allocation, v04 raw reconstruction and v05 objective."""
    if width not in (4, 8):
        raise ValueError("Expected W4 or W8")
    spec = PRODUCT / "Design/regularization.json"
    if sha(ROOT.parents[1] / "experiments" / PROTOCOL) != PROTOCOL_SHA or sha(spec) != DESIGN_SHA:
        raise ValueError("v05 protocol or development design drift")
    design = json.loads(spec.read_text())
    if (list(reg.TRAIN) != design["replicas"]["train"]
            or list(reg.VALIDATION) != design["replicas"]["validation"]
            or not set(reg.TRAIN).isdisjoint(reg.VALIDATION)
            or not set(reg.RESERVED).isdisjoint(set(reg.TRAIN) | set(reg.VALIDATION))):
        raise ValueError("Synthetic split mismatch")
    pins = design["inputs"][f"W{width}"]
    x, raw, season, keys = context(width, "train", pins)
    q = _scale(threshold(raw, keys))
    v, _, offsets, val_keys = context(width, "validation", pins)
    return (Windows(x, torch.from_numpy(season), tuple(keys)),
            Windows(v, torch.from_numpy(offsets), tuple(val_keys)), q)


def position_weights(visible):
    """D5 only: per-mask coefficients, not normalized by realized mask weight."""
    width = visible.shape[1]
    starts = width - width // 4 + 1
    counts = torch.ones(width, dtype=torch.float64)
    if width == 8:
        counts[1:-1] = 2
    return (~visible) * (starts / (width * counts))


def loss(arm, prediction, data, visible, q):
    """v05 component means. The predicted rate at every visible endpoint is copied."""
    lm, ld = ARMS[arm]
    q = _scale(q)
    x = data.x
    _, mu, scale = visible_normalize(x, visible)
    if not len(x) or prediction.shape != x.shape or data.season.shape != x.shape:
        raise ValueError("Expected a nonempty aligned batch")
    hidden = ~visible
    width = x.shape[1]
    if not (hidden.sum(1) == width // 4).all() or (
            width == 8 and not (hidden[:, :-1] & hidden[:, 1:]).any(1).all()):
        raise ValueError("Expected one legal contiguous hidden block in each window")
    forecast = prediction.masked_fill(visible, 0.)
    if arm == "D5":
        residual = (forecast - (x - mu) / scale).masked_fill(visible, 0.)
        rec = (position_weights(visible) * residual.square()).sum(1).mean()
    else:
        rec = hidden_reconstruction_loss(forecast, x, visible)

    raw = x + data.season
    restored = torch.where(visible, raw, data.season + mu + scale * forecast)
    edges = hidden[:, 1:] | hidden[:, :-1]
    actual = torch.diff(raw, dim=1) / q
    estimate = torch.diff(restored, dim=1) / q

    def average(values):
        return ((values * edges).sum(1) / edges.sum(1)).mean()

    def size(change):
        return (change.square() + ETA**2).sqrt() - ETA

    mag = average(F.huber_loss(size(estimate), size(actual), reduction="none", delta=1.))
    margin = actual.abs().clamp_max(1.)
    direction = average(.5 * (margin - actual.sign() * estimate).relu().square())
    total = rec + lm * mag + ld * direction
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite dynamic objective")
    return Loss(rec, mag, direction, total)


def epochs(arm, data, seed):
    """Paired R0 order/masks, independent D4 reflections or D5 start cycles."""
    if arm not in ARMS or seed not in reg.SEEDS:
        raise ValueError("Unknown dynamic arm or seed")
    n, width = data.x.shape
    starts = width - width // 4 + 1
    # Pass stable row IDs through the original order/mask generator rather than
    # trying to recover indices by equality of potentially repeated histories.
    indices = torch.arange(n)[:, None].expand(n, width)
    for epoch, batches in enumerate(reg.paired_batches(indices, seed)):
        reflected = torch.zeros(n, dtype=torch.bool)
        if arm == "D4":
            rng = torch.Generator().manual_seed(10_000_000 + seed * 100 + epoch)
            reflected = torch.rand(n, generator=rng) < .5
        if arm == "D5" and epoch % starts == 0:
            rng = torch.Generator().manual_seed(20_000_000 + seed * 100 + epoch // starts)
            cycles = torch.rand((n, starts), generator=rng, dtype=torch.float64).argsort(1)
        result = []
        for rows, visible in batches:
            ids = rows[:, 0]
            x, season = data.x[ids], data.season[ids]
            flip = reflected[ids]
            if arm == "D4":
                x = torch.where(flip[:, None], 20. - x, x)
                season = torch.where(flip[:, None], -season, season)
            if arm == "D5":
                start = cycles[ids, epoch % starts, None]
                offset = torch.arange(width) - start
                visible = (offset < 0) | (offset >= width // 4)
            result.append(Batch(ids, Windows(x, season), visible, flip))
        yield result


def transition_metrics(raw, restored, hidden):
    """Collapse mask views to one statistic per adjacent change, including flats."""
    affected = hidden[:, :, 1:] | hidden[:, :, :-1]
    count = affected.sum(1)
    if (count == 0).any() or not torch.isfinite(restored).all():
        raise ValueError("Incomplete or nonfinite reconstruction views")
    change = torch.diff(raw, dim=1)
    estimate = torch.diff(restored, dim=2)
    sign = change.sign()[:, None, :]

    def average(v):
        return v.masked_fill(~affected, 0.).sum(1) / count

    agreement = average((estimate.sign() == sign).to(raw.dtype))
    damping = average(change.abs()[:, None, :] - sign * estimate)
    return {
        "change_pp": change, "predicted_pp": estimate, "affected": affected,
        "mae_pp": average((estimate - change[:, None, :]).abs()),
        "agreement": agreement.masked_fill(change == 0, torch.nan),
        "attenuation_pp": damping.masked_fill(change == 0, torch.nan),
    }


@torch.no_grad()
def validation_views(model, data, training_floor):
    """Diagnostic arrays only. Pass None for the visible-mean control."""
    from .replay_v04 import panel_mean

    if len(data.keys) != len(data.x):
        raise ValueError("Panel aggregation requires a key for every window")
    x, season = data.x, data.season
    raw = x + season
    masks = list(reg.masks(x))
    hidden = torch.stack([~v for v in masks], dim=1)
    if model is not None:
        model.eval()

    def reconstruct(values, offsets):
        restored, levels = [], []
        for visible in masks:
            _, mean, base = visible_normalize(values, visible)
            pred = torch.zeros_like(values) if model is None else model(values, visible)
            full = torch.where(visible, values, mean + base * pred) + offsets
            restored.append(full)
            scores = reg.common_scores("R0", pred, values, visible, VISIBLE_EPS)
            robust = scores["mse"] * (base / base.clamp_min(training_floor)).flatten().square()
            levels.append(torch.stack((scores["mse"], robust, scores["raw_mse"], scores["raw_mae"]), 1))
        return torch.stack(restored, 1), torch.stack(levels, 1)

    restored, levels = reconstruct(x, season)
    actual = transition_metrics(raw, restored, hidden)
    mirror, _ = reconstruct(20. - x, -season)
    reflected = transition_metrics(20. - raw, mirror, hidden)
    delta = (actual["mae_pp"] - reflected["mae_pp"]) * actual["change_pp"].sign()
    actual["sign_gap_pp"] = delta.masked_fill(actual["change_pp"] == 0, torch.nan)
    actual["panel_balanced_mae_pp"] = float(panel_mean(data.keys, actual["mae_pp"].mean(1).numpy()))
    return dict(transitions=actual, level_views=levels, restored=restored, hidden=hidden)


def gradient_norms(terms, model):
    """Unweighted component norms; diagnostics never accumulate into .grad."""
    params = tuple(model.parameters())
    values = {}
    for name in ("reconstruction", "magnitude", "direction", "total"):
        grads = torch.autograd.grad(getattr(terms, name), params, retain_graph=True)
        norm = torch.stack([g.norm() for g in grads]).norm().item()
        if not isfinite(norm):
            raise FloatingPointError("Nonfinite component gradient")
        values[name] = norm
    return values


@torch.no_grad()
def _validation(model, data, visible):
    predicted = model.eval()(data.x, visible)
    scores = reg.common_scores("R0", predicted, data.x, visible, VISIBLE_EPS)
    if not all(torch.isfinite(x).all() for x in scores.values()):
        raise FloatingPointError("Nonfinite validation score")
    return {name: values.mean().item() for name, values in scores.items()}


def fit_cell(arm, kind, width, seed, *, authorize=False, max_epochs=80):
    """One separately authorized synthetic fit. No file, real-data or test inputs."""
    if authorize is not True:
        raise PermissionError("Dynamic training requires separate explicit authorization")
    if arm not in ARMS or kind not in ENCODERS or seed not in reg.SEEDS:
        raise ValueError("Unknown dynamic cell")
    if type(max_epochs) is not int or not 1 <= max_epochs <= 80:
        raise ValueError("Epoch cap outside 1..80")
    train, valid, q = development(width)
    model, optimizer = reg.components(kind, width, seed, "R0", VISIBLE_EPS)
    vm = reg.validation_mask(valid.x, seed)
    initial = _validation(model, valid, vm)
    history = []
    best = float("inf")
    for epoch, batches in enumerate(epochs(arm, train, seed), 1):
        model.train()
        totals = dict.fromkeys(("reconstruction", "magnitude", "direction", "total"), 0.)
        norms = dict.fromkeys(totals, 0.)
        counts = torch.zeros(width, dtype=torch.long)
        flips = 0
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch.data.x, batch.visible)
            terms = loss(arm, pred, batch.data, batch.visible, q)
            gradients = gradient_norms(terms, model)
            terms.total.backward()
            optimizer.step()
            for name in totals:
                totals[name] += getattr(terms, name).item() * len(batch.ids)
                norms[name] += gradients[name] * len(batch.ids)
            counts += (~batch.visible).sum(0)
            flips += int(batch.reflected.sum())
        scores = _validation(model, valid, vm)
        history.append(dict(epoch=epoch, validation=scores, hidden_counts=counts.tolist(),
                            reflected=flips, loss={k: v / len(train.x) for k, v in totals.items()},
                            grad_norm={k: v / len(train.x) for k, v in norms.items()}))
        if scores["mse"] < best:
            best, chosen, state = scores["mse"], epoch, deepcopy(model.state_dict())
        if epoch == max_epochs or epoch - chosen >= 8:
            break
    model.load_state_dict(state)
    return model.eval(), dict(arm=arm, kind=kind, width=width, seed=seed, change_scale_pp=q,
                              initial=initial, best_epoch=chosen, history=history,
                              incomplete_cycle=epoch % (width - width // 4 + 1) if arm == "D5" else None)


def plan():
    widths = {}
    for width in (4, 8):
        train, valid, q = development(width)
        widths[f"W{width}"] = dict(train=len(train.x), validation=len(valid.x),
                                  change_scale_pp=q, mask_starts=width-width//4+1)
    return dict(protocol=PROTOCOL, protocol_sha256=PROTOCOL_SHA, design_sha256=DESIGN_SHA,
                training_authorized=False, evaluation_opened=False, widths=widths,
                weights=ARMS, smoothing=ETA, patience=8, epoch_cap=80, batch_size=32,
                cells=[f"{k}-w{w}-s{s}-{a}" for k in ENCODERS for w in (4, 8)
                       for s in reg.SEEDS for a in ARMS])


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, allow_abbrev=False).parse_args()
    print(json.dumps(plan(), allow_nan=False, indent=2))
