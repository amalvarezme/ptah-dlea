"""E2 encoders on seasonally corrected CPU windows, without implicit training."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn

__provenance__ = {
    "revision": "research-concept-faithfulness-gated-temporal-prototype-learning-r05.md",
    "sections": ["1", "7.1"],
    "equations": ["2", "3", "4"],
    "invariants": [
        "masked_forward_no_hidden_leakage", "visible_normalization_floor",
        "hidden_only_reconstruction_loss", "seeded_untrained_encoders",
        "fitting_requires_opt_in",
    ],
}

VISIBLE_EPS = 1e-6


def _check_window(window):
    if window not in (4, 8):
        raise ValueError("E2 requires a four- or eight-quarter window")


def _validate_inputs(x, visible, window=None):
    if not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.device.type != "cpu":
        raise ValueError("x must be a floating-point CPU tensor")
    if x.ndim != 2 or x.shape[1] not in (4, 8) or (window is not None and x.shape[1] != window):
        raise ValueError("x must have shape [N, W] for the specified window")
    if visible is None:
        visible = torch.ones_like(x, dtype=torch.bool)
    if (not isinstance(visible, torch.Tensor) or visible.dtype != torch.bool
            or visible.shape != x.shape or visible.device != x.device):
        raise ValueError("visible must be a matching Boolean CPU tensor")
    if not bool(visible.any(dim=1).all()) or not bool(torch.isfinite(x[visible]).all()):
        raise ValueError("each row needs at least one visible value, and visible values must be finite")
    return visible


def visible_normalize(x, visible, *, eps=VISIBLE_EPS):
    """Return masked normalized values, visible mean and floored visible L2 scale."""
    visible = _validate_inputs(x, visible)
    if not isfinite(eps) or eps <= 0:
        raise ValueError("the visible scale floor must be finite and positive")
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    observed = torch.where(visible, x, 0)
    mean = observed.sum(dim=1, keepdim=True) / visible.sum(dim=1, keepdim=True)
    centered = torch.where(visible, observed - mean, 0)
    scale = torch.linalg.vector_norm(centered, dim=1, keepdim=True).clamp_min(eps)
    return centered / scale, mean, scale


def hidden_reconstruction_loss(prediction, x, visible, *, eps=VISIBLE_EPS):
    """Score only hidden targets, in coordinates scaled by the observed values."""
    visible = _validate_inputs(x, visible)
    if prediction.shape != x.shape or prediction.device != x.device or not prediction.is_floating_point():
        raise ValueError("prediction must be floating point and match x on the CPU")
    hidden = ~visible
    if x.shape[0] == 0 or not bool(hidden.any(dim=1).all()):
        raise ValueError("each reconstruction row needs a hidden target")
    if not bool(torch.isfinite(x[hidden]).all()):
        raise ValueError("hidden targets must be finite when scoring reconstruction")
    _, mean, scale = visible_normalize(x, visible, eps=eps)
    row, col = torch.where(hidden)
    target = (x[row, col] - mean[row, 0]) / scale[row, 0]
    return (prediction[row, col] - target).square().mean()


class _Encoder(nn.Module):
    def __init__(self, window):
        super().__init__()
        _check_window(window)
        self.window = window

    def _inputs(self, x, visible):
        visible = _validate_inputs(x, visible, self.window)
        z, _, _ = visible_normalize(x, visible)
        return torch.stack((z, visible.to(z.dtype)), dim=-1)


class IdentityEncoder(_Encoder):
    """Return the normalized shape, zero at any hidden positions."""

    def encode(self, x, visible=None):
        """Encode a batch of windows as their normalized shapes."""
        return self._inputs(x, visible)[..., 0]


class EchoStateEncoder(_Encoder):
    """Fixed 32-state seeded reservoir with a last-state readout."""

    def __init__(self, window, *, seed=1701):
        super().__init__(window)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        recurrent = torch.randn(32, 32, generator=rng, dtype=torch.float64)
        radius = torch.linalg.eigvals(recurrent).abs().max()
        self.register_buffer("recurrent", (recurrent * (0.8 / radius)).float())
        self.register_buffer("input_weights", torch.randn(32, 2, generator=rng) / (2 ** 0.5))

    def encode(self, x, visible=None):
        """Read the final state after passing the chronological tokens once."""
        inputs = self._inputs(x, visible).to(self.recurrent.dtype)
        state = inputs.new_zeros((len(inputs), 32))
        for time in range(self.window):
            state = torch.tanh(inputs[:, time] @ self.input_weights.T + state @ self.recurrent.T)
        return state


class MaskedConvAE(_Encoder):
    """Width-three masked convolutional autoencoder with a four-value bottleneck."""

    def __init__(self, window):
        super().__init__(window)
        self.analysis = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(16, 16, kernel_size=3, padding=1), nn.GELU(),
            nn.Flatten(start_dim=1), nn.Linear(16 * window, 4),
        )
        self.synthesis = nn.Sequential(
            nn.Linear(4, 16 * window), nn.GELU(), nn.Unflatten(1, (16, window)),
            nn.ConvTranspose1d(16, 16, kernel_size=3, padding=1), nn.GELU(),
            nn.ConvTranspose1d(16, 1, kernel_size=3, padding=1),
        )

    def encode(self, x, visible=None):
        """Encode observed values and their mask without reading hidden values."""
        features = self._inputs(x, visible).to(self.analysis[0].weight.dtype)
        return self.analysis(features.transpose(1, 2))

    def forward(self, x, visible):
        """Reconstruct all normalized positions from the masked embedding."""
        return self.synthesis(self.encode(x, visible)).squeeze(1)


class MaskedTransformer(_Encoder):
    """Optional compact positional Transformer with the same masked interface."""

    def __init__(self, window):
        super().__init__(window)
        width = 16
        self.embedding = nn.Linear(2, width)
        self.positions = nn.Parameter(torch.zeros(1, window, width))
        nn.init.normal_(self.positions, std=0.02)
        self.attention = nn.TransformerEncoderLayer(
            d_model=width, nhead=2, dim_feedforward=32, dropout=0.0,
            activation="gelu", batch_first=True,
        )
        self.bottleneck = nn.Linear(window * width, 4)
        self.decoder = nn.Sequential(nn.Linear(4, width), nn.GELU(), nn.Linear(width, window))

    def encode(self, x, visible=None):
        """Embed time-position tokens built only from the mask and visible values."""
        features = self._inputs(x, visible).to(self.embedding.weight.dtype)
        tokens = self.embedding(features) + self.positions
        return self.bottleneck(self.attention(tokens).flatten(start_dim=1))

    def forward(self, x, visible):
        """Reconstruct all normalized positions from the masked embedding."""
        return self.decoder(self.encode(x, visible))


def build_encoder(kind, window, seed=1701):
    """Build an unfitted CPU encoder without changing the caller's RNG state."""
    if kind == "identity":
        return IdentityEncoder(window)
    if kind == "esn":
        return EchoStateEncoder(window, seed=seed)
    classes = {"conv": MaskedConvAE, "transformer": MaskedTransformer}
    if kind not in classes:
        raise ValueError(f"unknown encoder: {kind!r}")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return classes[kind](window).cpu()


@dataclass(frozen=True)
class FitHistory:
    """Per-epoch mean reconstruction losses and selected validation epoch."""

    training_loss: tuple[float, ...]
    validation_loss: tuple[float, ...]
    best_epoch: int


def _draw_masks(n, window, rng):
    hidden_width = 1 if window == 4 else 2
    first = torch.randint(window - hidden_width + 1, (n, 1), generator=rng)
    positions = torch.arange(window)
    return (positions < first) | (positions >= first + hidden_width)


def fit_masked(model, train, validation, *, authorize=False, seed=1701, max_epochs=80,
               wrap_batches=None):
    """Fit with Adam only on explicit opt-in; restore the best validation checkpoint.

    The caller supplies two disjoint, training-side partitions. Validation masks
    are drawn once from a stream independent of the training masks and order.
    An optional timing wrapper must yield each training batch unchanged.
    """
    if authorize is not True:
        raise PermissionError("masked fitting is disabled unless authorize=True")
    if not isinstance(model, (MaskedConvAE, MaskedTransformer)):
        raise TypeError("only the masked autoencoder or masked Transformer can be fitted here")
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise ValueError("the masked fit requires a CPU model")
    if not isinstance(max_epochs, int) or not 1 <= max_epochs <= 80:
        raise ValueError("max_epochs must be from 1 through 80")
    _validate_inputs(train, None, model.window)
    _validate_inputs(validation, None, model.window)
    if not len(train) or not len(validation):
        raise ValueError("training and inner validation must both have windows")
    if train.untyped_storage().data_ptr() == validation.untyped_storage().data_ptr():
        raise ValueError("training and inner validation must be supplied as separate partitions")
    train = train.detach()
    validation = validation.detach()
    train_rng = torch.Generator(device="cpu").manual_seed(seed)
    validation_rng = torch.Generator(device="cpu").manual_seed(seed + 1)
    validation_mask = _draw_masks(len(validation), model.window, validation_rng)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_score, best_epoch, best_state = float("inf"), 0, None
    training_history, validation_history = [], []
    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.0
        order = torch.randperm(len(train), generator=train_rng)
        batches = (train[indices] for indices in order.split(32))
        if wrap_batches is not None:
            batches = wrap_batches(batches)
        for x in batches:
            visible = _draw_masks(len(x), model.window, train_rng)
            optimizer.zero_grad(set_to_none=True)
            loss = hidden_reconstruction_loss(model(x, visible), x, visible)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite masked training loss")
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * len(x)
        training_history.append(total / len(train))
        model.eval()
        with torch.no_grad():
            score = hidden_reconstruction_loss(model(validation, validation_mask), validation, validation_mask).item()
        validation_history.append(score)
        if not isfinite(score):
            raise FloatingPointError("nonfinite masked validation loss")
        if score < best_score:
            best_score, best_epoch, best_state = score, epoch, deepcopy(model.state_dict())
        elif epoch - best_epoch >= 8:
            break
    model.load_state_dict(best_state)
    return FitHistory(tuple(training_history), tuple(validation_history), best_epoch)
