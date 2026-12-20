"""Forward-only fixtures: do not fit a model or step an optimizer."""

import pytest
import torch

from FG_TPL.encoders import (
    MaskedConvAE,
    build_encoder,
    fit_masked,
    hidden_reconstruction_loss,
    visible_normalize,
)


def test_masked_forward_no_hidden_leakage():
    x = torch.tensor([[2., 4., 6., 8., 7., 5., 3., 1.]])
    visible = torch.tensor([[True, True, False, False, True, True, True, True]])
    altered = x.clone()
    altered[0, 2:4] = torch.tensor([1e7, -1e7])
    for kind in ("conv", "transformer"):
        model = build_encoder(kind, 8).eval()
        with torch.no_grad():
            assert model(x, visible).shape == (1, 8)
            torch.testing.assert_close(model(x, visible), model(altered, visible), rtol=0, atol=0)
            torch.testing.assert_close(model.encode(x, visible), model.encode(altered, visible), rtol=0, atol=0)


def test_visible_normalization_floor():
    x = torch.tensor([[2., 2., 200., 2.]])
    visible = torch.tensor([[True, True, False, True]])
    z, mean, scale = visible_normalize(x, visible, eps=0.25)
    torch.testing.assert_close(z, torch.zeros_like(x))
    torch.testing.assert_close(mean, torch.tensor([[2.]]))
    torch.testing.assert_close(scale, torch.tensor([[0.25]]))
    with pytest.raises(ValueError, match="visible"):
        visible_normalize(x, torch.zeros_like(visible))


def test_hidden_only_reconstruction_loss():
    x = torch.tensor([[1., 2., 3., 7.]])
    visible = torch.tensor([[True, True, True, False]])
    y = torch.tensor([[100., -100., 700., 0.]])
    a = hidden_reconstruction_loss(y, x, visible)
    torch.testing.assert_close(a, torch.tensor(12.5))  # (7 - 2)^2 / 2
    with pytest.raises(ValueError, match="hidden"):
        hidden_reconstruction_loss(y, x, torch.ones_like(visible))


def test_seeded_untrained_encoders():
    x = torch.tensor([[4., 1., 2., 3.], [2., 3., 5., 6.]])
    for kind, width in (("identity", 4), ("esn", 32), ("conv", 4), ("transformer", 4)):
        first = build_encoder(kind, 4, seed=7).eval()
        second = build_encoder(kind, 4, seed=7).eval()
        with torch.no_grad():
            actual = first.encode(x)
            assert actual.shape == (2, width)
            assert actual.device.type == "cpu"
            torch.testing.assert_close(actual, second.encode(x), rtol=0, atol=0)
        if kind == "esn":
            radius = torch.linalg.eigvals(first.recurrent.to(torch.float64)).abs().max()
            torch.testing.assert_close(radius, torch.tensor(.8, dtype=radius.dtype), rtol=1e-6, atol=0)


def test_fitting_requires_opt_in():
    model = MaskedConvAE(4)
    with pytest.raises(PermissionError, match="authorize"):
        fit_masked(model, None, None)
