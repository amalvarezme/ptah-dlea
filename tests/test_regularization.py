"""Preflight tests use development streams only and never optimize a model."""
import json
import subprocess
import sys

import pytest
import torch

from FG_TPL.encoders import VISIBLE_EPS, build_encoder, hidden_reconstruction_loss
from FG_TPL_Benchmark import regularization as reg


def test_preparation_is_paired_and_keeps_evaluation_sealed(monkeypatch):
    original = reg._windows
    seen = set()

    def checked(kind, width, replica):
        assert kind != "shift" and 100 <= replica - 2**31 <= 124
        seen.add((kind, width, replica))
        return original(kind, width, replica)

    monkeypatch.setattr(reg, "_windows", checked)
    plan = reg.prepare()
    assert len(seen) == 5 * 2 * 25
    assert plan["training_authorized"] is False
    assert plan["evaluation_opened"] is False
    assert len(set(plan["primary"])) == len(plan["primary"]) == 240
    assert len(set(plan["sensitivity"])) == 40
    assert set(plan["primary"]).isdisjoint(plan["sensitivity"])
    for width in (4, 8):
        data = plan["inputs"][f"W{width}"]
        assert data["floor"] > VISIBLE_EPS
        assert data["train"]["sha256"] != data["validation"]["sha256"]
        for kind in ("conv", "transformer"):
            for seed in range(1701, 1711):
                assert all(f"{kind}-w{width}-s{seed}-R{i}" in plan["primary"] for i in range(6))


def test_command_has_no_fit_or_file_output(tmp_path):
    cmd = [sys.executable, "-B", "-m", "FG_TPL_Benchmark.regularization"]
    ok = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert not ok.stderr and json.loads(ok.stdout)["training_authorized"] is False
    denied = subprocess.run(cmd + ["--train"], cwd=tmp_path, capture_output=True, text=True)
    assert denied.returncode == 2 and "--train" in denied.stderr and not denied.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("width,count", [(4, 4), (8, 7)])
def test_train_floor_uses_every_legal_mask(width, count):
    x = torch.arange(2 * width, dtype=torch.float32).reshape(2, width)
    masks = list(reg.masks(x))
    assert len(masks) == count
    norms = []
    for index, mask in enumerate(masks):
        assert (~mask[0]).nonzero().flatten().tolist() == list(range(index, index + width // 4))
        for row, visible in zip(x, mask):
            z = row[visible]
            norms.append((z - z.mean()).norm())
    assert reg.floor_from_training(x) == pytest.approx(torch.quantile(torch.stack(norms), .05).item())
    assert reg.floor_from_training(x * 0) == VISIBLE_EPS


@pytest.mark.parametrize("kind", ["conv", "transformer"])
def test_models_share_initial_weights_and_change_only_declared_factors(kind):
    x = torch.tensor([[1., 1.01, 1.02, 2.]])
    visible = list(reg.masks(x))[-1]
    original = build_encoder(kind, 4, seed=1701).eval()
    for name, spec in reg.VARIANTS.items():
        model, opt = reg.components(kind, 4, 1701, name, .2)
        assert all(torch.equal(a, b) for a, b in zip(original.parameters(), model.parameters(), strict=True))
        assert isinstance(opt, torch.optim.AdamW) == (name in {"R4", "R5", "R5b"})
        assert opt.defaults["weight_decay"] == spec.decay
        expected = .2 if name in {"R1", "R3", "R4", "R5", "R5b"} else VISIBLE_EPS
        assert model.floor == expected
        assert torch.allclose(model._inputs(x, visible)[0, :3, 0],
                              torch.tensor([-.05, 0., .05]) if spec.adaptive else
                              original._inputs(x, visible)[0, :3, 0])
        assert [m.p for m in model.modules() if isinstance(m, torch.nn.Dropout) and m.p] == (
            [spec.dropout] if spec.dropout else [])
        model.eval()
        changed = x.clone()
        changed[~visible] = 9000
        assert torch.equal(model(x, visible), model(changed, visible))
        if name in {"R0", "R2"}:
            assert torch.equal(model(x, visible), original(x, visible))


def test_huber_changes_training_but_never_the_comparison_units():
    x = torch.tensor([[0., 0., 0., 3.]])
    visible = list(reg.masks(x))[-1]
    zero = torch.zeros_like(x)
    assert reg.objective("R0", zero, x, visible, .5) == hidden_reconstruction_loss(zero, x, visible)
    assert reg.objective("R1", zero, x, visible, .5) == 36
    assert reg.objective("R3", zero, x, visible, .5) == 5.5
    for key in ("R3", "R4", "R5", "R5b"):
        assert reg.common_scores(key, zero, x, visible, .5)["mse"].item() == pytest.approx(9e12)
    a = reg.common_scores("R0", zero + 1 / VISIBLE_EPS, x, visible, .5)
    b = reg.common_scores("R3", zero + 2, x, visible, .5)
    assert a == b
    assert b["raw_mse"].item() == 4 and b["raw_mae"].item() == 2


def test_mask_pairing_is_independent_of_dropout_and_batch_order():
    train = torch.arange(37 * 4, dtype=torch.float32).reshape(37, 4)
    a = reg.paired_batches(train, 1701)
    b = reg.paired_batches(train, 1701)
    for _ in range(2):
        epochs = list(next(a))
        torch.rand(99)
        repeat = list(next(b))
        assert [len(x) for x, _ in epochs] == [32, 5]
        for (x, v), (y, u) in zip(epochs, repeat, strict=True):
            assert torch.equal(x, y) and torch.equal(v, u)
            assert (~v).sum(1).eq(1).all()
    assert torch.equal(reg.validation_mask(train, 1701), reg.validation_mask(train, 1701))
