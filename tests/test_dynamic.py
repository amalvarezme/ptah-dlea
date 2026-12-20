"""Analytic fixtures only: no optimization, checkpoint writes or test-panel reads."""
import json
import subprocess
import sys

import pytest
import torch

from FG_TPL.encoders import hidden_reconstruction_loss, visible_normalize
from FG_TPL_Benchmark import dynamic as d
from FG_TPL_Benchmark import regularization as reg


def example(width=4, n=1):
    x = torch.arange(width, dtype=torch.float64).repeat(n, 1)
    season = torch.tensor([.25, -.25, -.25, .25]).repeat(n, width // 4)
    return d.Windows(x, season)


def test_components_retain_raw_changes_and_separate_size_from_sign():
    data = example()
    mask = torch.tensor([[True, True, True, False]])
    z, mean, scale = visible_normalize(data.x, mask)
    # Raw rates are .25, .75, 1.75, 3.25: predict .25 at the last position.
    z[0, -1] = -mean.item() / scale.item()
    terms = d.loss("D3", z, data, mask, 1.5)
    assert terms.magnitude.item() == pytest.approx(0, abs=1e-12)
    assert terms.direction.item() == pytest.approx(2)
    assert terms.total == terms.reconstruction + terms.magnitude + terms.direction
    z[0, -1] = 2 / scale.item()
    assert d.loss("D3", z, data, mask, 1.5).total.item() == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("width", [4, 8])
def test_all_starts_and_gradients(width):
    data = example(width)
    for visible in reg.masks(data.x):
        pred = torch.linspace(-.4, .9, width, dtype=torch.float64)[None].requires_grad_()
        rec = hidden_reconstruction_loss(pred, data.x, visible)
        for arm, (lm, ld) in zip(d.ARMS, [(0,0), (1,0), (0,1), (1,1), (1,1), (1,1)], strict=True):
            t = d.loss(arm, pred, data, visible, 1.)
            if arm != "D5":
                assert torch.equal(t.reconstruction, rec)
            assert torch.allclose(t.total, t.reconstruction + lm*t.magnitude + ld*t.direction)
        assert torch.autograd.gradcheck(
            lambda y: d.loss("D3", y, data, visible, 1.).total, (pred,))
        gradient = torch.autograd.grad(t.total, pred)[0]
        assert torch.all(gradient[visible] == 0)


def test_w8_inner_edge_counts_once_in_window_mean():
    data = d.Windows(torch.arange(8, dtype=torch.float64)[None], torch.zeros(1, 8))
    mask = list(reg.masks(data.x))[3]
    _, mean, scale = visible_normalize(data.x, mask)
    # Hidden errors +1 and -1 give changes 2, -1 and 2 instead of 1, 1 and 1.
    pred = (data.x - mean) / scale
    pred[0, 3:5] += torch.tensor([1., -1.]) / scale.item()
    loss = d.loss("D2", pred, data, mask, 1.)
    assert loss.direction.item() == pytest.approx(2/3)
    assert loss.total.item() == pytest.approx(loss.reconstruction.item()+2/3)
    flat = d.Windows(data.x, -data.x)
    assert d.loss("D2", pred, flat, mask, 1.).direction == 0


def test_reflection_and_position_policy():
    data = example(8, 64)
    plain = next(d.epochs("D0", data, 1701))
    mirrors = next(d.epochs("D4", data, 1701))
    other = next(d.epochs("D4", data, 1701))
    flags = []
    for a, b, c in zip(plain, mirrors, other, strict=True):
        assert torch.equal(a.ids, b.ids) and torch.equal(a.visible, b.visible)
        assert torch.equal(b.reflected, c.reflected)
        flags.extend(b.reflected.tolist())
        ix = b.reflected
        assert torch.equal(b.data.x[ix], 20 - a.data.x[ix])
        assert torch.equal(b.data.season[ix], -a.data.season[ix])
        assert torch.equal(b.data.x[~ix], a.data.x[~ix])
    assert any(flags) and not all(flags) and len(flags) == 64


def test_validation_control_reverses_sign_and_scores_every_transition():
    example_data = example(8)
    data = d.Windows(example_data.x, example_data.season, (("N0", 1, 0, 8000),))
    view = d.validation_views(None, data, .5)
    edge = view["transitions"]
    assert view["level_views"].shape == (1, 7, 4)
    assert edge["affected"].sum(1).tolist() == [[2, 3, 3, 3, 3, 3, 2]]
    assert torch.allclose(edge["sign_gap_pp"], torch.zeros_like(edge["sign_gap_pp"]))
    assert edge["panel_balanced_mae_pp"] == pytest.approx(edge["mae_pp"].mean().item())
    assert (view["level_views"][:, :, 1] <= view["level_views"][:, :, 0]).all()


@pytest.mark.parametrize("w", [4, 8])
def test_d5_cycles_cover_all_starts_and_balance_effective_positions(w):
    data = example(w, 35)
    n = w - w//4 + 1
    schedules = [d.epochs(arm, data, 1701) for arm in ("D0", "D5")]
    totals = torch.zeros_like(data.x)
    seen = torch.zeros(len(data.x), n)
    for _ in range(n):
        for a, b in zip(*(next(g) for g in schedules), strict=True):
            assert torch.equal(a.ids, b.ids)
            seen[b.ids, (~b.visible).long().argmax(1)] += 1
            totals[b.ids] += d.position_weights(b.visible)
    assert torch.all(seen == 1)
    assert torch.allclose(totals / n, torch.full_like(totals, 1/w))


def test_invalid_floor_and_masks_rejected():
    data = example(8)
    for q in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            d.loss("D3", data.x, data, list(reg.masks(data.x))[0], q)
    with pytest.raises(ValueError):
        d.loss("D5", data.x, data, torch.tensor([[False,True,False,True]*2]), 1.)


def test_no_fit_by_default(tmp_path):
    with pytest.raises(PermissionError):
        d.fit_cell("D0", "conv", 8, 1701)
    cmd = [sys.executable, "-B", "-m", "FG_TPL_Benchmark.dynamic"]
    ok = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, check=True)
    plan = json.loads(ok.stdout)
    assert not ok.stderr and not plan["training_authorized"] and not plan["evaluation_opened"]
    assert len(plan["cells"]) == len(set(plan["cells"])) == 240
    assert plan["widths"]["W4"]["change_scale_pp"] == pytest.approx(.69273753)
    assert plan["widths"]["W8"]["change_scale_pp"] == pytest.approx(.68525242)
    no = subprocess.run(cmd + ["--train"], cwd=tmp_path, capture_output=True, text=True)
    assert no.returncode == 2 and "--train" in no.stderr and not no.stdout
    assert not list(tmp_path.iterdir())


def test_transition_metrics_keep_flats_and_balance_affected_masks():
    # A two-point hole in W8: edge 1 is affected by two masks, edge 2 by three.
    x = torch.arange(8, dtype=torch.float64)[None]
    raw = x.clone()
    raw[0, 1] = raw[0, 0]
    hidden = torch.stack([~v for v in reg.masks(x)], dim=1)
    restored = raw[:, None, :].expand_as(hidden).clone()
    restored[0, 0, 1] += 3.
    stats = d.transition_metrics(raw, restored, hidden)
    assert stats["mae_pp"][0].tolist() == pytest.approx([1.5, 1., 0., 0., 0., 0., 0.])
    assert torch.isnan(stats["agreement"][0, 0])
    assert torch.isnan(stats["attenuation_pp"][0, 0])
    assert stats["agreement"][0, 1].item() == pytest.approx(2/3)
    assert stats["attenuation_pp"][0, 1].item() == pytest.approx(1.)


def test_fit_control_flow_with_stubbed_no_update_optimizer(monkeypatch):
    data = example(n=2)
    data = d.Windows(data.x.float(), data.season)
    monkeypatch.setattr(d, "development", lambda width: (data, data, 1.))
    previous = reg.components
    original = []

    def frozen(*args):
        model, optimizer = previous(*args)
        original.extend(p.detach().clone() for p in model.parameters())
        monkeypatch.setattr(optimizer, "step", lambda: None)
        return model, optimizer

    monkeypatch.setattr(reg, "components", frozen)
    model, report = d.fit_cell("D5", "conv", 4, 1701, authorize=True)
    assert all(torch.equal(p, before) for p, before in zip(model.parameters(), original, strict=True))
    assert report["best_epoch"] == 1 and len(report["history"]) == 9
    assert report["incomplete_cycle"] == 1 and not model.training
    for entry in report["history"]:
        assert entry["validation"] == report["initial"]
        assert set(entry["loss"]) == set(entry["grad_norm"]) == {
            "reconstruction", "magnitude", "direction", "total"}
        assert sum(entry["hidden_counts"]) == 2 and entry["reflected"] == 0
