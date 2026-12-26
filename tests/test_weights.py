import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
pytest.importorskip("torch")
import gate as g  # noqa: E402
import weights as w  # noqa: E402


def toy(n=800, seed=0):
    """The trees are exact where the fifth feature is positive, the transformer where it is negative."""
    r = np.random.default_rng(seed)
    x = np.column_stack([np.eye(4)[r.integers(0, 4, n)], r.normal(size=(n, 6))])
    gap = r.normal(size=n) + 1
    return x, gap, np.where(x[:, 4] > 0, gap, 0.)


@pytest.mark.parametrize("link", w.LINKS)
@pytest.mark.parametrize("penalty", w.PENALTIES)
def test_a_linear_gate_finds_the_member_of_each_case(link, penalty):
    x, gap, y = toy()
    v = w.linear(x, gap, y, .0003, link, penalty)(x)
    assert v[x[:, 4] > .5].mean() > .75 and v[x[:, 4] < -.5].mean() < .25
    assert np.abs(v * gap - y).mean() < .7 * np.abs(gap / 2 - y).mean()
    if link != "free":
        assert v.min() >= 0 and v.max() <= 1


@pytest.mark.parametrize("link", w.LINKS)
def test_a_strong_penalty_gives_the_mean(link):
    x, gap, y = toy()
    for penalty in w.PENALTIES:
        assert np.abs(w.linear(x, gap, y, 100., link, penalty)(x) - .5).max() < .02


def test_l1_leaves_out_features_and_l2_does_not():
    x, gap, y = toy()
    assert w.linear(x, gap, y, .03, "softmax", "L1").zeros > .3
    assert w.linear(x, gap, y, .03, "softmax", "L2").zeros == 0


@pytest.mark.parametrize("fit", (w.boosted, w.similar))
def test_rules_without_a_linear_form(fit):
    x, gap, y = toy()
    v = fit(x, gap, y, 1.)(x)
    assert v[x[:, 4] > .5].mean() > .7 and v[x[:, 4] < -.5].mean() < .3
    assert np.allclose(fit(x, gap, y, 0.)(x), .5)


def small(seed=0):
    r = np.random.default_rng(seed)
    c, e = (a.ravel() for a in np.meshgrid(np.arange(6), np.arange(4 * 2012 - 1, 4 * 2026 - 1), indexing="ij"))
    n = len(c)
    y = r.normal(size=(n, 4))
    return {"f": y[:, None] + r.normal(size=(n, 2, 4)), "y": y, "s": np.ones(n), "end": e, "country": c, "strength": r.random(n), "move": r.random(n), "missing": r.random(n),
            "years": np.full(n, 10.), "width": 1 + r.random((n, 2, 4))}


def test_no_weight_depends_on_a_target_dated_after_the_cut():
    a, year = small(), 2018
    b = {k: v.copy() for k, v in a.items()}
    b["y"][b["end"][:, None] + np.arange(1, 5) >= 4 * year] = 50.
    for p in (a, b):
        p["recent"] = g.recent(p)
    first = a["end"] == 4 * year - 1
    (u, _), (v, _) = w.rules(a), w.rules(b)
    u["horizon"], v["horizon"] = (w.served(p, w.by_horizon, (None,))[0] for p in (a, b))
    for k in u:
        assert np.allclose(u[k][first], v[k][first], atol=1e-6), k


def test_blocks_left_out_do_not_touch_what_they_are_forecast_from():
    end = np.arange(4 * 2000, 4 * 2012)
    d = {"end": end}
    got = w.blocks(d, (np.arange(len(end)), None))
    assert np.array_equal(np.sort(np.concatenate([i for i, _ in got])), np.arange(len(end)))
    for idx, (train, _) in got:
        assert np.abs(end[idx][:, None] - end[train][None]).min() > w.cm.H


def test_intervals_for_all_alternatives_are_wider_than_plain_ones():
    r = np.random.default_rng(0)
    a, b = (v.ravel() for v in np.meshgrid(np.arange(20), np.arange(30)))
    out = w.together(np.column_stack([r.normal(size=(600, 8)), np.full(600, -1.)]), a, b, 500)
    assert all(o["together"][1] - o["together"][0] > o["plain"][1] - o["plain"][0] for o in out[:8])
    assert abs(out[8]["value"] + 1) < 1e-12 and out[8]["together"][1] < -.99
