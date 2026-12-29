"""Contributions calibrated on past outcomes, and trees whose forecast is an exact sum by group of inputs."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture()
def mods(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    import additive
    import calibrate

    yield calibrate, additive
    for name in ("calibrate", "additive", "tables", "common", "score"):
        sys.modules.pop(name, None)


def panel(slopes, noise=.1):
    rng = np.random.default_rng(0)
    unit, year = (q.ravel() for q in np.meshgrid(np.arange(20), np.arange(2005, 2016), indexing="ij"))
    phi = rng.normal(size=(len(unit), 3))
    return phi, phi @ np.array(slopes) + noise * rng.normal(size=len(unit)), unit, year


def test_slopes_recover_what_each_input_gave_and_never_change_its_sign(mods):
    phi, t, unit, _ = panel([1., .3, -.5])
    b = mods[0].slopes(phi, t, unit, 0., 0.)
    np.testing.assert_allclose(b[:2], [1., .3], atol=.05)
    assert b[2] == 0
    np.testing.assert_allclose(mods[0].slopes(phi, t, unit, 1e6, 1e6), 1, atol=.01)
    common = mods[0].slopes(phi, t, unit, 1e6, 0.)
    assert np.ptp(common) < .01 and common[0] < .9


def test_calibration_of_a_year_does_not_see_its_outcomes(mods):
    phi, t, unit, year = panel([1., .3, .1])
    due = year + 1  # last year in which the outcome is dated
    a = mods[0].roll(phi, t, unit, year, due, [2013])
    changed = np.where(due >= 2013, 99., t)
    b = mods[0].roll(phi, changed, unit, year, due, [2013])
    np.testing.assert_array_equal(a["by_input"][year == 2013], b["by_input"][year == 2013])
    assert np.isnan(a["by_input"][year != 2013]).all()


def test_additive_trees_split_exactly_by_group(mods):
    ad = mods[1]
    rng, cm = np.random.default_rng(0), ad.cm
    n, c = 400, len(cm.CHANNELS)
    x = rng.normal(size=(n, cm.L, c)).cumsum(1)
    y = (x[:, -1, 0] * x[:, -1, 2])[:, None] * np.ones(cm.H)
    d = {"x": x, "brk": np.zeros((n, cm.L), bool), "y": y, "country": np.arange(n) % 5, "region": np.arange(n) % 2, "end": 40 + np.arange(n) % 8, "names": list("abcde"), "regions": ["r", "s"]}
    tr, idx = np.arange(300), np.arange(300, 330)
    f, parts, base = ad.fit_explain(d, (tr, y[tr]), idx, np.arange(16))
    np.testing.assert_allclose(base + parts.sum(1), f, atol=1e-9)
    assert parts.shape == (30, len(cm.GROUPS), cm.H)
    # moving one group moves only its own part
    d2 = d | {"x": x.copy()}
    d2["x"][300:, :, cm.CHANNELS.index("emp15")] += 3
    f2, parts2, _ = ad.fit_explain(d2, (tr, y[tr]), idx, np.arange(16))
    k = list(cm.GROUPS).index("employment")
    np.testing.assert_allclose(np.delete(parts2, k, 1), np.delete(parts, k, 1), atol=1e-9)


def test_a_member_that_sees_only_the_total_adds_to_that_part_alone(mods, monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    import exact

    rng, cm = np.random.default_rng(0), mods[1].cm
    n, c = 60, len(cm.CHANNELS)
    d = {"x": rng.normal(size=(n, cm.L, c)), "brk": np.zeros((n, cm.L), bool), "y": rng.normal(size=(n, cm.H)), "country": np.arange(n) % 5, "region": np.arange(n) % 2, "end": 4 * 10 + np.arange(n) % 8, "names": list("abcde"), "regions": ["r", "s"]}
    back = {q: np.flatnonzero(d["end"][:40] % 4 == q)[:4] for q in range(4)}
    at, mix = exact.mixtures(d, np.arange(40, 60), back)
    rate_only = lambda z: z["x"][:, -1, :1] ** 2 + z["country"][:, None] * np.ones(cm.H)
    f, base = exact.split(rate_only(mix), 20)
    own = d["x"][40:, -1, 0] ** 2
    np.testing.assert_allclose(f[:, 0], own + d["country"][40:])
    past = np.array([(d["x"][back[q], -1, 0] ** 2).mean() for q in d["end"][40:] % 4])
    np.testing.assert_allclose((f - base)[:, 0], own - past)
    assert (d["end"][at] == mix["end"]).all()
    sys.modules.pop("exact", None)


def test_a_dropped_group_leaves_no_trace(mods):
    ad = mods[1]
    rng, cm = np.random.default_rng(0), ad.cm
    n = 400
    x = rng.normal(size=(n, cm.L, len(cm.CHANNELS))).cumsum(1)
    d = {"x": x, "brk": np.zeros((n, cm.L), bool), "y": x[:, -1, :1] * np.ones(cm.H), "country": np.arange(n) % 5, "region": np.arange(n) % 2, "end": 40 + np.arange(n) % 8, "names": list("abcde"), "regions": ["r", "s"]}
    tr = np.arange(300)
    _, parts, _ = ad.explain(ad.fit(d, (tr, d["y"][tr]), (0,)), d, np.arange(300, 330), np.arange(16))
    assert np.abs(parts[:, 0]).max() < 1e-12
    assert np.abs(ad.fit_explain(d, (tr, d["y"][tr]), np.arange(300, 330), np.arange(16))[1][:, 0]).max() > .1


def test_joint_share_is_zero_for_a_sum_and_not_for_a_product(mods, monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    import joined

    cm, rng = mods[1].cm, np.random.default_rng(0)
    n, first = 30, [cm.CHANNELS.index(c[0]) for c in cm.GROUPS.values()]
    d = {"x": rng.normal(size=(n, cm.L, len(cm.CHANNELS))), "brk": np.zeros((n, cm.L)), "y": np.zeros((n, cm.H)), "future": np.zeros(n), "country": np.arange(n), "region": np.zeros(n, int), "end": np.zeros(n, int), "names": [], "regions": []}
    z = joined.rows(d, np.arange(5), np.arange(10, 14))["x"][:, -1][:, first]
    left, move, gap = joined.shares((z @ np.arange(1., 7))[:, None], 5)
    np.testing.assert_allclose(left, 0, atol=1e-9)
    np.testing.assert_allclose(gap, 0, atol=1e-9)
    left, _, gap = joined.shares((z[:, 0] * z[:, 1])[:, None], 5)
    assert np.abs(left).max() > .1 and np.abs(gap[:, :2]).max() > .1
    np.testing.assert_allclose(gap[:, 2:], 0, atol=1e-9)
    for name in ("joined", "shapley", "nets"):
        sys.modules.pop(name, None)


def test_agreed_parts_carry_the_signal_when_only_they_are_true(mods, monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    import agreed

    rng, n = np.random.default_rng(0), 3000
    real, noise = rng.normal(size=(n, 3, 1)), [rng.normal(size=(n, 3, 1)) for _ in range(3)]
    phi = [np.concatenate([real, q], 1) for q in noise]  # total and two inputs that all sums find; three that each invents
    total, same, other, mask = agreed.split(phi)
    assert mask[:, :2].all() and .2 < mask[:, 2:].mean() < .3
    np.testing.assert_allclose(total + same + other, phi[0].sum(1))
    unit, year = np.arange(n) % 20, np.arange(n) // 20 % 10
    r = agreed.study((total[:, 0], same[:, 0], other[:, 0]), real.sum(1)[:, 0], unit, year, 200)
    assert r["slope_agreed"]["value"] > .6 and abs(r["slope_others"]["value"]) < .1
    assert r["saved_agreed"]["economies"][0] > 0 > r["saved_others"]["economies"][1]
    sys.modules.pop("agreed", None)


def test_exchanged_labels_see_through_size(mods, monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    import agreed_checks as ac

    rng, n = np.random.default_rng(1), 4000
    phi = rng.normal(size=(n, 6))
    unit = np.arange(n) % 20
    big = np.abs(phi[:, 1:]) > .8
    label = big & (rng.random(big.shape) < .9)  # large parts are shared more often, nothing else
    assert ac.exchanged(phi, label, phi.sum(1), unit, 300)["p"] > .02
    real = rng.random(big.shape) < .5  # here only the shared parts are true
    target = phi[:, 0] + (phi[:, 1:] * real).sum(1)
    assert ac.exchanged(phi, real, target, unit, 300)["p"] < .01
    for name in ("agreed_checks", "agreed", "exact_checks", "sums", "shapley", "exact"):
        sys.modules.pop(name, None)


def test_excess_of_sharing_is_zero_when_labels_follow_size_only(mods, monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    import judged

    rng, n = np.random.default_rng(2), 6000
    phi = rng.normal(size=(n, 6))
    label = rng.random((n, 5)) < np.where(np.abs(phi[:, 1:]) > .8, .9, .2)
    noise = phi.sum(1) + rng.normal(size=n)
    x = judged.excess(phi, label, noise)
    assert abs(x.mean()) < 4 * x.std() / np.sqrt(n)
    real = rng.random((n, 5)) < .5
    x = judged.excess(phi, real, phi[:, 0] + (phi[:, 1:] * real).sum(1))
    assert x.mean() > 10 * x.std() / np.sqrt(n)
    for name in ("judged", "agreed", "exact_read", "exact_checks", "exact", "choose"):
        sys.modules.pop(name, None)


def test_attribution_methods_are_complete_and_agree_on_a_sum(mods):
    pytest.importorskip("torch")
    import methods
    import nets
    import torch

    torch.manual_seed(0)
    net = nets.Net("timexer", 8, 3, 2, 1).eval()
    torch.nn.init.normal_(net.head.weight, std=.1)  # the head starts at zero, which would leave the attention unused
    x = lambda n: (torch.randn(n, 8, 8), torch.ones(n, 8, 8), torch.randn(n, 8), torch.zeros(n, 8), torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.long), torch.zeros(n, dtype=torch.long))
    a, b = x(3), x(2)
    path, _, gap = methods.net_parts(net, a, b, steps=200)
    assert gap < 1e-5  # holding attention and scales fixed changes the gradient, not the forecast
    with torch.no_grad():
        far = [torch.cat([v[i:i + 1].expand(2, *v.shape[1:]) for i in range(3)]) for v in a]
        base = net(*[v.repeat(3, *[1] * (v.dim() - 1)) for v in b[:3]], *far[3:])[:, 0].reshape(3, 2, -1).mean(1)
        assert np.allclose(path.sum((2, 3)), (net(*a)[:, 0] - base).numpy(), atol=2e-2)

    class Sum:  # one step function per group: no path or order can change its parts
        def __init__(self, h):
            self.h = h

        def predict(self, z):
            return ((z > .1 * self.h) * [1., 2, 3, 4, 5, 6]).sum(1)

    rng = np.random.default_rng(0)
    u, v = rng.normal(size=(4, 6)), rng.normal(size=(5, 6))
    model = [Sum(h) for h in range(4)], [np.array([j]) for j in range(6)], lambda i: u if len(i) == 4 else v, np.ones(1)
    parts = methods.tree_path(model, {"country": np.zeros(9, int)}, np.arange(4), np.arange(5))
    for h in range(4):
        one = lambda z: (z > .1 * h) * np.array([1., 2, 3, 4, 5, 6])
        assert np.allclose(parts[..., h], one(u) - one(v).mean(0))


def test_saving_of_the_parts_adds_up_to_the_error_saved(mods):
    pytest.importorskip("torch")
    import opened

    rng = np.random.default_rng(0)
    parts, b, y = rng.normal(size=(30, 4, 4)), rng.normal(size=(30, 4)), rng.normal(size=(30, 4))
    f = b + parts.sum(1)
    total = sum(opened.saved(parts[:, j], f, y, b) for j in range(4))
    np.testing.assert_allclose(total, (y - b) ** 2 - (y - f) ** 2)


def test_nested_shapley_values_add_up_and_find_a_product_inside_one_input(mods):
    pytest.importorskip("torch")
    import common as cm
    import pieces as pc

    rng = np.random.default_rng(0)
    n, series = 6, len(cm.CHANNELS)
    d = {"x": rng.normal(size=(n, 8, series)), "brk": np.zeros((n, 8), bool), "country": np.arange(n), "region": np.zeros(n, int), "end": np.full(n, 8002), "names": list("abcdef"), "regions": ["r"]}

    def f(z):  # level of the total times its last-year change, plus the level of employment
        x = z["x"]
        k = cm.CHANNELS.index("emp15")
        return np.repeat((x[:, -1, 0] * (x[:, -1, 0] - x[:, 3, 0]) + x[:, -1, k])[:, None], cm.H, 1)

    idx, back = np.array([0, 1]), np.array([2, 3, 4])
    phi = pc.owen(f, d, idx, back)
    np.testing.assert_allclose(phi.sum((1, 2)), f({"x": d["x"][idx]}) - f({"x": d["x"][back]}).mean(0))
    used = np.abs(phi).max((0, 3)) > 1e-12
    emp = list(cm.GROUPS).index("employment")
    assert used[0].tolist() == [True, True, False] and used[emp].tolist() == [True, False, False] and used.sum() == 3


def test_coupled_pieces_add_up_to_the_part_of_each_input(mods):
    pytest.importorskip("torch")
    import pieces_read as pr

    rng = np.random.default_rng(0)
    part, shape = rng.normal(size=(5, 6, 4)), rng.normal(size=(5, 6, 3, 4))
    np.testing.assert_allclose(pr.placed(part, shape).sum(2), part)
    np.testing.assert_allclose(pr.placed(shape.sum(2), shape), shape)
    np.testing.assert_allclose(pr.placed(part, np.zeros_like(shape)), np.repeat(part[:, :, None] / 3, 3, 2))


def test_firm_reasons_need_the_sign_of_every_reading(mods):
    pytest.importorskip("torch")
    import hybrid as hy

    p = {r: np.ones((1, 2, 1)) for r in hy.READINGS}
    p["timexer lrp"] = np.array([[[1.0], [-1.0]]])
    value, firm = hy.hybrid(p)
    assert value.ravel().tolist() == [1, 1] and firm.ravel().tolist() == [True, False]


def test_quarterly_atoms_rebuild_the_window_with_its_gaps(mods):
    pytest.importorskip("torch")
    import quarters as qu

    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 8, len(qu.OWNER)))
    x[0, 2:4, 0] = x[1, 0, 3] = x[2, :, 5] = np.nan
    a, b = qu.atoms(x), qu.atoms(rng.normal(size=x.shape))
    np.testing.assert_allclose(qu.build(a, b, np.ones(x.shape, bool)), x)
    np.testing.assert_allclose(a[1][3, 3:, 0].sum(), x[3, 7, 0] - x[3, 3, 0])  # the last year is the last four changes
    on = np.zeros(x.shape, bool)
    on[:, qu.PIECES["older"]] = True
    y, z = qu.build(a, b, on), qu.build(b, b, on)
    np.testing.assert_allclose(y[3:, 3:], z[3:, 3:])  # the older piece does not touch the last five quarters


def test_values_of_atoms_match_a_known_sum_exactly_and_by_sampling(mods):
    pytest.importorskip("torch")
    import common as cm
    import quarters as qu

    rng = np.random.default_rng(0)
    n = 5
    d = {"x": rng.normal(size=(n, 8, len(qu.OWNER))), "brk": np.zeros((n, 8), bool), "country": np.arange(n), "region": np.zeros(n, int), "end": np.full(n, 8002), "names": list("abcde"), "regions": ["r"]}
    d["atoms"] = qu.atoms(d["x"])
    f = lambda z: np.repeat((2 * (z["x"][:, 7, 0] - z["x"][:, 6, 0]) + z["x"][:, 7, 1] * (z["x"][:, 3, 1] - z["x"][:, 2, 1]))[:, None], cm.H, 1)
    idx, back = np.array([0]), np.array([1, 2, 3, 4])
    each = qu.owen(f, d, idx, back, [[a] for a in range(8)])[0]
    np.testing.assert_allclose(each.sum((0, 1)), f({"x": d["x"][idx]})[0] - f({"x": d["x"][back]}).mean(0))
    move = d["x"][:, 7, 0] - d["x"][:, 6, 0]
    np.testing.assert_allclose(each[0, 7], 2 * (move[0] - move[back].mean()))
    assert (np.abs(each[1, [0, 3]]) > 1e-9).all() and np.abs(np.delete(each[1], [0, 3], 0)).max() < 1e-12
    np.testing.assert_allclose(qu.owen(f, d, idx, back, list(qu.PIECES.values()))[0].sum(1), each.sum(1))
    tables = [qu.table(f, d, idx, back, j, [[a] for a in range(8)])[0] for j in range(6)]
    np.testing.assert_allclose(qu.sampled(tables, 4000, np.random.default_rng(0)), each, atol=.12)


def test_attributions_by_atom_add_up_to_those_by_input(mods):
    torch = pytest.importorskip("torch")
    import methods as me
    import nets
    import quarters as qu

    torch.manual_seed(0)
    c = len(qu.OWNER)
    net = nets.Net("timexer", c, 3, 2, 1).eval()
    torch.nn.init.normal_(net.head.weight, std=.1)

    def tensors(n):
        m = (torch.rand(n, 8, c) > .2).float()
        m[:, -1] = 1
        z = torch.randn(n, 8, c) * m
        z[:, -1] = 0
        return z, m, torch.randn(n, c), torch.zeros(n, 8), torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)

    x, b = tensors(2), tensors(3)
    path, lrp, _ = me.net_parts(net, x, b, 4)
    new, rel = qu.net_atoms(net, x, b, (4,))
    np.testing.assert_allclose(new[4].sum(2), path.sum(2), atol=1e-5)
    np.testing.assert_allclose(rel.sum(2), lrp.sum(2), atol=1e-5)


def test_equal_correction_never_moves_away_from_values_with_the_same_total(mods):
    pytest.importorskip("torch")
    import quarters_read as qr

    rng = np.random.default_rng(0)
    real, shape = rng.normal(size=(20, 6, 3, 4)), rng.normal(size=(20, 6, 3, 4))
    fixed = qr.equal(real.sum(2), shape)
    np.testing.assert_allclose(fixed.sum(2), real.sum(2))
    assert (((fixed - real) ** 2).sum(2) <= ((shape - real) ** 2).sum(2) + 1e-12).all()


def test_linear_reader_is_the_ridge_of_the_tables_and_its_parts_add_up(mods):
    pytest.importorskip("torch")
    import common as cm
    import linear
    import quarters as qu
    import tables

    rng = np.random.default_rng(0)
    n = 160
    d = {"x": rng.normal(size=(n, 8, len(qu.OWNER))), "brk": np.zeros((n, 8), bool), "country": np.arange(n) % 4, "region": np.arange(n) % 2, "end": 8000 + np.arange(n) // 4, "names": list("abcd"), "regions": ["r", "s"]}
    d["x"][3, 2, 1] = np.nan
    y = np.repeat((d["x"][:, 7, 0] - d["x"][:, 3, 0])[:, None], cm.H, 1)
    part, idx = (np.arange(120), y), np.arange(120, n)
    f = linear.model(d, part, 1.0)
    at = {k: d[k][idx] for k in ("x", "brk", "country", "region", "end")} | {"names": d["names"], "regions": d["regions"]}
    np.testing.assert_allclose(f(at), tables.fit_predict("ridge", True, d, part, idx, 1.0))
    d["atoms"] = qu.atoms(d["x"])
    back = np.arange(5)
    owen, base, whole = linear.rb.parts(f, d, 130, lambda on: np.repeat(back[None], len(on), 0))
    np.testing.assert_allclose(owen.sum((0, 1)) + base, whole)
    np.testing.assert_allclose(whole, f(at)[10])
    assert np.abs(owen[0, 1]).min() > 3 * np.abs(owen[1:]).max()  # the last-year change of the first input is what made the target


def test_sign_of_a_slope_is_zero_when_its_interval_holds_zero(mods):
    pytest.importorskip("torch")
    import linear

    assert linear.sign({"both": [[.1, .2], [-.2, -.1], [-.1, .1], [0., .1]]}) == [1, -1, 0, 0]


def test_slopes_taken_together_tell_the_level_from_the_past_of_the_economy(mods):
    pytest.importorskip("torch")
    import robust_read as rr

    rng = np.random.default_rng(0)
    co, year = (q.ravel() for q in np.meshgrid(np.arange(12), np.arange(2000, 2020), indexing="ij"))
    past, change = rng.normal(size=12)[co], rng.normal(size=len(co))
    level = past + rng.normal(size=len(co))
    t = np.repeat((-2 * level + change)[:, None], 4, 1)
    got = rr.joint(level, change, t, co, year, {"past mean": past}, {"level": 1, "last year": 1, "past mean": 1})
    np.testing.assert_allclose([got[k]["value"][0] for k in ("level", "last year", "past mean")], [-2, 1, 0], atol=1e-9)
    np.testing.assert_allclose(rr.joint(level, change, t, co, year)["level"]["value"], -2 * level.std())


def test_rival_without_reports_guesses_the_commonest_movement_and_skips_inputs_without_data(mods):
    pytest.importorskip("torch")
    import observed as ob

    V, none = ob.V, ("not_stated", 0, "none")
    word = np.full((4, len(V)), "unknown")
    word[:, 0] = ["rise", "rise", "rise", "fall"]
    reads = [{v: ("fall", 3, "observed") if k in (0, 3) and v == V[0] else ("rise", 3, "observed") if v == V[1] else none for v in V} for k in range(4)]
    got = ob.against(reads, word, np.full(4, 2010), np.arange(4), {"all": np.ones(4, bool)})["all"]
    assert got["right, rival"]["value"] == .5 and got["report minus rival"]["value"] == 0  # the rival is right for the first, the report for the last
    assert ob.years({"value": 1, "both": [0, 3.92]}, 5) == pytest.approx(5 * 2.8**2)


def test_quote_check_draws_blind_rows_and_scores_them(mods):
    import json

    import quote_check as qc

    rows = json.loads((Path(qc.__file__).parent / "observed.json").read_text())["rows"]
    said = {(r["case"], r["input"]): r["stated"] for r in rows if r["class"] in qc.STATED and r["quarters"] >= 2}
    gain = qc.against_others(rows, said)  # the readers themselves give the H5 of observed.json
    whole = json.loads((Path(qc.__file__).parent / "observed.json").read_text())["gains"]["statements"]["all"]
    assert len(gain) == whole["compared"] and abs(sum(gain.values()) / len(gain) - whole["own minus others"]["value"]) < 1e-9

    packets = {r["case"]: {"text": ""} for r in rows}
    named = {c: w.split("|")[0].replace("[eé]", "e").replace("[uú]", "u") for c, w in qc.ROOT.items()}
    for r in rows:
        if r["class"] in qc.STATED:
            packets[r["case"]]["text"] += f" {named[r['case'][:3]]} {r['quote']}"
    chosen = qc.sample(rows, packets)
    assert chosen == qc.sample(rows, packets) and len({k["id"] for k in chosen}) == 112
    real, decoys = [k for k in chosen if not k["decoy"]], [k for k in chosen if k["decoy"]]
    assert len({(k["case"], k["input"]) for k in real}) == 100 and all((k["case"], k["input"]) == (k["shown_case"], k["shown_input"]) for k in real)
    assert sorted(k["decoy"] for k in decoys) == ["economy"] * 6 + ["input"] * 6 and all((k["case"], k["input"]) != (k["shown_case"], k["shown_input"]) for k in decoys)

    way = {v: k for k, v in qc.WAY.items()}
    good = {k["id"]: {"input": "No" if k["decoy"] == "input" else "Sí", "economy": "No" if k["decoy"] == "economy" else "Sí", "way": way[k["stated"]], "seen": "Observado", "quarters": "3", "comment": None} for k in chosen}
    out = qc.score(good, chosen, rows)
    assert out["usable"] and out["sound"] and out["right"]["value"] == 1 and out["decoys refused"] == 12
    first = real[0]["id"]
    for change in ({"input": "Dudoso"}, {"economy": "No"}, {"way": "No dice un cambio"}, {"seen": "Estimado o proyectado"}, {"quarters": "1"}):
        assert qc.score(good | {first: good[first] | change}, chosen, rows)["wrong rows"] == [first]
    assert not qc.score({k: v | {"input": "Sí", "economy": "Sí"} for k, v in good.items()}, chosen, rows)["usable"]
    assert qc.score(good | {first: good[first] | {"way": None}}, chosen, rows)["missing"] == [first]
    dim = qc.score(good | {first: good[first] | {"economy": "Dudoso"}}, chosen, rows)
    assert dim["right"]["value"] == .99 and dim["right, without the economy (after seeing the answers)"]["value"] == 1


def test_stored_check_of_the_quotes_gives_the_published_values_and_fills_data_file_s2(mods):
    import csv
    import json

    import quote_check as qc
    import review_tables as rt

    here = Path(qc.__file__).parent
    stored = json.loads((here / "quote_check.json").read_text())
    rows = json.loads((here / "observed.json").read_text())["rows"]
    given, took, key = qc.stored(stored["rows"], rows)
    assert json.loads(json.dumps(qc.score(given, key, rows, took))) == stored["score"]
    assert stored["score"]["decoys refused"] == 12 and round(stored["score"]["right"]["value"], 2) == .46 and not stored["score"]["sound"]

    with (here.parents[1] / "Reports" / "quote_review.csv").open(encoding="utf-8-sig", newline="") as f:
        table = {r["id"]: r for r in csv.DictReader(f)}
    read = {i: r for i, r in table.items() if r["human_review"]}
    assert len(table) == 2426 and sum(r["mark_in_the_paper"] == "documented" for r in table.values()) == 591 and set(read) == {f"{r['case']}-{r['input']}" for r in stored["rows"] if not r["decoy"]}
    assert {k: sum(r["human_review"] == k for r in read.values()) for k in rt.REVIEW} == {"right": 46, "economy in doubt": 49, "differs": 5}
    assert sum(bool(r["known_doubt"]) for r in table.values()) == 16 and all(table[f"{c}-{v}"]["mark_in_the_paper"] == "documented" for c, v in rt.DOUBT)
