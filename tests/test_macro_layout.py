"""The layout with GDP, prices and the six further series (L286, L347): 26 series, 19 inputs, 8 groups.  Synthetic data only."""
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"
sys.path[:0] = [str(FOLDER), str(FOLDER.parent / "evidence-rag-historical")]

import documented_figure as df  # noqa: E402
import full as fu  # noqa: E402
import members as mb  # noqa: E402
import sister_macro as sm  # noqa: E402
import structures as st  # noqa: E402
import wide as wd  # noqa: E402

NEW = ["output", "prices"]
FURTHER = ["expected growth", "sentiment", "vacancies", "protection", "union density", "self-employment"]


@pytest.fixture(scope="module")
def toy():
    """Twenty random series of arm D; case 0 and past origins 1 to 3, one of the forecasters using GDP, prices and a flow."""
    names, owner, unions, groups = wd.layout("D")
    x = np.random.default_rng(0).normal(size=(4, 8, len(owner)))
    d = {"x": x, "atoms": wd.qu.atoms(x), "names": ["A"], "regions": ["r"], "brk": np.zeros((4, 8)), "country": np.zeros(4, int), "region": np.zeros(4, int), "end": 4 * np.arange(4)}
    channels = [*wd.cm.CHANNELS, *wd.ip.ARMS["D"]]
    at = lambda c: channels.index(c)  # noqa: E731

    def f(z):
        v = np.nan_to_num(z["x"][:, -1])
        return np.stack([v[:, 0] + v[:, at("gdp")] * v[:, at("cpi")] + v[:, at("p_EU")] * v[:, 0] + h * v[:, at("gdp")] for h in range(4)], 1)
    fill = lambda on: np.repeat(np.array([1, 2, 3])[None], len(on), 0)  # noqa: E731
    return d, f, names, owner, unions, groups, fill


def test_arm_d_has_nineteen_inputs_in_eight_groups_with_the_flows_last():
    names, owner, unions, groups = wd.layout("D")
    assert (len(owner), len(names), len(groups)) == (26, 19, 8)
    inside = {g: [names[k] for k in u] for g, u in zip(groups, unions)}
    assert inside["output and prices"] == [*NEW, "expected growth", "sentiment"] and inside["labour-market flows"] == ["vacancies", "job loss", "job finding", "inactivity"]
    assert {wd.FURTHER[c]: g for c, g in sm.FURTHER.items()} == {n: wd.UNION[n] for n in FURTHER}  # the companion groups are ours
    assert inside["education composition"] == ["composition", "protection", "union density", "self-employment"]
    flows = {"job loss", "job finding", "inactivity"}
    assert {names[k] for k in owner[-6:]} == flows and not flows & {names[k] for k in owner[:-6]}
    assert (len(wd.layout("P")[1]), len(wd.layout("P")[0]), len(wd.layout("P")[3])) == (20, 13, 8)
    assert (len(wd.layout("W")[1]), len(wd.layout("W")[0]), len(wd.layout("W")[3])) == (18, 11, 7)


def test_the_two_new_parts_add_up_to_the_exact_value_of_their_group(toy):
    d, f, names, owner, unions, groups, fill = toy
    group = np.array([next(g for g, u in enumerate(unions) if k in u) for k in owner])
    phi, base, full = wd.parts(f, d, 0, fill, owner, unions)
    mine = groups.index("output and prices")
    v = lambda s: f({"x": np.where(np.array(s)[group], d["x"][:1], d["x"][1:])}).mean(0)  # noqa: E731
    want = 0
    for s in itertools.product((False, True), repeat=len(groups) - 1):
        out, on = [*s[:mine], False, *s[mine:]], [*s[:mine], True, *s[mine:]]
        want = want + math.factorial(sum(s)) * math.factorial(len(s) - sum(s)) / math.factorial(len(groups)) * (v(on) - v(out))
    assert np.allclose(phi.sum(1)[unions[mine]].sum(0), want) and np.abs(want).max() > 0
    assert np.allclose(phi.sum((0, 1)) + base, full)


def test_an_economy_without_flows_gets_no_flow_part_and_still_gets_gdp_and_prices(toy):
    d, f, names, owner, unions, _, fill = toy
    x = d["x"].copy()
    x[..., -6:] = np.nan
    (bare, idx, _), = wd.split(d | {"x": x}, np.array([0]), len(wd.FLOWS))
    played = wd.in_play(unions, names, bare)
    assert "vacancies" in {names[k] for u in played for k in u}
    phi = wd.parts(f, bare, 0, fill, owner, played)[0]
    size = dict(zip(names, np.abs(phi).sum((1, 2))))
    assert size["job loss"] == size["job finding"] == size["inactivity"] == 0 and size["output"] > 0 and size["prices"] > 0


def test_a_further_series_that_the_case_lacks_gets_no_part_and_the_others_keep_theirs(toy):
    d, f, names, owner, unions, _, fill = toy
    channels = [*wd.cm.CHANNELS, *wd.ip.ARMS["D"]]
    reads = lambda z: f(z) + np.nan_to_num(z["x"][:, -1:, channels.index("vacancies")]) + np.nan_to_num(z["x"][:, -1:, channels.index("union")])  # noqa: E731
    x = d["x"].copy()
    x[0, :, channels.index("vacancies")] = np.nan
    x[1, :5, channels.index("union")] = np.nan  # known at some quarter: not lacking
    parts = wd.split(d | {"x": x}, np.array([0, 1]), len(wd.FLOWS))
    assert sorted((tuple(i), tuple(q.get("erased", ()))) for q, i, _ in parts) == [((0,), ("vacancies",)), ((1,), ())]
    data = next(q for q, i, _ in parts if i[0] == 0)
    assert np.isnan(data["x"][:, :, channels.index("vacancies")]).all() and np.isfinite(data["x"][..., -6:]).all()
    phi, base, full = wd.parts(reads, data, 0, fill, owner, wd.in_play(unions, names, data))
    size = dict(zip(names, np.abs(phi).sum((1, 2))))
    assert size["vacancies"] == 0 and size["union density"] > 0 and size["job loss"] > 0
    assert np.allclose(phi.sum((0, 1)) + base, full) and np.allclose(full, reads({"x": x[:1]})[0])


def test_inputs_without_a_report_reading_are_labelled_so(monkeypatch):
    assert fu.NOT_READ == list(wd.UNREAD) and [n for n, r in zip(fu.NAMES, fu.LABOR) if not r] == [*NEW, *FURTHER]
    monkeypatch.setattr(fu, "READ", fu.LABOR)
    said = np.zeros((3, len(fu.NAMES)), bool)
    said[:2, fu.NAMES.index("total")] = True
    out = fu.by_input(said)
    assert out["total"] == 2 and out["youth"] == 0 and out["output"] == out["prices"] == "not read"


def test_the_figure_shows_every_input_and_does_not_call_an_unread_one_silent(monkeypatch):
    monkeypatch.setattr(wd, "UNREAD", (*NEW, *FURTHER))
    assert list(df.SHOWN) == sorted(df.SHOWN, key=list(df.SHOWN).index) and set(df.SHOWN) == set(wd.layout("D")[0])
    rows = {("A-2024", "total"): {"class": "not stated", "issued": "2024-10"}}
    assert df.row(rows, "A", "total") is rows["A-2024", "total"]
    assert df.status(df.row(rows, "A", "total")) == "silent" and df.status(df.row(rows, "A", "output")) == df.status(df.row(rows, "A", "prices")) == "not read"


def test_the_attention_shares_have_one_column_for_each_series_but_the_total():
    assert st.WIDTH == 25


def test_arm_w_has_to_repeat_the_forecasts_of_the_first_version():
    old = {"trees": np.array([[1., np.nan]]), "timexer": np.array([[2., 3.]]), "ridge": np.zeros((1, 2))}
    assert mb.distance(old, old) == 0
    assert mb.distance(old | {"timexer": np.array([[2., 3.5]])}, old) == .5
    assert mb.distance(old | {"trees": np.array([[1., 0.]])}, old) == np.inf


def test_groups_that_psanh_does_not_have_are_left_empty():
    out = wd.matched_groups(np.array([[[1.], [2.]]]), ["a", "b"], ["c", "a", "b"])
    assert np.isnan(out[:, 0]).all() and out[0, 1:, 0].tolist() == [1., 2.]


def test_a_run_can_be_restricted_to_members_and_years(monkeypatch):
    jobs = [(m, y) for m in wd.MEMBERS for y in range(2012, 2018)]
    key = lambda j: j  # noqa: E731
    monkeypatch.delenv("MEMBERS", raising=False), monkeypatch.delenv("YEARS", raising=False)
    assert wd.chosen(jobs, key) == jobs
    monkeypatch.setenv("MEMBERS", "net0,net1"), monkeypatch.setenv("YEARS", "2012-2014,2017")
    assert wd.chosen(jobs, key) == [(m, y) for m in ("net0", "net1") for y in (2012, 2013, 2014, 2017)]
    monkeypatch.setenv("MEMBERS", "net7")
    with pytest.raises(ValueError):
        wd.chosen(jobs, key)


def test_only_the_transformer_members_move_to_the_device(monkeypatch):
    monkeypatch.delenv("DEVICE", raising=False)
    assert [wd.device(m) for m in wd.MEMBERS] == ["cpu"] * 4
    monkeypatch.setenv("DEVICE", "cuda")
    assert [wd.device(m) for m in wd.MEMBERS] == ["cpu", "cuda", "cuda", "cuda"]


def test_late_gdp_is_the_series_one_quarter_before_and_nothing_else_moves():
    if not (wd.cm.CACHE / "ilostat/panel.csv").exists():
        pytest.skip("needs the panel")
    d, q = wd.ip.data("D")["x"], wd.ip.data("Q")["x"]
    j = len(wd.cm.CHANNELS) + wd.ip.ARMS["D"].index("gdp")
    a, b = d[:, :-1, j], q[:, 1:, j]
    both = np.isfinite(a) & np.isfinite(b)
    assert both.mean() > 0.9 and (a[both] == b[both]).all()
    rest = np.arange(d.shape[2]) != j
    np.testing.assert_array_equal(d[:, :, rest], q[:, :, rest])
