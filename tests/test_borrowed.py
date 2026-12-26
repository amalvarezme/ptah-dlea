import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
pytest.importorskip("torch")
import borrowed as b  # noqa: E402

cm = b.cm


@pytest.fixture(scope="module")
def d():
    r, rows = np.random.default_rng(0), []
    for c in range(3):
        season = np.array([0., 1., -1., .5]) * (c + 1)
        u = 8 + np.cumsum(r.normal(0, .05, 90)) + season[np.arange(90) % 4]
        for t in range(cm.L - 1, 90):
            w = np.stack([u[t - cm.L + 1:t + 1], r.normal(size=cm.L)], 1)
            y = np.array([u[t + h] - u[t] if t + h < 90 else np.nan for h in range(1, cm.H + 1)])
            rows.append((w, y, c, 4 * 2003 + t))
    x, y, c, e = (np.array(a) for a in zip(*rows))
    return {"x": x, "y": y, "country": c, "end": e, "region": np.zeros(len(c), int), "regions": ["r"], "names": ["A", "B", "C"], "brk": np.zeros((len(c), cm.L), bool)}


def test_the_seasonal_shift_is_that_of_each_economy_and_ends_at_zero(d):
    idx, y = cm.fold(d, 2020)["train"]
    v = b.shift(d, idx, y[idx, 0])
    assert np.allclose(v[:, 3], 0)
    on = d["end"] % 4 == 0
    for c in range(3):
        assert np.allclose(v[on & (d["country"] == c), 0], c + 1, atol=.1)


def test_the_pandemic_weight_touches_only_its_quarters(d):
    idx, y = cm.fold(d, 2020)["train"]
    assert (b.pandemic(d, idx, y) == 1).all()
    big = d | {"y": np.where(np.isin(d["end"][:, None] + np.arange(1, 5), range(b.PANDEMIC[0], b.PANDEMIC[1] + 1)), d["y"] + 5, d["y"])}
    idx, y = cm.fold(big, 2022)["train"]
    w, due = b.pandemic(big, idx, y), big["end"][idx][:, None] + np.arange(1, 5)
    on = (due >= b.PANDEMIC[0]) & (due <= b.PANDEMIC[1])
    assert (w[~on] == 1).all() and len(np.unique(w[on])) == 1 and w[on][0] < .05


@pytest.mark.parametrize("name", b.CHANGES)
def test_no_piece_uses_a_target_dated_after_the_cut(d, name):
    later = d | {"y": np.where(d["end"][:, None] + np.arange(1, 5) >= 4 * 2018, 99., d["y"])}
    got = []
    for e in (d, later):
        part, change = cm.fold(e, 2018)["train"], b.CHANGES[name]
        s = b.scale(e, *part, change.get("scale"))
        got.append((s, b.base(e, part, s, change, 10.), b.pandemic(e, *part)))
    assert all(np.allclose(u, v) for u, v in zip(*got))


def test_the_linear_part_learns_a_seasonal_panel(d):
    p = cm.fold(d, 2020)
    s = cm.scales(d, *p["train"])
    at = np.flatnonzero(d["end"] // 4 == 2020)
    e = lambda f: np.nanmean(np.abs(f - d["y"])[at])  # noqa: E731
    assert e(b.linear(d, p["train"], s, 10.)) < .3 * e(0 * d["y"])


def test_what_is_joined_takes_one_change_of_each_family():
    gain = {"B1": -.01, "B2": -.01, "B3": -.03, "B4": -.02, "B5": -.02, "B6": .01, "B7": -.01, "B8": .02}
    part = {n: {"minus PTAH": {"all": {"value": v}}} for n, v in gain.items()}
    part2 = part | {"B7": {"minus PTAH": {"all": {"value": .01}}}}
    good = b.helpful({"choice": part, "choice without 2020 and 2021": part2})
    assert sorted(good) == ["B3", "B5"] and b.together(good) == {"linear": True, "scale": "naive"}
