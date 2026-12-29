"""Local biplots of the parts: one set of arrows for each cluster, from its centre, and read as the text says."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"
sys.path.insert(0, str(HERE))
import local_biplots as lb  # noqa: E402

STORED = json.loads((HERE / "local_biplots.json").read_text())


def test_each_cluster_has_its_own_arrows_from_its_own_centre():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(size=(40, 4)) * [3, 1, .1, .1], rng.normal(size=(40, 4)) * [.1, .1, 3, 1]])
    z = np.vstack([x[:40, :2], x[40:, 2:] + 50])
    a, b = lb.biplots(x, z, np.repeat([0, 1], 40), list("pqrs"))
    assert {v["input"] for v in a["arrows"][:2]} == {"p", "q"} and {v["input"] for v in b["arrows"][:2]} == {"r", "s"}
    np.testing.assert_allclose([a["centre"], b["centre"]], [z[:40].mean(0), z[40:].mean(0)])
    assert min(v["read"] for v in [*a["arrows"][:2], *b["arrows"][:2]]) > .99  # a larger part lies toward the head of its arrow


def test_the_number_of_neighbours_is_half_the_square_root():
    assert lb.neighbours(480) == 11 == STORED["neighbours"] and lb.neighbours(252) == 8


def test_the_stored_maps_hold_the_figures_of_the_text():
    last, level = STORED["last year"], STORED["level"]
    for v in (last, level):
        z, c = np.array(v["layout"]), np.array(v["cluster"])
        assert len(z) == 480 == sum(b["cases"] for b in v["biplots"]) and all(len(b["arrows"]) == 3 for b in v["biplots"])
        for k, b in enumerate(v["biplots"]):
            np.testing.assert_allclose(b["centre"], z[c == k].mean(0), atol=1e-3)
    read = [a["read"] for v in (last, level) for b in v["biplots"] for a in b["arrows"]]
    assert [round(b["sum"], 2) for b in last["biplots"]] == [-.27, .07, .44]
    assert (round(min(r for r in read if r >= .5), 2), round(max(read), 2)) == (.63, .9)
    assert last["counts"] == [3] * 5 and round(min(last["agreement"]), 2) == .87
    assert level["counts"] == [3, 3, 3, 5, 3] and round(sorted(level["agreement"])[4], 2) == .8
