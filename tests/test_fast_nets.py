"""The windows built beside the network give the forecasts of the numpy route."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
torch = pytest.importorskip("torch")
import common as cm  # noqa: E402
import fast_nets as fn  # noqa: E402
import nets  # noqa: E402
import quarters as qu  # noqa: E402


@pytest.mark.parametrize("size", [None, 7])
def test_the_forecasts_are_those_of_the_numpy_route(size):
    rng = np.random.default_rng(0)
    n, c, r = 30, 5, 4
    x = rng.normal(size=(n, cm.L, c)).cumsum(1)
    x[rng.random(x.shape) < .3] = np.nan
    x[3, :, 2] = np.nan  # a series the case never had
    d = {"x": x, "brk": (rng.random((n, cm.L)) < .1).astype(float), "end": np.arange(n) + 8000, "country": rng.integers(0, 3, n), "region": rng.integers(0, 2, n)}
    d["atoms"] = qu.atoms(x)
    torch.manual_seed(0)
    net = nets.Net("timexer", c, 3, 2, 1).eval()
    torch.nn.init.normal_(net.head.weight, std=.1)
    _, stats = nets.tensors(d, np.arange(n), None, True)
    scale, on, back = np.array([.5, 1., 2.]), rng.random((9, cm.L, c)) < .5, rng.integers(0, n, (9, r))
    for case in (3, 8):
        q = {k: np.repeat(d[k][[case]], 9 * r, 0) for k in ("brk", "country", "region", "end")}
        q["x"] = qu.build([np.repeat(a[[case]], 9 * r, 0) for a in d["atoms"]], [a[back.ravel()] for a in d["atoms"]], np.repeat(on, r, 0))
        with torch.no_grad():
            old = net(*nets.tensors(q, np.arange(9 * r), stats, True)[0])[:, 0].numpy() * scale[d["country"][case]]
        new = fn.quick(net, stats, scale, "cpu", size)(d, case, back, on)
        assert np.abs(new.reshape(old.shape) - old).max() < 1e-6 and np.ptp(old) > .01
