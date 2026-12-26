import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
torch = pytest.importorskip("torch")
import nets  # noqa: E402
import structures as st  # noqa: E402


@pytest.fixture(scope="module")
def fitted():
    from sklearn.ensemble import HistGradientBoostingRegressor

    r = np.random.default_rng(0)
    x = r.normal(size=(400, 5))
    x[r.random(x.shape) < .1] = np.nan
    y = np.where(np.nan_to_num(x[:, 0]) > 0, 2., -1.) + .1 * r.normal(size=400)
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=30, max_leaf_nodes=8, random_state=0).fit(x, y), x


def test_the_leaves_rebuild_the_forecast(fitted):
    fit, x = fitted
    at, value = st.leaves(fit, x)
    total = fit._baseline_prediction.ravel()[0] + sum(v[at[:, j]] for j, v in enumerate(value))
    assert np.allclose(total, fit.predict(x))


def test_the_kernel_is_one_for_the_same_case_and_groups_what_the_trees_group(fitted):
    fit, x = fitted
    at, value = st.leaves(fit, x)
    k = st.kernel(at, at, value)
    assert np.allclose(np.diag(k), 1, atol=1e-5) and k.min() >= 0 and k.max() <= 1 + 1e-5
    up = np.nan_to_num(x[:, 0]) > 0
    assert k[up][:, up].mean() > k[up][:, ~up].mean() + .2


def cases(n=6, channels=18):
    r = torch.Generator().manual_seed(0)
    v = lambda *s: torch.randn(*s, generator=r)  # noqa: E731
    return [v(n, 8, channels), torch.ones(n, 8, channels), v(n, channels), torch.zeros(n, 8), torch.arange(n) % 4, torch.arange(n) % 3, torch.zeros(n, dtype=int)]


def test_the_opened_network_gives_the_same_tokens_and_weights_that_add_up():
    torch.manual_seed(0)
    net = nets.Net("timexer", 18, 3, 1, 1).eval()
    x = cases()
    with torch.no_grad():
        token, cross, past, carried = st.opened(net, x)
        assert torch.allclose(token, net.core(*x[:4]), atol=1e-5)
    assert torch.allclose(cross.sum(1), torch.ones(6), atol=1e-5) and cross.shape == (6, 17)
    assert (past.sum(1) < 1).all() and past.shape == (6, 4) and (carried > 0).all()


def test_what_the_series_carry_adds_up_to_the_output_of_attention():
    torch.manual_seed(0)
    W, att = nets.W, torch.nn.MultiheadAttention(nets.W, 4, 0., batch_first=True).eval()
    q, e = torch.randn(3, 1, W), torch.randn(3, 17, W)
    with torch.no_grad():
        got, w = att(q, e, e, need_weights=True, average_attn_weights=False)
        v = (e @ att.in_proj_weight[2 * W:].T + att.in_proj_bias[2 * W:]).reshape(3, 17, 4, W // 4).transpose(1, 2)
        parts = torch.einsum("nhs,nhsk,hkw->nsw", w[:, :, 0], v, att.out_proj.weight.T.reshape(4, W // 4, W))
    assert torch.allclose(parts.sum(1) + att.out_proj.bias, got[:, 0], atol=1e-5)


def test_hiding_a_series_leaves_the_others():
    x = cases()
    y = st.without(x, 3)
    assert (y[0][..., 3] == 0).all() and (y[1][..., 3] == 0).all() and torch.equal(y[0][..., 4], x[0][..., 4]) and (x[0][..., 3] != 0).any()


def test_precedents_are_the_nearest_with_one_for_each_economy_and_year():
    near, label = np.array([[.9, .8, .7, .6, .5]]), np.array([1, 1, 2, 3, 2])
    assert st.first(near, label, 3).tolist() == [[0, 2, 3]]


def test_rank_correlation_by_row():
    a = np.array([[1., 2, 3], [1, 2, 3]])
    assert np.allclose(st.ranked(a, np.array([[2., 4, 9], [9, 4, 2]])), [1, -1])
