"""Independent Phase 5.7 comparator implementations for FG-TPL (v09 E2 & E5).

Covers:
- E2 representation comparators: k-Shape (tslearn), training-only UMAP+K-means, and local PCA biplot.
  All clustering comparators map each cluster to its nearest observed training representative
  so downstream distortion is measured in the common normalized shape space.
- E5 Track U headline comparators (W=8 -> H=4 direct changes, plus deterministic quarter sin/cos):
  Seasonal naive, local seasonal ARIMA, F0 direct ridge & Eq. (38) coupled ridge, Elastic Net,
  anisotropic RBF+WhiteKernel GP, shallow MLP (shared & separate heads), compact N-HiTS (stacks
  pooling/interp 4, 2, 1), and compact TFT (1 GRU layer, gated variable selection, 2 attn heads).
- E5 Track X multivariate comparator (Tier B):
  compact iTransformer (2 layers, 2 heads, 1 token per variable's W=8 history within one economy).

Zero external weights, forecasts, residuals, rankings, or eligibility lists enter this module.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tslearn.clustering import KShape
import umap

from FG_TPL.forecasting import fit_coupled_horizon_ridge, fit_f0_direct_ridge, predict_ridge


@dataclass(frozen=True)
class ObservedClusterComparator:
    """Cluster assignment mapped to nearest observed training representative."""

    name: str
    labels_train: np.ndarray
    labels_eval: np.ndarray
    medoid_indices: np.ndarray
    distortion_eval: float
    extra: dict[str, Any]


def _nearest_observed_medoids(
    train_shapes: np.ndarray,
    train_labels: np.ndarray,
    k: int,
) -> np.ndarray:
    indices = []
    for c in range(k):
        members = np.flatnonzero(train_labels == c)
        if len(members) == 0:
            raise ValueError(f"Empty cluster {c} in observed medoid mapping")
        sub = train_shapes[members]
        d2 = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=2)
        indices.append(int(members[int(np.argmin(d2.mean(axis=1)))]))
    return np.asarray(indices, dtype=np.int64)


def _common_shape_distortion(eval_shapes: np.ndarray, eval_labels: np.ndarray, train_shapes: np.ndarray, medoids: np.ndarray) -> float:
    centers = train_shapes[medoids]
    chosen = centers[eval_labels]
    return float(np.mean(np.sum((eval_shapes - chosen) ** 2, axis=1)))


def fit_kshape_comparator(
    train_shapes: np.ndarray,
    eval_shapes: np.ndarray,
    *,
    k: int,
    seed: int = 1701,
    max_iter: int = 20,
) -> ObservedClusterComparator:
    """Fit tslearn k-Shape on training shapes only and audit distortion on common shape space."""
    tr = np.asarray(train_shapes, dtype=np.float64)
    ev = np.asarray(eval_shapes, dtype=np.float64)
    ks = KShape(n_clusters=k, n_init=2, max_iter=max_iter, random_state=seed)
    tr_lab = ks.fit_predict(tr[:, :, None])
    ev_lab = ks.predict(ev[:, :, None])
    meds = _nearest_observed_medoids(tr, tr_lab, k)
    dist = _common_shape_distortion(ev, ev_lab, tr, meds)
    return ObservedClusterComparator("k-Shape", tr_lab, ev_lab, meds, dist, {"n_iter": int(ks.n_iter_)})


def fit_umap_kmeans_comparator(
    train_shapes: np.ndarray,
    eval_shapes: np.ndarray,
    *,
    k: int,
    seed: int = 1701,
    n_neighbors: int = 10,
) -> ObservedClusterComparator:
    """Fit UMAP strictly on training shapes, cluster with K-means, map to observed representatives."""
    tr = np.asarray(train_shapes, dtype=np.float64)
    ev = np.asarray(eval_shapes, dtype=np.float64)
    nn_eff = max(2, min(n_neighbors, len(tr) - 2))
    reducer = umap.UMAP(n_components=2, n_neighbors=nn_eff, random_state=seed, n_jobs=1)
    z_tr = reducer.fit_transform(tr)
    z_ev = reducer.transform(ev)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    tr_lab = km.fit_predict(z_tr)
    ev_lab = km.predict(z_ev)
    meds = _nearest_observed_medoids(tr, tr_lab, k)
    dist = _common_shape_distortion(ev, ev_lab, tr, meds)
    return ObservedClusterComparator(
        "UMAP+KMeans",
        tr_lab,
        ev_lab,
        meds,
        dist,
        {"embed_dim": 2, "n_neighbors": int(nn_eff), "eval_embedding_shape": list(z_ev.shape)},
    )


def fit_local_biplot_comparator(
    train_shapes: np.ndarray,
    eval_shapes: np.ndarray,
    *,
    n_components: int = 2,
) -> dict[str, Any]:
    """Independent quarterly PCA biplot fitted on training only (interpretive view, never target label)."""
    tr = np.asarray(train_shapes, dtype=np.float64)
    ev = np.asarray(eval_shapes, dtype=np.float64)
    scaler = StandardScaler()
    tr_s = scaler.fit_transform(tr)
    ev_s = scaler.transform(ev)
    pca = PCA(n_components=n_components)
    z_tr = pca.fit_transform(tr_s)
    z_ev = pca.transform(ev_s)
    return {
        "name": "Local-Biplot(PCA)",
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "loadings_shape": list(pca.components_.shape),
        "train_scores_shape": list(z_tr.shape),
        "eval_scores_shape": list(z_ev.shape),
    }


# ---------------------------------------------------------------------------
# E5 Track U & Track X Forecasting Comparators
# ---------------------------------------------------------------------------


def predict_seasonal_naive_changes(history_rates: np.ndarray, *, horizon: int = 4, season: int = 4) -> np.ndarray:
    """Predict future changes relative to origin rate by repeating the prior year's rate trajectory."""
    hist = np.asarray(history_rates, dtype=np.float64)
    n, w = hist.shape
    if w < season + horizon:
        # Fallback: repeat last seasonal difference when W < 8
        idx = np.arange(1, horizon + 1)
        return np.repeat((hist[:, -1:] - hist[:, -season:-season + 1]), horizon, axis=1)
    origin = hist[:, -1:]
    # Last quarter of prior year at same season matches origin_t - season + h
    refs = np.stack([hist[:, w - season + (h - 1)] for h in range(1, horizon + 1)], axis=1)
    return refs - origin


def predict_local_sarima_changes(
    history_prefixes: list[np.ndarray],
    *,
    horizon: int = 4,
    order: tuple[int, int, int] = (1, 0, 0),
    seasonal_order: tuple[int, int, int, int] = (1, 0, 0, 4),
) -> np.ndarray:
    """Fit local seasonal ARIMA per origin on permitted prefix and return direct changes from origin."""
    preds = np.empty((len(history_prefixes), horizon), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, series in enumerate(history_prefixes):
            s = np.asarray(series, dtype=np.float64)
            try:
                mod = SARIMAX(
                    s,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                fit = mod.fit(disp=False, maxiter=50)
                fc = np.asarray(fit.forecast(steps=horizon), dtype=np.float64)
            except Exception:
                fc = np.repeat(s[-1], horizon)
            preds[i] = fc - s[-1]
    return preds


def fit_predict_elastic_net(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    *,
    l1_ratio: float = 0.5,
    alpha: float = 0.01,
    seed: int = 1701,
) -> tuple[np.ndarray, int]:
    scaler = StandardScaler()
    xtr = scaler.fit_transform(x_tr)
    xev = scaler.transform(x_ev)
    h = y_tr.shape[1]
    preds = np.empty((len(x_ev), h), dtype=np.float64)
    n_params = 0
    for j in range(h):
        reg = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000, random_state=seed + j)
        reg.fit(xtr, y_tr[:, j])
        preds[:, j] = reg.predict(xev)
        n_params += int(reg.coef_.size + 1)
    return preds, n_params


def fit_predict_gp(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    *,
    seed: int = 1701,
    max_train: int = 160,
) -> tuple[np.ndarray, int]:
    """One direct anisotropic RBF + WhiteKernel GP per lead on standardized inputs."""
    scaler = StandardScaler()
    xtr = scaler.fit_transform(x_tr)
    xev = scaler.transform(x_ev)
    if len(xtr) > max_train:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(xtr), size=max_train, replace=False))
        xtr_fit, ytr_fit = xtr[idx], y_tr[idx]
    else:
        xtr_fit, ytr_fit = xtr, y_tr
    p = xtr.shape[1]
    h = y_tr.shape[1]
    preds = np.empty((len(x_ev), h), dtype=np.float64)
    n_hyper = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for j in range(h):
            kernel = RBF(length_scale=np.ones(p), length_scale_bounds=(0.01, 100.0)) + WhiteKernel(
                noise_level=0.1, noise_level_bounds=(1e-4, 10.0)
            )
            gp = GaussianProcessRegressor(
                kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=seed + j
            )
            gp.fit(xtr_fit, ytr_fit[:, j])
            preds[:, j] = gp.predict(xev)
            n_hyper += int(len(gp.kernel_.theta))
    return preds, n_hyper


def fit_predict_ridge_pair(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    *,
    alpha_rid: float = 0.01,
    gamma_lead: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, int]:
    w = np.full(len(x_tr), 1.0 / len(x_tr), dtype=np.float64)
    f0 = fit_f0_direct_ridge(x_tr, y_tr, w, alpha_rid=alpha_rid)
    cp = fit_coupled_horizon_ridge(x_tr, y_tr, w, alpha_rid=alpha_rid, gamma_lead=gamma_lead)
    n_params = int(f0.coef.size + f0.intercept.size)
    return predict_ridge(f0, x_ev), predict_ridge(cp, x_ev), n_params


class ShallowMLP(nn.Module):
    """Single hidden layer MLP returning all H direct outputs."""

    def __init__(self, in_dim: int, hidden: int = 32, out_dim: int = 4, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CompactNHiTS(nn.Module):
    """Compact N-HiTS with 3 stacks, 1 block each, pooling/interp factors [4, 2, 1], linear interp."""

    def __init__(self, in_dim: int, out_dim: int = 4, hidden: int = 32, pools: tuple[int, ...] = (4, 2, 1)):
        super().__init__()
        self.pools = pools
        self.out_dim = out_dim
        self.blocks = nn.ModuleList()
        for p in pools:
            pooled_dim = max(1, (in_dim + p - 1) // p)
            self.blocks.append(
                nn.Sequential(
                    nn.Linear(pooled_dim, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, max(1, (out_dim + p - 1) // p)),
                )
            )
        self.backcast_heads = nn.ModuleList(
            [nn.Linear(max(1, (out_dim + p - 1) // p), in_dim) for p in pools]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        forecast = torch.zeros(x.size(0), self.out_dim, device=x.device, dtype=x.dtype)
        for p, block, back_head in zip(self.pools, self.blocks, self.backcast_heads):
            pooled = F.avg_pool1d(residual.unsqueeze(1), kernel_size=p, stride=p, ceil_mode=True).squeeze(1)
            knots = block(pooled)
            interp = F.interpolate(knots.unsqueeze(1), size=self.out_dim, mode="linear", align_corners=True).squeeze(1)
            forecast = forecast + interp
            residual = residual - back_head(knots)
        return forecast


class GatedResidualNetwork(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.gate = nn.Linear(d_out, d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.fc2(F.elu(self.fc1(x))))
        g = torch.sigmoid(self.gate(h))
        return self.norm(self.skip(x) + g * h)


class CompactTFT(nn.Module):
    """Compact Temporal Fusion Transformer: gated variable selection, 1 GRU layer, 2 attention heads."""

    def __init__(self, n_features: int, d_model: int = 16, out_dim: int = 4, n_heads: int = 2, dropout: float = 0.1):
        super().__init__()
        self.n_features = n_features
        self.n_heads = n_heads
        self.var_proj = nn.Linear(1, d_model)
        self.var_weights = nn.Sequential(nn.Linear(n_features, n_features), nn.Softmax(dim=-1))
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.grn = GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, n_features] -> treat each feature as a token without future observed covariates
        w = self.var_weights(x).unsqueeze(-1)
        tok = self.var_proj(x.unsqueeze(-1)) * w
        gru_out, _ = self.gru(tok)
        attn_out, _ = self.attn(gru_out, gru_out, gru_out, need_weights=False)
        fused = self.grn(gru_out + attn_out)
        return self.head(fused[:, -1, :])


class CompactITransformer(nn.Module):
    """Compact multivariate iTransformer: 2 layers, 2 heads, 1 token per variable's W-quarter history."""

    def __init__(
        self,
        n_vars: int,
        window: int = 8,
        out_dim: int = 4,
        d_model: int = 32,
        n_heads: int = 2,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_vars = n_vars
        self.window = window
        self.embed = nn.Linear(window, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        # Predict target variable (index 0: headline unemployment) direct H-lead changes
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, n_vars, window] -> 1 token per variable within ONE economy (no cross-economy tokens)
        if x.ndim != 3 or x.size(1) != self.n_vars or x.size(2) != self.window:
            raise ValueError(f"Expected [batch, {self.n_vars}, {self.window}], got {tuple(x.shape)}")
        tokens = self.embed(x)
        h = self.encoder(tokens)
        return self.head(h[:, 0, :])


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def fit_predict_torch_model(
    model: nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    *,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 1701,
) -> tuple[np.ndarray, int]:
    """Deterministic CPU training helper for neural smoke verification."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Standardize per feature across train (supports 2D [N, P] and 3D [N, V, W])
    if x_tr.ndim == 2:
        mean = x_tr.mean(axis=0, keepdims=True)
        std = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
    elif x_tr.ndim == 3:
        mean = x_tr.mean(axis=(0, 2), keepdims=True)
        std = np.maximum(x_tr.std(axis=(0, 2), keepdims=True), 1e-6)
    else:
        raise ValueError("x_tr must be 2D or 3D")

    xtr_t = torch.tensor((x_tr - mean) / std, dtype=torch.float32)
    ytr_t = torch.tensor(y_tr, dtype=torch.float32)
    xev_t = torch.tensor((x_ev - mean) / std, dtype=torch.float32)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    n = len(xtr_t)
    for _ in range(epochs):
        order = rng.permutation(n)
        for st in range(0, n, batch_size):
            idx = order[st : st + batch_size]
            pred = model(xtr_t[idx])
            loss = F.mse_loss(pred, ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(xev_t).cpu().numpy().astype(np.float64)
    return preds, _count_params(model)
