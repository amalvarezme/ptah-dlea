"""Attribution baselines for the FG-TPL prototype-assignment explanation.

Two post-hoc attributions of the incumbent-anchored margin `M(x; k_i)` (Eq. 40) that are compared
with FG-TPL's own margin-drop contrast (Eq. 41) on the same panels, draws and blocks:

1. Exact block Shapley.  The players are the candidate blocks of two consecutive interior
   quarters (`geometry.interior_starts(window, 2)`, five blocks for `window = 8`, starts 1..5).
   Neighbouring blocks OVERLAP by one quarter.  A coalition `S` is the set of blocks that are
   REPLACED; the value function is the expected margin drop

       v(S) = M(x) - mean_i M(x_tilde_{S,i}),        v(empty) = 0,

   where draw `i` supplies, for every block `j in S`, the level-anchored replacement segment that
   the margin-drop assay already drew for block `j` (donor segment shifted to the block's own
   mean).  Replacement values of draw `i` are therefore the same numbers the margin-drop contrast
   uses.  Overlap rule (explicit choice): blocks are written in ascending start order, so a
   quarter shared by two replaced blocks takes the replacement of the block with the LARGER start.
   All 2^5 = 32 coalitions are enumerated, Shapley values are exact, and `v({j})` equals the
   single-block margin drop of block `j` on those draws.  Efficiency `sum_j phi_j = v(all)` holds.

2. Integrated gradients (midpoint rule) of the margin with respect to the 8 input quarters of the
   normalized shape (the model input), for the identity representation and the masked
   Transformer encoder, using torch autograd.  The baseline is the mean training shape.  Block
   score = sum of the attribution over the block's two quarters (a shared quarter counts in both
   blocks).  Completeness: `sum_q IG_q = M(x) - M(baseline)` up to the Riemann error.

Localization helper: a method's top block "hits" when its two quarters intersect the planted
event quarters of the synthetic generator.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from FG_TPL.margin_faithfulness import incumbent_margin

__provenance__ = {
    "revision": "research-concept-faithfulness-gated-temporal-prototype-learning-r09.md",
    "sections": ["4", "8"],
    "equations": ["40", "41"],
    "invariants": [
        "shapley_efficiency_symmetry_and_single_block_equals_margin_drop",
        "integrated_gradients_completeness_identity",
        "localization_hit_on_known_event",
    ],
}

BLOCK_LENGTH = 2
MIN_INTENSITY = 1e-6
_TORCH_EPS = 1e-12


def shapes_of_raw(raw_batch: np.ndarray) -> np.ndarray:
    """Center and L2-normalize raw windows exactly as the margin-drop assay does."""
    raw = np.asarray(raw_batch, dtype=np.float64)
    centered = raw - raw.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return centered / np.maximum(norms, MIN_INTENSITY)


def margins_of_raw(
    raw_batch: np.ndarray, *, encoder_model, kind: str, med_vectors: np.ndarray, incumbent: int
) -> np.ndarray:
    """Incumbent margin of raw windows through the frozen encoder (same path as `_eval_block_outcomes`)."""
    from FG_TPL_Benchmark.e3_concept import _encode_batch  # lazy: benchmark layer owns the encoder bridge

    feats = _encode_batch(encoder_model, shapes_of_raw(raw_batch), kind=kind)
    return incumbent_margin(feats, med_vectors, incumbent)


def exact_shapley(values: np.ndarray) -> np.ndarray:
    """Exact Shapley values from the full coalition table (`values[mask]`, bit j = player j)."""
    v = np.asarray(values, dtype=np.float64)
    n = int(round(np.log2(v.size)))
    if v.ndim != 1 or 2**n != v.size or n < 1:
        raise ValueError("values must be a 1D table of length 2**n")
    from math import factorial

    fact = [float(factorial(k)) for k in range(n + 1)]
    phi = np.zeros(n)
    for j in range(n):
        bit = 1 << j
        for mask in range(v.size):
            if mask & bit:
                continue
            k = bin(mask).count("1")
            w = fact[k] * fact[n - k - 1] / fact[n]
            phi[j] += w * (v[mask | bit] - v[mask])
    return phi


def coalition_windows(x: np.ndarray, starts: tuple[int, ...], repl: np.ndarray) -> np.ndarray:
    """Edited windows for all coalitions: shape `(2**n, D, W)`; bit j of the mask replaces block j.

    `repl[j]` has shape `(D, L)`.  Blocks are written in ascending start order, so a shared
    quarter takes the replacement of the block with the larger start.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(starts)
    repl = np.asarray(repl, dtype=np.float64)
    if repl.shape[0] != n or repl.ndim != 3:
        raise ValueError("repl must have shape (n_blocks, n_draws, block_length)")
    order = np.argsort(starts)
    length = repl.shape[2]
    out = np.tile(x, (2**n, repl.shape[1], 1))
    for mask in range(2**n):
        for j in order:
            if mask >> int(j) & 1:
                s = int(starts[j])
                out[mask, :, s : s + length] = repl[j]
    return out


def block_shapley(
    x: np.ndarray,
    starts: tuple[int, ...],
    repl: np.ndarray,
    margin_fn: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact block Shapley of the expected margin drop; returns `(phi, v)` with `v[0] == 0`."""
    wins = coalition_windows(x, starts, repl)  # (C, D, W)
    n_c, n_d, width = wins.shape
    m_s = np.asarray(margin_fn(wins.reshape(n_c * n_d, width)), dtype=np.float64).reshape(n_c, n_d).mean(axis=1)
    m0 = float(np.asarray(margin_fn(np.asarray(x, dtype=np.float64)[None, :]))[0])
    v = m0 - m_s
    v[0] = 0.0  # empty coalition keeps x: no drop (exact by construction of the draws)
    return exact_shapley(v), v


def margin_torch(feats, protos, incumbent: int):
    """Differentiable incumbent margin (Eq. 40); the sqrt floor keeps gradients finite at a prototype."""
    import torch

    d = torch.sqrt(((feats[:, None, :] - protos[None, :, :]) ** 2).sum(dim=2) + _TORCH_EPS)
    d_inc = d[:, incumbent]
    rival = d.clone()
    rival[:, incumbent] = float("inf")
    d_riv = rival.min(dim=1).values
    return (d_riv - d_inc) / (torch.maximum(d_riv, d_inc) + 1e-12)


def margin_torch_numpy(feats: np.ndarray, protos: np.ndarray, incumbent: int) -> np.ndarray:
    import torch

    f = torch.tensor(np.asarray(feats, dtype=np.float64))
    p = torch.tensor(np.asarray(protos, dtype=np.float64))
    return margin_torch(f, p, incumbent).numpy()


def integrated_gradients_margin(
    shape: np.ndarray,
    baseline: np.ndarray,
    *,
    encoder_model,
    kind: str,
    med_vectors: np.ndarray,
    incumbent: int,
    steps: int = 64,
) -> tuple[np.ndarray, float]:
    """Midpoint-rule integrated gradients of the margin wrt the 8 input quarters.

    Returns `(attribution, delta)` with `delta = M(shape) - M(baseline)`.
    """
    import torch

    dtype = torch.float64 if kind == "identity" else torch.float32
    s = torch.tensor(np.asarray(shape, dtype=np.float64), dtype=dtype)
    b = torch.tensor(np.asarray(baseline, dtype=np.float64), dtype=dtype)
    protos = torch.tensor(np.asarray(med_vectors, dtype=np.float64), dtype=dtype)

    def feats_of(pts):
        if kind == "identity":
            return pts
        out = encoder_model.encode(pts, torch.ones_like(pts, dtype=torch.bool))
        return out[0] if isinstance(out, tuple) else out

    alphas = ((torch.arange(steps, dtype=dtype) + 0.5) / steps)[:, None]
    pts = (b[None, :] + alphas * (s - b)[None, :]).requires_grad_(True)
    margin = margin_torch(feats_of(pts), protos, incumbent)
    (grad,) = torch.autograd.grad(margin.sum(), pts)
    attr = (s - b) * grad.mean(dim=0)
    with torch.no_grad():
        ends = margin_torch(feats_of(torch.stack([s, b])), protos, incumbent)
    return attr.detach().numpy().astype(np.float64), float((ends[0] - ends[1]).item())


def block_sums(attr: np.ndarray, starts: tuple[int, ...], length: int = BLOCK_LENGTH) -> np.ndarray:
    """Sum a per-quarter attribution over each block (shared quarters count in both blocks)."""
    a = np.asarray(attr, dtype=np.float64)
    return np.array([a[int(s) : int(s) + length].sum() for s in starts])


def localization_hit(top_start: int, event_mask: np.ndarray, length: int = BLOCK_LENGTH) -> bool:
    """True when the block `[top_start, top_start + length)` intersects the planted event quarters."""
    return bool(np.asarray(event_mask, dtype=bool)[int(top_start) : int(top_start) + length].any())


def chance_hit_rate(starts, event_mask: np.ndarray, length: int = BLOCK_LENGTH) -> float:
    """Hit rate of a uniformly random block among `starts`."""
    return float(np.mean([localization_hit(s, event_mask, length) for s in starts]))
