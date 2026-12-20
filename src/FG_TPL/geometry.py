"""Exact restricted Euclidean geometry for the identity representation."""

from itertools import combinations

import numpy as np

__provenance__ = {
    "revision": "research-concept-faithfulness-gated-temporal-prototype-learning-r05.md",
    "sections": ["6.1", "6.2"],
    "equations": ["20", "21"],
    "invariants": ["strict_support_and_radius"],
}


def interior_starts(window, length):
    """Zero-based block starts with an observed quarter on either side."""
    if length < 1:
        raise ValueError("block length must be positive")
    return tuple(range(1, window - length))


def paired_starts(window, length=2):
    """Fully interior pairs sharing no observation; a pair is not a support claim."""
    return tuple((a, b) for a, b in combinations(interior_starts(window, length), 2)
                 if b - a >= length)


def _reference(x, medoids):
    x, p = np.asarray(x, dtype=float), np.asarray(medoids, dtype=float)
    if x.ndim != 1 or not len(x) or p.ndim != 2 or p.shape[1] != len(x) or len(p) < 2:
        raise ValueError("expected one episode and at least two matching medoids")
    if not np.isfinite(x).all() or not np.isfinite(p).all():
        raise ValueError("episode and medoids must be finite")
    centered = x - x.mean()
    intensity = np.linalg.norm(centered)
    if intensity <= 0 or not np.isfinite(intensity):
        raise ValueError("analytic reference requires a nondegenerate episode")
    if not np.allclose(p.mean(axis=1), 0, rtol=0, atol=1e-10) or not np.allclose(
        np.linalg.norm(p, axis=1), 1, rtol=0, atol=1e-10
    ):
        raise ValueError("analytic reference requires centered unit medoids")
    winner = np.argmax(p @ (centered / intensity))
    normals = p[winner] - p[np.arange(len(p)) != winner]
    gaps = normals @ centered
    if np.any(gaps <= 64 * np.finfo(float).eps * intensity):
        return None
    return gaps, normals


def boundary_projections(x, medoids, perturbations):
    """All rival projections of additive raw perturbations; None at an unresolved tie."""
    reference = _reference(x, medoids)
    if reference is None:
        return None
    edits = np.asarray(perturbations, dtype=float)
    if edits.ndim < 1 or edits.shape[-1] != len(x) or not np.isfinite(edits).all():
        raise ValueError("invalid perturbation shapes or values")
    return edits @ reference[1].T


def _restricted(reference, start, length):
    gaps, normals = reference
    norms = np.linalg.norm(normals[:, start:start + length], axis=-1)
    return float(np.divide(gaps, norms, out=np.full_like(gaps, np.inf), where=norms > 0).min())


def _validate_block(window, start, length):
    if start < 0 or length < 1 or start + length > window:
        raise ValueError("block outside episode")


def restricted_radius(x, medoids, start, length):
    """Radius to a restricted tie, not a flip certificate; infinity if inaccessible."""
    _validate_block(len(x), start, length)
    reference = _reference(x, medoids)
    return None if reference is None else _restricted(reference, start, length)


def smallest_radius(x, medoids, starts, length):
    """Minimum over allowed blocks, or None if there is no defined comparison."""
    starts = tuple(starts)
    for start in starts:
        _validate_block(len(x), start, length)
    reference = _reference(x, medoids)
    if reference is None or not starts:
        return None
    return min(_restricted(reference, start, length) for start in starts)
