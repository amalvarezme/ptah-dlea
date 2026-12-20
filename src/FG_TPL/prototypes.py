"""Training-medoid geometry and paired E2 representation diagnostics."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score, silhouette_score

__provenance__ = {
    "revision": "research-concept-faithfulness-gated-temporal-prototype-learning-r05.md",
    "sections": ["2", "4", "5.1"],
    "equations": ["5", "6", "9"],
    "invariants": [
        "nearest_margin_and_ties", "cluster_support_by_country",
        "training_alignment_and_selection", "common_raw_shape_metrics",
        "restricted_ordered_dtw",
    ],
}


def _matrix(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or not array.shape[1] or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite two-dimensional matrix")
    return array


def _label_vector(labels, count, *, k=None):
    result = np.asarray(labels)
    if result.shape != (count,) or not np.issubdtype(result.dtype, np.integer):
        raise ValueError("labels must be a one-dimensional integer array matching the rows")
    if np.any(result < 0) or (k is not None and np.any(result >= k)):
        raise ValueError("assignment indices are out of range")
    return result.astype(np.int64, copy=False)


def _read_only(values):
    result = np.array(values, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class ClusterSupport:
    """Training histories and distinct contributing economies for one medoid."""

    histories: int
    countries: int
    supported: bool


@dataclass(frozen=True)
class MedoidModel:
    """Frozen observed representatives, with lineage back to training rows."""

    indices: np.ndarray
    vectors: np.ndarray
    countries: np.ndarray
    episode_ids: tuple
    support: tuple[ClusterSupport, ...]
    objective: float


class UnsupportedPartition(ValueError):
    """No observed fit met the prespecified training support constraints."""


def _distances(features, medoids):
    x = _matrix(features, "features")
    centers = _matrix(medoids, "medoids")
    if x.shape[1] != centers.shape[1]:
        raise ValueError("features and medoids must have the same dimensions")
    d = cdist(x, centers, metric="euclidean")
    if not np.isfinite(d).all():
        raise ValueError("distances must be finite")
    return d


def assign(features, medoids, *, eps=1e-12):
    """Return nearest Euclidean medoid indices and relative two-nearest margins.

    Stable distance ordering makes the first medoid win exact ties with zero margin.
    The metric is Euclidean in the supplied representation, not in raw shape space
    unless those are the same coordinates.
    """
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    vectors = medoids.vectors if isinstance(medoids, MedoidModel) else medoids
    distances = _distances(features, vectors)
    if distances.shape[1] < 2:
        raise ValueError("assignment margins require at least two medoids")
    order = np.argsort(distances, axis=1, kind="stable")
    labels = order[:, 0]
    first, second = np.take_along_axis(distances, order[:, :2], axis=1).T
    return labels, (second - first) / (second + eps)


def cluster_support(labels, countries, k, *, min_histories=5, min_countries=2,
                    episode_ids=None):
    """Report training support separately per cluster, including empty clusters."""
    if k < 1 or min_histories < 1 or min_countries < 1:
        raise ValueError("cluster count and support floors must be positive")
    countries = np.asarray(countries)
    if countries.ndim != 1 or not all(isinstance(value, str) and value.strip() for value in countries):
        raise ValueError("country metadata must be a one-dimensional array of nonempty identifiers")
    labels = _label_vector(labels, len(countries), k=k)
    ids = tuple(range(len(countries))) if episode_ids is None else tuple(episode_ids)
    if len(ids) != len(countries):
        raise ValueError("episode identifiers must match the training rows")
    out = []
    for cluster in range(k):
        members = np.flatnonzero(labels == cluster)
        n = len({ids[i] for i in members})
        distinct = len(np.unique(countries[members]))
        out.append(ClusterSupport(n, distinct, n >= min_histories and distinct >= min_countries))
    return tuple(out)


def fit_observed(training, countries, k, *, episode_ids=None, seed=1701,
                 starts=10, max_iterations=100):
    """Fit observed Euclidean medoids on training rows; reject unsupported partitions.

    Alternating assignment and exact within-cluster observed medoid updates find
    local solutions, not a guaranteed global optimum. The first initialization
    is farthest-first from the overall medoid; later starts sample training rows.
    """
    features = _matrix(training, "training")
    n = len(features)
    countries = np.asarray(countries)
    if countries.shape != (n,):
        raise ValueError("training countries must match the feature rows")
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= 6:
        raise ValueError("k must lie from 2 through 6, or 1 for the distortion reference")
    if not isinstance(starts, int) or not isinstance(max_iterations, int) or min(starts, max_iterations) < 1:
        raise ValueError("starts and max_iterations must be positive integers")
    ids = tuple(range(n)) if episode_ids is None else tuple(episode_ids)
    if len(ids) != n:
        raise ValueError("episode identifiers must match the training rows")
    if len(set(ids)) < k * 5 or len(np.unique(countries)) < 2:
        raise UnsupportedPartition("not enough training histories or countries for the support floor")
    distances = _distances(features, features)
    overall = int(np.argmin(distances.sum(axis=1)))
    greedy = [overall]
    while len(greedy) < k:
        nearest = distances[:, greedy].min(axis=1)
        nearest[greedy] = -np.inf
        greedy.append(int(nearest.argmax()))
    rng = np.random.default_rng(seed)
    best = None

    for attempt in range(starts if k > 1 else 1):
        indices = np.asarray(greedy) if not attempt else rng.choice(n, k, replace=False)
        indices = np.sort(indices)
        for _ in range(max_iterations if k > 1 else 0):
            labels = distances[:, indices].argmin(axis=1)
            updated = indices.copy()
            for cluster in range(k):
                members = np.flatnonzero(labels == cluster)
                if len(members):
                    costs = distances[np.ix_(members, members)].sum(axis=1)
                    updated[cluster] = members[costs.argmin()]
            if np.array_equal(indices, updated):
                break
            indices = updated
        indices = np.sort(indices)
        labels = distances[:, indices].argmin(axis=1)
        support = cluster_support(labels, countries, k, episode_ids=ids)
        if not all(item.supported for item in support):
            continue
        objective = float(distances[np.arange(n), indices[labels]].sum())
        key = objective, tuple(indices)
        if best is None or key < best[0]:
            best = key, MedoidModel(
                _read_only(indices), _read_only(features[indices]), _read_only(countries[indices]),
                tuple(ids[i] for i in indices), support, objective,
            )
    if best is None:
        raise UnsupportedPartition(f"no k={k} solution met the five-history, two-country floor")
    return best[1]


def align_labels(candidate_training_labels, reference_training_labels, k):
    """Map refit labels to reference labels by maximum training-only agreement."""
    if k < 1:
        raise ValueError("k must be positive")
    ref = np.asarray(reference_training_labels)
    if ref.ndim != 1 or not len(ref):
        raise ValueError("alignment needs nonempty training labels")
    ref = _label_vector(ref, len(ref), k=k)
    labels = _label_vector(candidate_training_labels, len(ref), k=k)
    agreement = np.zeros((k, k), dtype=np.int64)
    np.add.at(agreement, (labels, ref), 1)
    row, col = linear_sum_assignment(agreement, maximize=True)
    map_to_reference = np.empty(k, dtype=np.int64)
    map_to_reference[row] = col
    return map_to_reference


@dataclass(frozen=True)
class AlignedMedoidRefit:
    """A training-only refit and its training-derived label permutation."""

    model: MedoidModel
    to_reference: np.ndarray


@dataclass(frozen=True)
class StabilityFit:
    """Admitted refits, retaining the count of unsupported attempts."""

    reference: MedoidModel
    refits: tuple[AlignedMedoidRefit, ...]
    attempted: int
    unsupported: int


def fit_stability(training, countries, reference, resamples, *, episode_ids=None,
                  seed=1701, starts=10):
    """Fit only supplied training resamples; the caller owns block construction."""
    x = _matrix(training, "training")
    countries = np.asarray(countries)
    ids = tuple(range(len(x))) if episode_ids is None else tuple(episode_ids)
    if countries.shape != (len(x),) or len(ids) != len(x):
        raise ValueError("training metadata must match the feature rows")
    k = len(reference.indices)
    ref_labels, _ = assign(x, reference)
    refits = []
    attempted = failed = 0
    streams = np.random.SeedSequence(seed)
    for indices in resamples:
        attempted += 1
        local_seed = streams.spawn(1)[0]
        rows = np.asarray(indices)
        if rows.ndim != 1 or not rows.size or not np.issubdtype(rows.dtype, np.integer):
            raise ValueError("each refit needs a nonempty vector of training row indices")
        if np.any(rows < 0) or np.any(rows >= len(x)):
            raise ValueError("a refit index is outside the training rows")
        try:
            model = fit_observed(x[rows], countries[rows], k, episode_ids=[ids[i] for i in rows],
                                 seed=local_seed, starts=starts)
        except UnsupportedPartition:
            failed += 1
            continue
        original_training_labels, _ = assign(x, model)
        aligned = align_labels(original_training_labels, ref_labels, k)
        refits.append(AlignedMedoidRefit(model, _read_only(aligned)))
    return StabilityFit(reference, tuple(refits), attempted, failed)


def stability_scores(features, fitted):
    """Return aligned per-query agreement and per-refit ARI on the same queries."""
    labels, _ = assign(features, fitted.reference)
    if not fitted.refits or not len(labels):
        return np.full(len(labels), np.nan), np.empty(0)
    agreements, aris = [], []
    for refit in fitted.refits:
        raw, _ = assign(features, refit.model)
        aligned = refit.to_reference[raw]
        agreements.append(aligned == labels)
        aris.append(adjusted_rand_score(labels, aligned))
    return np.mean(agreements, axis=0), np.asarray(aris)


def raw_shape_distortion(raw_shapes, observed_raw_medoids, labels):
    """Mean squared original-shape distance to assigned observed training rows."""
    x = _matrix(raw_shapes, "raw shapes")
    representatives = _matrix(observed_raw_medoids, "raw representatives")
    if x.shape[1] != representatives.shape[1]:
        raise ValueError("raw queries and observed representatives need the same window")
    labels = _label_vector(labels, len(x), k=len(representatives))
    if not len(x):
        return None
    return float(np.mean(np.sum((x - representatives[labels]) ** 2, axis=1)))


@dataclass(frozen=True)
class RepresentationMetrics:
    """Original-space diagnostics; unavailable metrics are explicitly None."""

    distortion: float | None
    gain: float | None
    silhouette: float | None
    boundary_rate: float | None
    agreement: float | None


def score_representatives(raw_shapes, observed_raw_medoids, labels, margins,
                          *, one_medoid=None, reference_labels=None, boundary_cutoff=0.10):
    """Score identical unmasked held-out rows without using embedding coordinates."""
    x = _matrix(raw_shapes, "raw shapes")
    reps = _matrix(observed_raw_medoids, "raw representatives")
    labels = _label_vector(labels, len(x), k=len(reps))
    margins = np.asarray(margins, dtype=np.float64)
    if (margins.shape != (len(x),) or not np.isfinite(margins).all()
            or np.any((margins < 0) | (margins > 1)) or not 0 <= boundary_cutoff <= 1):
        raise ValueError("margins must be finite in [0, 1] and match the held-out rows")
    distortion = raw_shape_distortion(x, reps, labels)
    if not len(x):
        return RepresentationMetrics(None, None, None, None, None)
    gain = None
    if one_medoid is not None:
        ref = _matrix(np.asarray(one_medoid).reshape(1, -1), "one medoid")
        baseline = raw_shape_distortion(x, ref, np.zeros(len(x), dtype=int))
        if baseline > 0:
            gain = 1 - distortion / baseline
    distinct = len(np.unique(labels))
    silhouette = float(silhouette_score(x, labels)) if 2 <= distinct < len(x) else None
    agreement = None
    if reference_labels is not None:
        reference_labels = _label_vector(reference_labels, len(x))
        if len(x) >= 2:
            agreement = float(adjusted_rand_score(labels, reference_labels))
    return RepresentationMetrics(distortion, gain, silhouette,
                                 float(np.mean(margins < boundary_cutoff)), agreement)


def select_candidate(scores):
    """Choose K using (K, inner refit ARI, inner raw distortion) only."""
    eligible = []
    for k, ari, distortion in scores:
        if k not in range(2, 7):
            raise ValueError("only K values from 2 through 6 are selectable")
        if ari is not None and distortion is not None and np.isfinite(ari) and np.isfinite(distortion):
            eligible.append((-ari, distortion, k))
    if not eligible:
        raise UnsupportedPartition("no supported inner-fold candidate")
    return min(eligible)[2]


@dataclass(frozen=True)
class InnerRepresentationFold:
    """Training-only inputs for K selection, after fitting that fold's encoder."""

    training_features: np.ndarray
    training_shapes: np.ndarray
    training_countries: np.ndarray
    validation_features: np.ndarray
    validation_shapes: np.ndarray
    resamples: tuple
    training_ids: tuple | None = None


@dataclass(frozen=True)
class CandidateSummary:
    """All supporting inner-fold metrics, or an explicit exclusion reason."""

    k: int
    ari_by_fold: tuple[float, ...]
    distortion_by_fold: tuple[float, ...]
    supported: bool
    excluded_reason: str | None


@dataclass(frozen=True)
class PrototypeSelection:
    """Selection result without implying a refit on the outer test data."""

    k: int | None
    candidates: tuple[CandidateSummary, ...]


def select_k(inner_folds, *, min_refits, seed=1701, starts=10):
    """Select K=2…6 on inner folds; each uses its own training-only encoder.

    The caller supplies fold-specific embeddings and training resamples. No
    outer validation/test object is accepted at this boundary. Incomplete
    candidates are recorded rather than scored against a smaller set of folds.
    """
    folds = tuple(inner_folds)
    if not folds or min_refits < 2:
        raise ValueError("selection needs inner folds and at least two refits per fold")
    candidate_rows, criteria = [], []
    for k in range(2, 7):
        by_ari, by_distortion = [], []
        reason = None
        for fold_index, fold in enumerate(folds):
            x = _matrix(fold.training_features, "inner training features")
            shapes = _matrix(fold.training_shapes, "inner training shapes")
            validation = _matrix(fold.validation_features, "inner validation features")
            if len(x) != len(shapes) or len(validation) != len(fold.validation_shapes):
                raise ValueError("each fold's features must align with its raw shapes")
            if len(validation) < 2:
                reason = f"fold {fold_index}: insufficient inner validation histories"
                break
            fit_seed, refit_seed = np.random.SeedSequence([seed, fold_index]).generate_state(2)
            try:
                reference = fit_observed(x, fold.training_countries, k,
                                         episode_ids=fold.training_ids, seed=fit_seed, starts=starts)
                fitted = fit_stability(x, fold.training_countries, reference, fold.resamples,
                                       episode_ids=fold.training_ids, seed=refit_seed, starts=starts)
            except UnsupportedPartition as exc:
                reason = f"fold {fold_index}: {exc}"
                break
            if len(fitted.refits) < min_refits:
                reason = f"fold {fold_index}: only {len(fitted.refits)} supported refits"
                break
            labels, _ = assign(validation, reference)
            _, aris = stability_scores(validation, fitted)
            distortion = raw_shape_distortion(fold.validation_shapes, shapes[reference.indices], labels)
            by_ari.append(float(np.mean(aris)))
            by_distortion.append(distortion)
        candidate_rows.append(CandidateSummary(k, tuple(by_ari), tuple(by_distortion), reason is None, reason))
        if reason is None:
            criteria.append((k, float(np.mean(by_ari)), float(np.mean(by_distortion))))
    return PrototypeSelection(select_candidate(criteria) if criteria else None, tuple(candidate_rows))


def restricted_dtw(raw_x, raw_y, *, radius=1):
    """Timing sensitivity on ordered normalized windows, not encoder features."""
    x, y = np.asarray(raw_x, dtype=float), np.asarray(raw_y, dtype=float)
    if (x.ndim != 1 or x.shape != y.shape or len(x) not in (4, 8)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("DTW requires matching finite ordered windows of four or eight quarters")
    if radius != 1:
        raise ValueError("E2 DTW fixes the radius at one quarter")
    n = len(x)
    cost = np.full((n + 1, n + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - radius), min(n, i + radius) + 1):
            cost[i, j] = (x[i - 1] - y[j - 1]) ** 2 + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(np.sqrt(cost[n, n]))
