"""Join E2 and E3 without passing test labels or audit outcomes to the gate."""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from FG_TPL.encoders import IdentityEncoder, build_encoder, fit_masked
from FG_TPL.geometry import interior_starts, smallest_radius
from FG_TPL.interventions import AssayResult, EditBudget, phase_rng, run_assay
from FG_TPL.policies import ArmDecision, EpisodeSignals, score_episode
from FG_TPL.prototypes import assign, fit_observed, fit_stability, select_k, stability_scores


@torch.no_grad()
def embed(encoder, histories):
    """Use the encoder's own normalization once, including on perturbed inputs."""
    x = torch.as_tensor(np.asarray(histories, dtype=np.float64))
    if x.ndim != 2 or not torch.isfinite(x).all() or (x.amax(1) == x.amin(1)).any():
        raise ValueError("expected finite nonconstant windows")
    return encoder.encode(x).cpu().numpy().astype(float)


class FrozenAssignment:
    """Snapshot the encoder and observed training histories, not their true classes."""

    def __init__(self, encoder, representatives):
        self._encoder = deepcopy(encoder).eval().requires_grad_(False)
        self.identity = isinstance(encoder, IdentityEncoder)
        self.vectors = embed(self._encoder, representatives)
        if len(self.vectors) < 2:
            raise ValueError("at least two medoids are needed")
        self.vectors.setflags(write=False)

    def query(self, history):
        feature = embed(self._encoder, [history])
        labels, margins = assign(feature, self.vectors)
        label = int(labels[0])
        return label, float(margins[0]), float(np.linalg.norm(feature[0] - self.vectors[label]))

    def __call__(self, history):
        x = np.asarray(history)
        if not np.isfinite(x).all() or np.ptp(x) == 0:
            return None
        return self.query(x)[0]

    def stability(self, histories, fitted):
        if not np.allclose(fitted.reference.vectors, self.vectors, rtol=1e-6, atol=1e-8):
            raise ValueError("refits belong to a different assignment")
        return stability_scores(embed(self._encoder, histories), fitted)


@dataclass(frozen=True)
class Fold:
    """Caller supplies screened development histories and inner, training-only features."""
    histories: np.ndarray
    countries: tuple
    ids: tuple
    validation: np.ndarray
    validation_ids: tuple
    inner_folds: tuple
    resamples: tuple


def fit_fold(fold=None, *, kind="conv", seed=1701, min_refits=200, authorize=False):
    """Future fitting API, not exposed by the CLI. Never accepts an outer test set."""
    if authorize is not True:
        raise PermissionError("training requires separate authorization")
    if len(fold.ids) != len(fold.histories) or len(fold.validation_ids) != len(fold.validation):
        raise ValueError("missing episode identifiers")
    if set(fold.ids).intersection(fold.validation_ids):
        raise ValueError("early-stopping rows overlap training")
    selection = select_k(fold.inner_folds, min_refits=min_refits, seed=seed)
    if selection.k is None:
        raise ValueError("no supported K")
    model = build_encoder(kind, fold.histories.shape[1], seed=seed)
    if kind in ("conv", "transformer"):
        fit_masked(model, torch.tensor(fold.histories, dtype=torch.float32),
                   torch.tensor(fold.validation, dtype=torch.float32), authorize=True, seed=seed)
    features = embed(model.eval(), fold.histories)
    metadata = dict(episode_ids=fold.ids, seed=seed)
    reference = fit_observed(features, fold.countries, selection.k, **metadata)
    refits = fit_stability(features, fold.countries, reference, fold.resamples, **metadata)
    if len(refits.refits) < min_refits:
        raise ValueError("insufficient aligned training refits")
    return FrozenAssignment(model, fold.histories[reference.indices]), refits, selection


def fit_surrogate(frozen=None, training=None, *, authorize=False, seed=1701):
    """B9: regress frozen assignments on corrected raw histories, never on test truth."""
    if authorize is not True:
        raise PermissionError("surrogate fitting requires separate authorization")
    from sklearn.linear_model import LogisticRegression

    labels = [frozen(x) for x in training]
    if set(labels) != set(range(len(frozen.vectors))):
        raise ValueError("surrogate requires valid examples of every training assignment")
    model = LogisticRegression(random_state=seed, max_iter=1000).fit(training, labels)

    def score(path, incumbent):
        return float(model.predict_proba([path])[0, incumbent])

    return score


@dataclass(frozen=True)
class Assessment:
    label: int
    signals: EpisodeSignals
    decisions: dict[str, ArmDecision]
    native: AssayResult
    paired: AssayResult


def assess(frozen, history, source, *, key, stability, thresholds, scales,
           seed=3711, budget=EditBudget(), surrogate=None, admissible=None):
    """Use one frozen predictor for both laws. Keep audit contrasts out of all decisions."""
    x = np.asarray(history, dtype=float)
    if x.shape not in ((4,), (8,)):
        raise ValueError("only four- and eight-quarter histories are registered")
    label, margin, distance = frozen.query(x)
    length = len(x) // 4
    common = dict(seed=seed, budget=budget, scales=scales, admissible=admissible)
    native = run_assay(x, frozen, source, length=length, episode_key=f"{key}:native", **common)
    paired = run_assay(x, frozen, source, length=2, paired_order=True, surrogate=surrogate,
                       episode_key=f"{key}:paired", **common)

    def contrast(assay, arm="selected", field="ordered"):
        value = assay.gate[arm]
        return getattr(value, field) if value is not None else None

    radius = None
    if frozen.identity:
        radius = smallest_radius(x, frozen.vectors, interior_starts(len(x), length), length)
    signals = EpisodeSignals(
        distance=distance, margin=margin, stability=stability,
        faithfulness=contrast(native), general_flip=native.general_flip,
        placebo=contrast(native, "placebo"), ordered=contrast(paired),
        order=contrast(paired, field="excess"), radius=radius,
        surrogate=contrast(paired, "surrogate"), counterfactual=paired.counterfactual.distance,
        random_score=float(phase_rng(seed, f"{key}:B1", "comparators").random()),
    )
    return Assessment(label, signals, score_episode(signals, thresholds), native, paired)


def audit_summary(rows, *, groups=None):
    """Project all raw episodes, including refused cases, onto the H1b audit endpoint."""
    from FG_TPL.evaluation import pre_gate_audit

    rows = tuple(rows)

    def values(arm):
        return [getattr(row.native.audit[arm], "ordered", None) for row in rows]

    return pre_gate_audit(values("selected"), values("placebo"),
                          [row.decisions["B7"].accepted for row in rows], groups=groups)


def synthetic_risk(rows, query_classes, medoid_classes, panel_ids, *, family, reps, seed=4711):
    """Score after decisions, on a single labelled family with a common frozen medoid bank."""
    from FG_TPL.evaluation import mismatch, panel_evaluation

    rows = tuple(rows)
    loss = mismatch(query_classes, [row.label for row in rows], medoid_classes, data_kind="synthetic")
    scores = {arm: [row.decisions[arm].score for row in rows] for arm in rows[0].decisions}
    return panel_evaluation(scores, loss, panel_ids, family=family, data_kind="synthetic",
                            seed=seed, reps=reps)
