"""Small, reusable binary-classification evaluation helpers (labels 0 and 1).

For independent, identically distributed samples only. Grouped or temporal
data need a splitter that respects groups or time instead of shuffled folds.
"""

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def _binary_inputs(y, probabilities):
    y = np.asarray(y)
    probabilities = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or probabilities.shape != y.shape or y.size == 0:
        raise ValueError("y and probabilities must be nonempty matching vectors")
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("y must contain both binary labels 0 and 1")
    if not np.all(np.isfinite(probabilities) & (probabilities >= 0) &
                  (probabilities <= 1)):
        raise ValueError("probabilities must be finite and in [0, 1]")
    return y, probabilities


def out_of_fold_probabilities(estimator, X, y, n_splits=5, random_state=42):
    """Predict P(y=1) for each row using a model not fitted on that row.

    Pass an unfitted, cloneable sklearn estimator or pipeline. Put learned
    preprocessing inside that pipeline, so transformations are fit per fold.
    These probabilities are for development, not a final performance estimate
    after tuning on them. The original estimator is not fitted here.
    """
    y = np.asarray(y)
    if y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("y must contain both binary labels 0 and 1")
    if not isinstance(n_splits, int) or not 2 <= n_splits <= min(np.bincount(y.astype(int))):
        raise ValueError("n_splits must be between 2 and the minority class count")
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return cross_val_predict(estimator, X, y, cv=folds, method="predict_proba")[:, 1]


def binary_metrics(y, probabilities, threshold=0.5):
    """Compute threshold metrics and Brier score from first principles.

    Predict positive at probability >= threshold; undefined precision is 0.
    Requires both classes so recall and specificity are well-defined.
    """
    y, probabilities = _binary_inputs(y, probabilities)
    if not np.isscalar(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    pred = probabilities >= threshold
    positive = y == 1
    tp = int(np.sum(pred & positive))
    fp = int(np.sum(pred & ~positive))
    fn = int(np.sum(~pred & positive))
    tn = int(np.sum(~pred & ~positive))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    f1 = 2 * tp / (2 * tp + fp + fn)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(y),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "balanced_accuracy": (recall + specificity) / 2,
        "brier": float(np.mean((probabilities - y) ** 2)),
    }


def choose_f1_threshold(y, probabilities, thresholds=None):
    """Select the F1-maximizing threshold on development predictions only.

    Candidates default to a fixed 0.01 grid including 0 and 1. Ties prefer
    the higher threshold (fewer or equal positive predictions).
    """
    y, probabilities = _binary_inputs(y, probabilities)
    if thresholds is None:
        thresholds = np.linspace(0, 1, 101)
    thresholds = np.asarray(thresholds, dtype=float)
    if thresholds.ndim != 1 or not thresholds.size or not np.all(
        np.isfinite(thresholds) & (thresholds >= 0) & (thresholds <= 1)
    ):
        raise ValueError("thresholds must be a nonempty vector in [0, 1]")
    return float(max(thresholds, key=lambda t: (
        binary_metrics(y, probabilities, t)["f1"], t
    )))
