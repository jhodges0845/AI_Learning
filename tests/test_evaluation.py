import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.evaluation import (
    binary_metrics, choose_f1_threshold, out_of_fold_probabilities,
)


def test_metrics_match_sklearn_and_threshold_ties():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([.1, .5, .8, .2, .5, .9])
    pred = p >= .5
    metrics = binary_metrics(y, p)
    assert [metrics[k] for k in ("tn", "fp", "fn", "tp")] == list(
        confusion_matrix(y, pred).ravel()
    )
    for key, expected in [
        ("accuracy", accuracy_score(y, pred)),
        ("balanced_accuracy", balanced_accuracy_score(y, pred)),
        ("precision", precision_score(y, pred)),
        ("recall", recall_score(y, pred)),
        ("f1", f1_score(y, pred)),
        ("brier", brier_score_loss(y, p)),
    ]:
        assert metrics[key] == pytest.approx(expected)


def test_no_positive_predictions():
    result = binary_metrics([0, 1], [.1, .2], threshold=1)
    assert result["precision"] == result["recall"] == result["f1"] == 0
    assert result["balanced_accuracy"] == .5


def test_threshold_selection_and_tie_break():
    y, p = [0, 0, 1, 1], [.1, .2, .3, .4]
    assert choose_f1_threshold(y, p, [.1, .25, .3, .5]) == .3
    assert choose_f1_threshold(y, p) == pytest.approx(.3)


@pytest.mark.parametrize("y,p,t", [
    ([0, 0], [.1, .2], .5),
    ([0, 1], [.1], .5),
    ([0, 1], [.1, np.nan], .5),
    ([0, 1], [.1, 1.1], .5),
    ([0, 1], [.1, .2], -.1),
])
def test_invalid_metrics_inputs(y, p, t):
    with pytest.raises(ValueError):
        binary_metrics(y, p, t)


@pytest.mark.parametrize("thresholds", [[], [-.1], [np.nan], [[.5]]])
def test_invalid_threshold_candidates(thresholds):
    with pytest.raises(ValueError):
        choose_f1_threshold([0, 1], [.1, .2], thresholds)


def test_out_of_fold_matches_manual_fold_predictions_and_leaves_model_unfitted():
    X, y = make_classification(n_samples=100, weights=[.8, .2], random_state=42)
    model = make_pipeline(StandardScaler(), LogisticRegression())
    actual = out_of_fold_probabilities(model, X, y)
    expected = np.empty(len(y))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fit_idx, val_idx in folds.split(X, y):
        fresh = make_pipeline(StandardScaler(), LogisticRegression())
        fresh.fit(X[fit_idx], y[fit_idx])
        expected[val_idx] = fresh.predict_proba(X[val_idx])[:, 1]
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(actual, out_of_fold_probabilities(model, X, y))
    assert not hasattr(model.named_steps["standardscaler"], "mean_")


def test_out_of_fold_rejects_too_few_minority_samples():
    with pytest.raises(ValueError, match="minority"):
        out_of_fold_probabilities(LogisticRegression(), np.zeros((6, 1)),
                                  [0, 0, 0, 0, 0, 1])
