"""Normal-only anomaly scoring; larger scores indicate unusual records."""

import numpy as np
from sklearn.ensemble import IsolationForest

from .pca import PCAModel


class IsolationForestScorer:
    """Reverse sklearn's score_samples orientation; do not use its offset."""

    def __init__(self, n_estimators=100, random_state=42):
        self.model = IsolationForest(n_estimators=n_estimators,
                                     contamination="auto",
                                     random_state=random_state, n_jobs=1)
        self.is_trained = False

    def train(self, X):
        self.model.fit(X)
        self.is_trained = True

    def score(self, X):
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet. Call train() first.")
        return -self.model.score_samples(X)


class PCAReconstructionScorer:
    """Score mean squared reconstruction residual in fitted scaled units."""

    def __init__(self, n_components=2):
        self.model = PCAModel(n_components=n_components, scale=True)

    def train(self, X):
        self.model.train(X)

    def score(self, X):
        reconstruction = self.model.inverse_transform(self.model.transform(X))
        scaler = self.model.model.named_steps["scale"]
        residual = scaler.transform(X) - scaler.transform(reconstruction)
        return np.mean(residual**2, axis=1)


def normal_threshold(scores, false_positive_target=0.05):
    """Conservative empirical quantile; no claim of population FPR control."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Provide a nonempty vector of finite normal scores.")
    if not 0 < false_positive_target < 1:
        raise ValueError("false_positive_target must be between zero and one.")
    return float(np.quantile(scores, 1-false_positive_target, method="higher"))


def classify_scores(scores, threshold):
    """Flag strictly greater scores; ties at threshold are normal."""
    return np.asarray(scores) > threshold
