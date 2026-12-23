"""Logistic regression: estimate class probabilities from a linear score."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from supervised.classification.base import ClassificationModel


class LogisticRegressionModel(ClassificationModel):
    """Scale training features, then fit a regularized logistic classifier."""

    def __init__(self, C=1.0, max_iter=1000, random_state=42):
        super().__init__(make_pipeline(
            StandardScaler(),
            LogisticRegression(C=C, max_iter=max_iter, random_state=random_state),
        ))
