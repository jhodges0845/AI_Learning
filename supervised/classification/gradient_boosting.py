"""Sequential gradient boosting using the shared classification lifecycle."""

from sklearn.ensemble import GradientBoostingClassifier

from .base import ClassificationModel


class GradientBoostingModel(ClassificationModel):
    """Fit shallow trees in sequence to reduce the classification loss."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=2,
                 random_state=42):
        super().__init__(GradientBoostingClassifier(
            loss="log_loss", n_estimators=n_estimators,
            learning_rate=learning_rate, max_depth=max_depth,
            random_state=random_state,
        ))

    def staged_predict_proba(self, X):
        self._check_trained()
        return self.model.staged_predict_proba(X)
