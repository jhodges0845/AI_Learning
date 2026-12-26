"""Support vector classification with fold-local feature scaling."""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .base import ClassificationModel


class SupportVectorMachineModel(ClassificationModel):
    """Soft-margin SVC with linear or radial basis function kernels.

    Probability estimation is explicit and off by default. The decision
    function exposes signed scores, which are not probabilities.
    """

    def __init__(self, C=1.0, kernel="rbf", gamma="scale", probability=False,
                 random_state=42):
        super().__init__(Pipeline([
            ("scale", StandardScaler()),
            ("svm", SVC(C=C, kernel=kernel, gamma=gamma,
                        probability=probability, random_state=random_state)),
        ]))

    def decision_function(self, X):
        self._check_trained()
        return self.model.decision_function(X)

    def predict_proba(self, X):
        self._check_trained()
        if not self.model.named_steps["svm"].probability:
            raise RuntimeError("Enable probability=True before training to estimate probabilities.")
        return super().predict_proba(X)
