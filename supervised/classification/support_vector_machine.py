"""Support vector classification with fold-local feature scaling."""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .base import ClassificationModel


class SupportVectorMachineModel(ClassificationModel):
    """Soft-margin SVC with linear or radial basis function kernels.

    Use decision_function for signed scores, not probabilities. Calibration
    requires a separate fitted estimator (see the notebook).
    """

    def __init__(self, C=1.0, kernel="rbf", gamma="scale"):
        super().__init__(Pipeline([
            ("scale", StandardScaler()),
            ("svm", SVC(C=C, kernel=kernel, gamma=gamma)),
        ]))

    def decision_function(self, X):
        self._check_trained()
        return self.model.decision_function(X)

    def predict_proba(self, X):
        self._check_trained()
        raise RuntimeError("SVM scores are not probabilities; fit a separate calibrated estimator.")
