"""Regularized linear regression with training-only feature scaling."""

from numbers import Real

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from supervised.regression.linear_regression import LinearRegressionModel


def _positive_alpha(alpha):
    if (isinstance(alpha, bool) or not isinstance(alpha, Real)
            or not np.isfinite(alpha) or alpha <= 0):
        raise ValueError("alpha must be finite and positive")
    return float(alpha)


class RegularizedRegressionModel(LinearRegressionModel):
    """Fit ridge, lasso or elastic net through the existing regression API.

    The fitted pipeline scales features before penalizing coefficients. Use
    model.model as a cloneable estimator in cross-validation. Public coef_
    and intercept_ are in the original input units; standardized_coef_ is
    useful for comparing penalty effects across features.
    """

    def __init__(self, penalty="ridge", alpha=1.0, l1_ratio=0.5):
        self.alpha = _positive_alpha(alpha)
        self.penalty = penalty
        if penalty == "ridge":
            estimator = Ridge(alpha=self.alpha)
        elif penalty == "lasso":
            estimator = Lasso(alpha=self.alpha, max_iter=20_000, tol=1e-5)
        elif penalty == "elastic_net":
            if (isinstance(l1_ratio, bool) or not isinstance(l1_ratio, Real)
                    or not np.isfinite(l1_ratio) or not 0 < l1_ratio < 1):
                raise ValueError("elastic-net l1_ratio must be between 0 and 1")
            estimator = ElasticNet(
                alpha=self.alpha, l1_ratio=l1_ratio, max_iter=20_000, tol=1e-5
            )
        else:
            raise ValueError("penalty must be ridge, lasso, or elastic_net")
        self.model = make_pipeline(StandardScaler(), estimator)
        self.is_trained = False

    @property
    def standardized_coef_(self):
        self._check_trained()
        return self.model.steps[-1][1].coef_.copy()

    @property
    def coef_(self):
        self._check_trained()
        return self.standardized_coef_ / self.model.named_steps["standardscaler"].scale_

    @property
    def intercept_(self):
        self._check_trained()
        scaler = self.model.named_steps["standardscaler"]
        return self.model.steps[-1][1].intercept_ - self.coef_ @ scaler.mean_


def ridge_closed_form(X, y, alpha):
    """Solve ||y - Xw - b||² + alpha ||w||² for one numeric target.

    Inputs are used in their supplied units (standardize externally if desired).
    Center X and y to leave the intercept unpenalized; solve the augmented
    least-squares system rather than explicitly inverting X.T @ X.
    """
    alpha = _positive_alpha(alpha)
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if (X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.size
            or not X.shape[0] or not X.shape[1]
            or not np.isfinite(X).all() or not np.isfinite(y).all()):
        raise ValueError("X and y must be finite, nonempty aligned matrix and vector")
    mean_X, mean_y = X.mean(axis=0), y.mean()
    augmented_X = np.vstack([X - mean_X, np.sqrt(alpha) * np.eye(X.shape[1])])
    augmented_y = np.concatenate([y - mean_y, np.zeros(X.shape[1])])
    weights = np.linalg.lstsq(augmented_X, augmented_y, rcond=None)[0]
    return weights, float(mean_y - mean_X @ weights)
