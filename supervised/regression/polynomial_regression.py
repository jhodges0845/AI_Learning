"""Polynomial feature expansion followed by ordinary least squares."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from supervised.regression.linear_regression import LinearRegressionModel


class PolynomialRegressionModel(LinearRegressionModel):
    """Fit a nonlinear curve in the original inputs using linear regression.

    The pipeline learns the feature transformation on training data and
    applies the same transformation to future inputs.
    """

    def __init__(self, degree: int = 2):
        if not isinstance(degree, int) or isinstance(degree, bool) or degree < 1:
            raise ValueError("degree must be a positive integer")
        self.degree = degree
        self.model = make_pipeline(
            PolynomialFeatures(degree=degree, include_bias=False),
            LinearRegression(),
        )
        self.is_trained = False

    def generate_data(self, n_samples=100, n_features=1, noise=1.0, random_state=42):
        """Generate a quadratic target with Gaussian noise."""
        rng = np.random.default_rng(random_state)
        X = rng.uniform(-3, 3, size=(n_samples, n_features))
        y = 1 + (2 * X + 3 * X**2).sum(axis=1)
        return X, y + rng.normal(0, noise, n_samples)

    @property
    def coef_(self):
        self._check_trained()
        return self.model.named_steps["linearregression"].coef_

    @property
    def intercept_(self):
        self._check_trained()
        return self.model.named_steps["linearregression"].intercept_

    def plot(self, X, y, title="Polynomial Regression"):
        self._check_trained()
        if X.shape[1] != 1:
            raise ValueError("plot() requires single-feature data")
        grid = np.linspace(X.min(), X.max(), 200).reshape(-1, 1)
        plt.figure(figsize=(8, 5))
        plt.scatter(X[:, 0], y, alpha=0.6, label="Actual")
        plt.plot(grid[:, 0], self.predict(grid), color="tomato", label="Predicted")
        plt.title(title)
        plt.xlabel("Feature")
        plt.ylabel("Target")
        plt.legend()
        plt.tight_layout()
        plt.show()
